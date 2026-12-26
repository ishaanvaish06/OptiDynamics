import numpy as np
from optiDymamics.spectra import generate_spectrum


def companion_matrix(alpha: float, beta1: float, beta2: float, lam: float) -> np.ndarray:
    t00 = 1.0 + beta1 - alpha * (1.0 + beta2) * lam
    t01 = -beta1 + alpha * beta2 * lam
    return np.array([[t00, t01], [1.0, 0.0]], dtype=np.float64)


def spectral_radius(alpha: float, beta1: float, beta2: float, eigs: np.ndarray) -> float:
    max_rho = 0.0
    for lam in eigs:
        mat = companion_matrix(alpha, beta1, beta2, float(lam))
        rho = float(np.max(np.abs(np.linalg.eigvals(mat))))
        if rho > max_rho:
            max_rho = rho
    return max_rho


def routh_hurwitz_bound(beta1: float, beta2: float, L: float) -> float:
    return 2.0 * (1.0 + beta1) / ((1.0 + 2.0 * beta2) * L)


def goujaud_natural_bound(gamma: float, m: float, L: float) -> bool:
    return (gamma / (1.0 + m)) <= (2.0 / L)


def sweep_unrestricted_beta2(
    alpha: float,
    beta1: float,
    eigs: np.ndarray,
    beta2_vals: np.ndarray,
) -> list[dict]:
    l_min, L = float(np.min(eigs)), float(np.max(eigs))
    endpoints = np.array([l_min, L], dtype=np.float64)
    interior = eigs[(eigs > l_min) & (eigs < L)]
    out = []
    for b2 in beta2_vals:
        rho_end = spectral_radius(alpha, beta1, float(b2), endpoints)
        rho_int = spectral_radius(alpha, beta1, float(b2), interior) if len(interior) > 0 else 0.0
        out.append({
            "beta2": float(b2),
            "rho_endpoints": rho_end,
            "rho_interior": rho_int,
            "interior_exceeds": rho_int > rho_end + 1e-12,
        })
    return out


def compute_boundaries(
    methods: list[str],
    kappas: list[float],
    spectrum: str = "geometric",
    dim: int = 50,
    L: float = 1.0,
    seed: int = 42,
) -> list[dict]:
    rows = []
    for kappa in kappas:
        eigs = generate_spectrum(dim, kappa, kind=spectrum, L=L, seed=seed)
        sqrt_k = np.sqrt(kappa)
        beta_opt = ((sqrt_k - 1.0) / (sqrt_k + 1.0)) ** 2
        beta_nes = (sqrt_k - 1.0) / (sqrt_k + 1.0)
        for m in methods:
            if m == "gd":
                b1, b2 = 0.0, 0.0
            elif m == "hb":
                b1, b2 = beta_opt, 0.0
            elif m == "nesterov2":
                b1, b2 = beta_nes, beta_nes
            elif m == "twomom":
                b1, b2 = beta_opt, 0.5 * beta_opt
            else:
                raise ValueError(f"Unknown method for boundary: {m}")
            rh_bound = routh_hurwitz_bound(b1, b2, L)
            alphas = np.linspace(1e-4, rh_bound * 1.2, 120)
            max_stable = 0.0
            for a in alphas:
                if spectral_radius(float(a), b1, b2, eigs) < 1.0:
                    max_stable = float(a)
            rows.append({
                "method": m,
                "kappa": float(kappa),
                "beta1": float(b1),
                "beta2": float(b2),
                "routh_hurwitz_alpha": float(rh_bound),
                "max_stable_alpha": float(max_stable),
            })
    return rows


def peak_transient_norm(
    alpha: float,
    beta1: float,
    beta2: float,
    eigs: np.ndarray,
    max_k: int = 500,
) -> float:
    max_norm = 1.0
    for lam in eigs:
        T = companion_matrix(alpha, beta1, beta2, float(lam))
        P = np.eye(2, dtype=np.float64)
        for _ in range(max_k):
            P = P @ T
            nrm = float(np.linalg.norm(P, ord=2))
            if not np.isfinite(nrm) or nrm > 1e12:
                return float("inf")
            if nrm > max_norm:
                max_norm = nrm
    return max_norm


def kreiss_constant(
    alpha: float,
    beta1: float,
    beta2: float,
    eigs: np.ndarray,
    n_eps: int = 12,
    n_theta: int = 24,
) -> float:
    eps_grid = np.geomspace(1e-4, 1.0, n_eps)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    z_grid = (1.0 + eps_grid[:, None]) * np.exp(1j * thetas[None, :])
    eye2 = np.eye(2, dtype=np.complex128)
    max_k = 0.0
    endpoints = np.array([float(np.min(eigs)), float(np.max(eigs))], dtype=np.float64)
    for lam in endpoints:
        T = companion_matrix(alpha, beta1, beta2, float(lam)).astype(np.complex128)
        for i, eps in enumerate(eps_grid):
            for z in z_grid[i]:
                try:
                    res = np.linalg.inv(z * eye2 - T)
                    val = float(eps * np.linalg.norm(res, ord=2))
                    if np.isfinite(val) and val > max_k:
                        max_k = val
                except np.linalg.LinAlgError:
                    return float("inf")
    return max_k


def crossover_iteration(
    alpha: float,
    beta1: float,
    beta2: float,
    eigs: np.ndarray,
    max_k: int = 500,
) -> int:
    if beta2 <= 0.0:
        return 0
    x0 = np.ones(len(eigs), dtype=np.float64)
    x_a, xp_a = x0.copy(), x0.copy()
    x_b, xp_b = x0.copy(), x0.copy()
    for k in range(1, max_k + 1):
        xn_a = (1.0 + beta1 - alpha * eigs) * x_a - beta1 * xp_a
        xp_a, x_a = x_a, xn_a
        xn_b = (1.0 + beta1 - alpha * (1.0 + beta2) * eigs) * x_b - (beta1 - alpha * beta2 * eigs) * xp_b
        xp_b, x_b = x_b, xn_b
        if float(np.linalg.norm(x_b)) < float(np.linalg.norm(x_a)):
            return k
    return -1


def compute_transient_kreiss(
    kappas: list[float],
    beta2_grid: list[float],
    dim: int = 50,
    L: float = 1.0,
    seed: int = 42,
    max_k: int = 500,
) -> list[dict]:
    rows = []
    for kappa in kappas:
        eigs = generate_spectrum(dim, kappa, kind="geometric", L=L, seed=seed)
        sqrt_k = np.sqrt(kappa)
        beta1 = ((sqrt_k - 1.0) / (sqrt_k + 1.0)) ** 2
        alpha = 4.0 / ((np.sqrt(L) + np.sqrt(L / kappa)) ** 2)
        for b2 in beta2_grid:
            b2_f = float(b2)
            rows.append({
                "kappa": float(kappa),
                "beta2": b2_f,
                "rho": spectral_radius(alpha, beta1, b2_f, eigs),
                "peak_transient": peak_transient_norm(alpha, beta1, b2_f, eigs, max_k=max_k),
                "kreiss_constant": kreiss_constant(alpha, beta1, b2_f, eigs),
                "crossover_k": crossover_iteration(alpha, beta1, b2_f, eigs, max_k=max_k),
            })
    return rows


def _vec_spectral_radius(alpha: float, beta1: float, beta2: float, eigs: np.ndarray) -> np.ndarray:
    tr = 1.0 + beta1 - alpha * (1.0 + beta2) * eigs
    det = beta1 - alpha * beta2 * eigs
    disc = tr * tr - 4.0 * det
    rho = np.empty_like(eigs)
    neg = disc < 0.0
    rho[neg] = np.sqrt(np.maximum(det[neg], 0.0))
    pos = ~neg
    s = np.sqrt(disc[pos])
    rho[pos] = np.maximum(np.abs(0.5 * (tr[pos] + s)), np.abs(0.5 * (tr[pos] - s)))
    return rho


def unrestricted_beta2_sweep(
    kappa: float = 100.0,
    L: float = 1.0,
    n_eig: int = 2000,
) -> list[dict]:
    mu = L / float(kappa)
    eigs = np.linspace(mu, L, n_eig)
    endpoints = np.array([mu, L], dtype=np.float64)
    interior = eigs[1:-1]
    beta1_grid = np.linspace(0.1, 0.99, 10)
    rows = []
    for b1 in beta1_grid:
        b1_f = float(b1)
        b2_min = b1_f / (1.0 - b1_f) + 0.01
        b2_grid = np.geomspace(b2_min, 100.0, 8)
        for b2 in b2_grid:
            b2_f = float(b2)
            h_max = routh_hurwitz_bound(b1_f, b2_f, L)
            for frac in (0.25, 0.5, 0.75, 0.95):
                h = frac * h_max
                rho_end = float(np.max(_vec_spectral_radius(h, b1_f, b2_f, endpoints)))
                rho_int = float(np.max(_vec_spectral_radius(h, b1_f, b2_f, interior)))
                gap = rho_int - rho_end
                rows.append({
                    "beta1": b1_f,
                    "beta2": b2_f,
                    "alpha": float(h),
                    "rho_endpoints": rho_end,
                    "rho_interior": rho_int,
                    "gap": gap,
                    "violation": gap > 1e-10,
                })
    return rows
