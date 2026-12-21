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
