import numpy as np
from optiDymamics.spectra import make_quadratic
from optiDymamics.methods import METHODS, run_polyak_hb


def transient_overshoot(dists: np.ndarray) -> float:
    if len(dists) == 0 or dists[0] == 0:
        return 1.0
    return float(np.max(dists) / dists[0])


def run_cg(
    A: np.ndarray,
    b: np.ndarray,
    x_star: np.ndarray,
    x0: np.ndarray,
    iters: int = 300,
    dtype=np.float64,
) -> dict:
    A_d = A.astype(dtype)
    b_d = b.astype(dtype)
    x = x0.astype(dtype).copy()
    r = b_d - A_d @ x
    p = r.copy()
    rs_old = np.dot(r, r)
    dists = []
    eps = dtype(1e-30)
    for _ in range(iters):
        dists.append(float(np.linalg.norm(x - x_star)))
        Ap = A_d @ p
        denom = np.dot(p, Ap) + eps
        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = np.dot(r, r)
        if rs_new < eps:
            dists.extend([float(np.linalg.norm(x - x_star))] * (iters - len(dists)))
            break
        p = r + (rs_new / (rs_old + eps)) * p
        rs_old = rs_new
    return {"method": "cg", "dists": np.asarray(dists[:iters])}


def precision_stress_test(
    kappa: float = 1e5,
    dim: int = 50,
    dtypes: tuple[str, ...] = ("float32", "float64"),
    fstar_noises: tuple[float, ...] = (0.0, 1e-6, 1e-3),
    iters: int = 300,
    seed: int = 42,
) -> list[dict]:
    dtype_map = {"float32": np.float32, "float64": np.float64}
    rows = []
    for dt_name in dtypes:
        dt = dtype_map[dt_name]
        A, b, x_star, x0, eigs = make_quadratic(dim, kappa, kind="geometric", seed=seed, dtype=dt)
        for noise in fstar_noises:
            res = run_polyak_hb(A, b, x_star, x0, eigs, iters=iters, fstar_noise=noise, dtype=dt)
            rows.append({
                "method": "polyak_hb",
                "dtype": dt_name,
                "fstar_noise": float(noise),
                "final_dist": float(res["dists"][-1]),
                "overshoot": transient_overshoot(res["dists"]),
                "dists": res["dists"],
            })
    return rows


def precision_phase_diagram(
    kappas: tuple[float, ...] = (1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7),
    dtypes: tuple[str, ...] = ("float16", "float32", "float64"),
    fstar_noises: tuple[float, ...] = (0.0, 1e-12, 1e-8, 1e-6, 1e-3),
    dim: int = 50,
    iters: int = 300,
    seed: int = 42,
) -> list[dict]:
    dtype_map = {"float16": np.float16, "float32": np.float32, "float64": np.float64}
    rows = []
    for dt_name in dtypes:
        if dt_name not in dtype_map:
            continue
        dt = dtype_map[dt_name]
        for kappa in kappas:
            A, b, x_star, x0, eigs = make_quadratic(dim, kappa, kind="geometric", seed=seed, dtype=dt)
            d0 = float(np.linalg.norm(x0 - x_star))
            d0 = d0 if d0 > 0 else 1.0
            for method_name in ("polyak_hb", "cg", "hb"):
                noises = fstar_noises if method_name == "polyak_hb" else (0.0,)
                for noise in noises:
                    if method_name == "polyak_hb":
                        res = run_polyak_hb(A, b, x_star, x0, eigs, iters=iters, fstar_noise=noise, dtype=dt)
                    elif method_name == "cg":
                        res = run_cg(A, b, x_star, x0, iters=iters, dtype=dt)
                    else:
                        res = METHODS["hb"](A.astype(np.float64), b.astype(np.float64), x_star.astype(np.float64), x0.astype(np.float64), eigs.astype(np.float64), iters=iters)
                    dists = res["dists"]
                    rel_dists = dists / d0
                    hit = np.where(rel_dists <= 1e-6)[0]
                    iters_to_1e6 = int(hit[0]) if len(hit) > 0 else -1
                    final_rel_err = float(rel_dists[-1]) if np.isfinite(rel_dists[-1]) else float("inf")
                    overshoot = transient_overshoot(dists)
                    if not np.isfinite(final_rel_err) or final_rel_err > 1e6:
                        status = "diverged"
                    elif iters_to_1e6 >= 0:
                        status = "converged"
                    else:
                        status = "stagnated"
                    rows.append({
                        "method": method_name,
                        "dtype": dt_name,
                        "kappa": float(kappa),
                        "fstar_noise": float(noise),
                        "iters_to_1e6": iters_to_1e6,
                        "final_rel_err": final_rel_err,
                        "overshoot": overshoot,
                        "status": status,
                    })
    return rows


def classify_point(alpha: float, beta: float, eigs: np.ndarray, iters: int = 100) -> int:
    l_min, L = float(np.min(eigs)), float(np.max(eigs))
    endpoints = np.array([l_min, L], dtype=np.float64)
    max_rho = 0.0
    oscillatory = False
    for lam in endpoints:
        tr = 1.0 + beta - alpha * lam
        det = beta
        disc = tr * tr - 4.0 * det
        if disc < 0:
            oscillatory = True
            rho = float(np.sqrt(max(det, 0.0)))
        else:
            s = np.sqrt(disc)
            rho = float(max(abs(0.5 * (tr + s)), abs(0.5 * (tr - s))))
        if rho > max_rho:
            max_rho = rho
    if max_rho >= 1.0 or not np.isfinite(max_rho):
        return 4
    x = np.ones(len(endpoints), dtype=np.float64)
    x_prev = x.copy()
    d0 = float(np.linalg.norm(x))
    max_d = d0
    for _ in range(iters):
        x_next = (1.0 + beta - alpha * endpoints) * x - beta * x_prev
        x_prev = x
        x = x_next
        d = float(np.linalg.norm(x))
        if not np.isfinite(d) or d > 1e12:
            return 4
        if d > max_d:
            max_d = d
    if max_d > 1.05 * d0:
        return 2
    if d > 1e-10 and (max_rho ** iters) < 1e-12:
        return 3
    if oscillatory:
        return 1
    return 0


def sweep_regimes(
    kappas: list[float],
    grid_n: int = 150,
    L: float = 1.0,
) -> tuple[list[dict], dict]:
    rows = []
    grid_maps = {}
    alpha_min, alpha_max = 1e-3, 2.5 / L
    beta_min, beta_max = 0.0, 0.99
    alphas = np.linspace(alpha_min, alpha_max, grid_n)
    betas = np.linspace(beta_min, beta_max, grid_n)
    for kappa in kappas:
        eigs = np.array([L / kappa, L], dtype=np.float64)
        grid = np.zeros((grid_n, grid_n), dtype=np.int32)
        counts = np.zeros(5, dtype=np.int64)
        for i, b in enumerate(betas):
            for j, a in enumerate(alphas):
                reg = classify_point(float(a), float(b), eigs)
                grid[i, j] = reg
                counts[reg] += 1
        total = grid_n * grid_n
        rows.append({
            "kappa": float(kappa),
            "overdamped_pct": 100.0 * counts[0] / total,
            "underdamped_pct": 100.0 * counts[1] / total,
            "transient_pct": 100.0 * counts[2] / total,
            "stagnated_pct": 100.0 * counts[3] / total,
            "divergent_pct": 100.0 * counts[4] / total,
        })
        grid_maps[float(kappa)] = {
            "grid": grid,
            "alpha_min": alpha_min,
            "alpha_max": alpha_max,
            "beta_min": beta_min,
            "beta_max": beta_max,
        }
    return rows, grid_maps
