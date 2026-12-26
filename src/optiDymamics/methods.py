import numpy as np


def _record_step(x, x_star, A, b, f_star):
    diff = x - x_star
    dist = float(np.linalg.norm(diff))
    grad = A @ x - b
    grad_norm = float(np.linalg.norm(grad))
    loss = float(0.5 * np.dot(diff, A @ diff))
    return dist, max(loss, 0.0), grad_norm


def run_gd(A, b, x_star, x0, eigs, iters: int = 300, alpha: float | None = None):
    l_min, L = float(np.min(eigs)), float(np.max(eigs))
    if alpha is None:
        alpha = 2.0 / (L + l_min)
    rho_theory = max(abs(1.0 - alpha * l_min), abs(1.0 - alpha * L))
    x = x0.copy()
    dists, losses, grads = [], [], []
    for _ in range(iters):
        d, l, g = _record_step(x, x_star, A, b, 0.0)
        dists.append(d)
        losses.append(l)
        grads.append(g)
        grad = A @ x - b
        x = x - alpha * grad
    return {
        "method": "gd",
        "rho_theory": rho_theory,
        "dists": np.asarray(dists),
        "losses": np.asarray(losses),
        "grads": np.asarray(grads),
    }


def run_hb_fixed(
    A,
    b,
    x_star,
    x0,
    eigs,
    iters: int = 300,
    alpha: float | None = None,
    beta: float | None = None,
):
    l_min, L = float(np.min(eigs)), float(np.max(eigs))
    if alpha is None or beta is None:
        sqrt_l, sqrt_L = np.sqrt(l_min), np.sqrt(L)
        alpha = 4.0 / (sqrt_L + sqrt_l) ** 2
        beta = ((sqrt_L - sqrt_l) / (sqrt_L + sqrt_l)) ** 2
    rho_theory = _companion_rho(alpha, beta, 0.0, eigs)
    x = x0.copy()
    x_prev = x0.copy()
    dists, losses, grads = [], [], []
    for _ in range(iters):
        d, l, g = _record_step(x, x_star, A, b, 0.0)
        dists.append(d)
        losses.append(l)
        grads.append(g)
        grad = A @ x - b
        x_next = x - alpha * grad + beta * (x - x_prev)
        x_prev = x
        x = x_next
    return {
        "method": "hb",
        "rho_theory": rho_theory,
        "dists": np.asarray(dists),
        "losses": np.asarray(losses),
        "grads": np.asarray(grads),
    }


def run_nesterov1(A, b, x_star, x0, eigs, iters: int = 300):
    l_min, L = float(np.min(eigs)), float(np.max(eigs))
    kappa = L / l_min
    alpha = 1.0 / L
    sqrt_k = np.sqrt(kappa)
    beta = (sqrt_k - 1.0) / (sqrt_k + 1.0)
    rho_theory = _companion_rho(alpha, beta, beta, eigs)
    x = x0.copy()
    y = x0.copy()
    dists, losses, grads = [], [], []
    for _ in range(iters):
        d, l, g = _record_step(x, x_star, A, b, 0.0)
        dists.append(d)
        losses.append(l)
        grads.append(g)
        grad_y = A @ y - b
        x_next = y - alpha * grad_y
        y = x_next + beta * (x_next - x)
        x = x_next
    return {
        "method": "nesterov1",
        "rho_theory": rho_theory,
        "dists": np.asarray(dists),
        "losses": np.asarray(losses),
        "grads": np.asarray(grads),
    }


def run_nesterov2(A, b, x_star, x0, eigs, iters: int = 300):
    l_min, L = float(np.min(eigs)), float(np.max(eigs))
    alpha = 4.0 / (3.0 * L + l_min)
    sqrt_k = np.sqrt(L / l_min)
    beta = (sqrt_k - 1.0) / (sqrt_k + 1.0)
    rho_theory = _companion_rho(alpha, beta, beta, eigs)
    x = x0.copy()
    x_prev = x0.copy()
    dists, losses, grads = [], [], []
    for _ in range(iters):
        d, l, g = _record_step(x, x_star, A, b, 0.0)
        dists.append(d)
        losses.append(l)
        grads.append(g)
        grad_x = A @ x - b
        grad_prev = A @ x_prev - b
        x_next = x - alpha * ((1.0 + beta) * grad_x - beta * grad_prev) + beta * (x - x_prev)
        x_prev = x
        x = x_next
    return {
        "method": "nesterov2",
        "rho_theory": rho_theory,
        "dists": np.asarray(dists),
        "losses": np.asarray(losses),
        "grads": np.asarray(grads),
    }


def run_hbr(A, b, x_star, x0, eigs, iters: int = 300, r: float = 2.0):
    l_min, L = float(np.min(eigs)), float(np.max(eigs))
    kappa = L / l_min
    sqrt_k = np.sqrt(kappa)
    alpha = min(2.0 * r / ((sqrt_k + 1.0) * L) * sqrt_k, 1.8 / L)
    beta = max(0.0, 1.0 - r / max(sqrt_k, r + 1e-6))
    rho_theory = _companion_rho(alpha, beta, 0.0, eigs)
    x = x0.copy()
    x_prev = x0.copy()
    dists, losses, grads = [], [], []
    for _ in range(iters):
        d, l, g = _record_step(x, x_star, A, b, 0.0)
        dists.append(d)
        losses.append(l)
        grads.append(g)
        grad = A @ x - b
        x_next = x - alpha * grad + beta * (x - x_prev)
        x_prev = x
        x = x_next
    return {
        "method": "hbr",
        "rho_theory": rho_theory,
        "dists": np.asarray(dists),
        "losses": np.asarray(losses),
        "grads": np.asarray(grads),
    }


def run_polyak_hb(
    A,
    b,
    x_star,
    x0,
    eigs,
    iters: int = 300,
    fstar_noise: float = 0.0,
    dtype=None,
):
    if dtype is None:
        dtype = x0.dtype.type
    f_star_exact = dtype(0.5 * np.dot(x_star, A @ x_star) - np.dot(b, x_star))
    f_star_hat = dtype(f_star_exact + fstar_noise)
    x = x0.astype(dtype).copy()
    x_prev = x.copy()
    dists, losses, grads = [], [], []
    eps = dtype(1e-30)
    for k in range(iters):
        if not np.all(np.isfinite(x)):
            if dists:
                dists.extend([dists[-1]] * (iters - len(dists)))
                losses.extend([losses[-1]] * (iters - len(losses)))
                grads.extend([grads[-1]] * (iters - len(grads)))
            break
        d, l, g = _record_step(x, x_star, A, b, 0.0)
        dists.append(d)
        losses.append(l)
        grads.append(g)
        grad = A @ x - b
        f_val = float(0.5 * np.dot(x, A @ x) - np.dot(b, x))
        gap_f = max(f_val - float(f_star_hat), 0.0)
        g_norm2 = float(np.dot(grad, grad))
        if not np.isfinite(gap_f) or not np.isfinite(g_norm2) or g_norm2 <= 1e-30:
            gamma_f = 0.0
            beta_f = 0.0
            x_next = x.copy()
        elif k == 0:
            gamma_f = gap_f / g_norm2
            beta_f = 0.0
            x_next = x - dtype(gamma_f) * grad
        else:
            dx = x - x_prev
            dx_norm2 = float(np.dot(dx, dx))
            g_dot_dx = float(np.dot(grad, dx))
            det = g_norm2 * dx_norm2 - g_dot_dx * g_dot_dx
            if np.isfinite(det) and det > 1e-30 and gap_f > 0.0:
                gamma_f = (gap_f * dx_norm2) / det
                beta_f = -(gap_f * g_dot_dx) / det
                if not np.isfinite(gamma_f) or not np.isfinite(beta_f):
                    gamma_f = gap_f / g_norm2
                    beta_f = 0.0
                    x_next = x - dtype(gamma_f) * grad
                else:
                    beta_f = float(np.clip(beta_f, -0.99, 0.99))
                    x_next = x - dtype(gamma_f) * grad + dtype(beta_f) * dx
            else:
                gamma_f = gap_f / g_norm2
                x_next = x - dtype(gamma_f) * grad
        if not np.all(np.isfinite(x_next)):
            dists.extend([dists[-1]] * (iters - len(dists)))
            losses.extend([losses[-1]] * (iters - len(losses)))
            grads.extend([grads[-1]] * (iters - len(grads)))
            break
        x_prev = x
        x = x_next
    return {
        "method": "polyak_hb",
        "rho_theory": float("nan"),
        "dists": np.asarray(dists),
        "losses": np.asarray(losses),
        "grads": np.asarray(grads),
    }


def _companion_rho(alpha: float, beta1: float, beta2: float, eigs: np.ndarray) -> float:
    max_rho = 0.0
    for lam in eigs:
        t00 = 1.0 + beta1 - alpha * (1.0 + beta2) * lam
        t01 = -beta1 + alpha * beta2 * lam
        mat = np.array([[t00, t01], [1.0, 0.0]], dtype=np.float64)
        rho = float(np.max(np.abs(np.linalg.eigvals(mat))))
        if rho > max_rho:
            max_rho = rho
    return max_rho


METHODS = {
    "gd": run_gd,
    "hb": run_hb_fixed,
    "nesterov1": run_nesterov1,
    "nesterov2": run_nesterov2,
    "hbr": run_hbr,
    "polyak_hb": run_polyak_hb,
}
