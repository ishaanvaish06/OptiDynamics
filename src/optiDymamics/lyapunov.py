import numpy as np


def orvieto_lyapunov(
    A: np.ndarray,
    b: np.ndarray,
    x_star: np.ndarray,
    x0: np.ndarray,
    eigs: np.ndarray,
    r: float = 2.0,
    h2L: float = 2.0,
    iters: int = 200,
) -> dict:
    L = float(np.max(eigs))
    h = np.sqrt(h2L / L)
    alpha = h * h
    beta = max(0.0, 1.0 - r * h * np.sqrt(float(np.min(eigs))))
    if r == 2.0:
        beta = 1.0
    x = x0.copy()
    x_prev = x0.copy()
    v_full = []
    v_no_cross = []
    for _ in range(iters):
        diff = x - x_star
        diff_prev = x_prev - x_star
        vel = x - x_prev
        v11 = float(0.5 * np.dot(diff, A @ diff_prev))
        v2 = float(0.5 * np.dot(vel, vel) / alpha)
        v12 = float(0.5 * (r - 2.0) * np.dot(diff, vel) / np.sqrt(alpha))
        v_full.append(max(v11 + v12 + v2, 0.0))
        v_no_cross.append(max(v11 + v2, 0.0))
        grad = A @ x - b
        x_next = x - alpha * grad + beta * (x - x_prev)
        x_prev = x
        x = x_next
    return {
        "r": r,
        "h2L": h2L,
        "V_full": np.asarray(v_full),
        "V_no_cross": np.asarray(v_no_cross),
    }


def sdp_tightness_check(l_min: float, L: float, gamma: float, delta: float) -> float | None:
    try:
        import cvxpy as cp
    except ImportError:
        return None
    rho2 = cp.Variable(nonneg=True)
    p = cp.Variable((2, 2), symmetric=True)
    constraints = [p >> np.eye(2) * 1e-6]
    for lam in (l_min, L):
        t00 = 1.0 + delta - gamma * lam
        t01 = -delta
        T = np.array([[t00, t01], [1.0, 0.0]])
        constraints.append(T.T @ p @ T << rho2 * p)
    prob = cp.Problem(cp.Minimize(rho2), constraints)
    prob.solve(solver=cp.SCS, verbose=False)
    if prob.value is None:
        return None
    return float(np.sqrt(max(prob.value, 0.0)))
