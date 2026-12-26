import numpy as np


def _load_tabular_data():
    try:
        from sklearn.datasets import load_breast_cancer
        data = load_breast_cancer()
        X = data.data.astype(np.float64)
        y = data.target.astype(np.float64)
    except ImportError:
        rng = np.random.default_rng(42)
        n, d = 569, 30
        scales = np.geomspace(1e-2, 1e2, d)
        X = rng.standard_normal((n, d)) * scales
        w_true = rng.standard_normal(d)
        y = (X @ w_true > 0).astype(np.float64)
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std
    return X, y


def _run_two_momentum(grad_fn, loss_fn, x0, alpha, beta1, beta2, iters):
    x = x0.copy()
    x_prev = x0.copy()
    losses = []
    grad_prev = grad_fn(x)
    for _ in range(iters):
        losses.append(float(loss_fn(x)))
        grad = grad_fn(x)
        x_next = x - alpha * grad + beta1 * (x - x_prev) - alpha * beta2 * (grad - grad_prev)
        x_prev = x
        grad_prev = grad
        x = x_next
        if not np.all(np.isfinite(x)):
            losses.extend([losses[-1]] * (iters - len(losses)))
            break
    return np.asarray(losses)


def run_real_validation(reg: float = 1e-4, iters: int = 300) -> list[dict]:
    X, y = _load_tabular_data()
    n, d = X.shape
    H_ridge = (X.T @ X) / n + reg * np.eye(d)
    eigs = np.linalg.eigvalsh(H_ridge)
    L = float(np.max(eigs))
    mu = float(np.min(eigs))
    kappa = L / max(mu, 1e-12)
    sqrt_k = np.sqrt(kappa)
    beta1 = ((sqrt_k - 1.0) / (sqrt_k + 1.0)) ** 2
    alpha = 4.0 / ((np.sqrt(L) + np.sqrt(mu)) ** 2)

    y_signed = 2.0 * y - 1.0

    def ridge_loss(w):
        r = X @ w - y
        return 0.5 * np.mean(r * r) + 0.5 * reg * np.dot(w, w)

    def ridge_grad(w):
        return (X.T @ (X @ w - y)) / n + reg * w

    def logistic_loss(w):
        z = -y_signed * (X @ w)
        z_clip = np.clip(z, -50.0, 50.0)
        return np.mean(np.log1p(np.exp(z_clip))) + 0.5 * reg * np.dot(w, w)

    def logistic_grad(w):
        z = -y_signed * (X @ w)
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
        return (X.T @ (-y_signed * sig)) / n + reg * w

    x0 = np.zeros(d, dtype=np.float64)
    rows = []
    problems = [
        ("ridge", ridge_grad, ridge_loss, alpha),
        ("logistic", logistic_grad, logistic_loss, 0.5 / L),
    ]
    for prob_name, g_fn, l_fn, a_val in problems:
        for method_name, b2 in (("hb", 0.0), ("twomom_0.05", 0.05), ("twomom_0.25", 0.25)):
            losses = _run_two_momentum(g_fn, l_fn, x0, a_val, beta1, b2, iters)
            l0 = losses[0] if losses[0] > 0 else 1.0
            overshoot = float(np.max(losses) / l0)
            min_l = float(np.min(losses))
            hit = np.where((losses - min_l) <= 1e-6 * max(l0 - min_l, 1e-12))[0]
            iters_to_tol = int(hit[0]) if len(hit) > 0 else -1
            rows.append({
                "problem": prob_name,
                "method": method_name,
                "beta2": b2,
                "final_loss": float(losses[-1]),
                "overshoot": overshoot,
                "iters_to_tol": iters_to_tol,
                "losses": losses,
            })
    return rows
