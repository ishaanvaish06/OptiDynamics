import numpy as np


SPECTRUM_KINDS = ("two_point", "uniform", "geometric", "clustered")


def generate_spectrum(
    dim: int,
    kappa: float,
    kind: str = "geometric",
    L: float = 1.0,
    seed: int | None = None,
) -> np.ndarray:
    if dim < 1:
        raise ValueError("dim must be >= 1")
    if kappa < 1.0:
        raise ValueError("kappa must be >= 1.0")
    l_min = L / float(kappa)
    if dim == 1:
        return np.array([L], dtype=np.float64)
    if kind == "two_point":
        half = dim // 2
        eigs = np.concatenate([np.full(half, l_min), np.full(dim - half, L)])
    elif kind == "uniform":
        eigs = np.linspace(l_min, L, dim)
    elif kind == "geometric":
        eigs = np.geomspace(l_min, L, dim)
    elif kind == "clustered":
        rng = np.random.default_rng(seed)
        n_low = max(1, dim // 3)
        n_high = max(1, dim // 3)
        n_mid = dim - n_low - n_high
        low = l_min + (L - l_min) * 0.02 * rng.random(n_low)
        high = L - (L - l_min) * 0.02 * rng.random(n_high)
        mid = l_min + (L - l_min) * (0.3 + 0.4 * rng.random(n_mid)) if n_mid > 0 else np.empty(0)
        eigs = np.concatenate([low, mid, high])
        eigs[0] = l_min
        eigs[-1] = L
    else:
        raise ValueError(f"Unknown spectrum kind: {kind}")
    return np.sort(eigs.astype(np.float64))


def make_quadratic(
    dim: int,
    kappa: float,
    kind: str = "geometric",
    L: float = 1.0,
    seed: int | None = 42,
    dtype=np.float64,
):
    rng = np.random.default_rng(seed)
    eigs = generate_spectrum(dim, kappa, kind=kind, L=L, seed=seed).astype(dtype)
    q_mat, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    q_mat = q_mat.astype(dtype)
    A = (q_mat * eigs) @ q_mat.T
    A = dtype(0.5) * (A + A.T)
    x_star = rng.standard_normal(dim).astype(dtype)
    b = A @ x_star
    x0 = x_star + rng.standard_normal(dim).astype(dtype)
    return A, b, x_star, x0, eigs
