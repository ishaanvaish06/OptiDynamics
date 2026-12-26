import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _ensure_parent(path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def plot_compare(results: list[dict], out_path: str, title: str = "Method Comparison"):
    _ensure_parent(out_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for res in results:
        iters = np.arange(len(res["dists"]))
        label = res["method"]
        axes[0].semilogy(iters, np.maximum(res["dists"], 1e-16), label=label)
        axes[1].semilogy(iters, np.maximum(res["losses"], 1e-16), label=label)
    axes[0].set_title("Distance to Optimum")
    axes[0].set_xlabel("Iteration k")
    axes[0].set_ylabel(r"$\|x_k - x^*\|_2$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set_title("Suboptimality")
    axes[1].set_xlabel("Iteration k")
    axes[1].set_ylabel(r"$f(x_k) - f^*$")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_compare_pairs(
    gd_res: dict,
    hb_res: dict,
    nesterov_results: list[dict],
    out_path: str,
    title: str = "GD + HB vs GD + Nesterov",
):
    """Plot GD+HB and GD+Nesterov side by side on a shared y-axis."""
    _ensure_parent(out_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    panels = [
        ("GD + HB", [gd_res, hb_res]),
        ("GD + Nesterov", [gd_res, *nesterov_results]),
    ]
    for ax, (panel_title, group) in zip(axes, panels):
        for res in group:
            iters = np.arange(len(res["dists"]))
            ax.semilogy(iters, np.maximum(res["dists"], 1e-16), label=res["method"])
        ax.set_title(panel_title)
        ax.set_xlabel("Iteration k")
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[0].set_ylabel(r"$\|x_k - x^*\|_2$")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_boundaries(boundary_rows: list[dict], out_path: str):
    _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(8, 6))
    methods = sorted(set(r["method"] for r in boundary_rows))
    for m in methods:
        sub = [r for r in boundary_rows if r["method"] == m]
        sub.sort(key=lambda r: r["kappa"])
        ax.loglog([r["kappa"] for r in sub], [r["max_stable_alpha"] for r in sub], marker="o", label=m)
    ax.set_xlabel(r"Condition Number $\kappa$")
    ax.set_ylabel(r"Max Stable Step Size $\alpha$")
    ax.set_title("Stability Boundaries vs Conditioning")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_lyapunov(lyap_data: dict, out_path: str):
    _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, vals in lyap_data.items():
        ax.semilogy(np.arange(len(vals)), np.maximum(vals, 1e-16), label=label)
    ax.set_xlabel("Iteration k")
    ax.set_ylabel("Lyapunov Value")
    ax.set_title("Orvieto Lyapunov & Cross-Term Dynamics")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_precision(rows: list[dict], out_path: str):
    _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(9, 5))
    for row in rows:
        label = f"{row['dtype']} noise={row['fstar_noise']}"
        ax.semilogy(np.arange(len(row["dists"])), np.maximum(row["dists"], 1e-16), label=label)
    ax.set_xlabel("Iteration k")
    ax.set_ylabel(r"$\|x_k - x^*\|_2$")
    ax.set_title("Precision & Inexact f* Stress Test")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_regimes(grid_maps: dict, out_path: str):
    _ensure_parent(out_path)
    kappas = sorted(grid_maps.keys())
    fig, axes = plt.subplots(1, len(kappas), figsize=(5 * len(kappas), 4.5), squeeze=False)
    for idx, k in enumerate(kappas):
        ax = axes[0, idx]
        info = grid_maps[k]
        im = ax.imshow(
            info["grid"],
            origin="lower",
            aspect="auto",
            extent=[info["alpha_min"], info["alpha_max"], info["beta_min"], info["beta_max"]],
            cmap="tab10",
            vmin=0,
            vmax=4,
        )
        ax.set_title(f"kappa={k:g}")
        ax.set_xlabel(r"$\alpha$")
        ax.set_ylabel(r"$\beta$")
    fig.colorbar(im, ax=axes.ravel().tolist(), ticks=[0, 1, 2, 3, 4], label="Regime (0-4)")
    fig.suptitle("5-Regime Dynamical Classifier")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_transient_kreiss(rows: list[dict], out_path: str):
    _ensure_parent(out_path)
    kappas = sorted(set(r["kappa"] for r in rows))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    metrics = [
        ("rho", "Spectral Radius rho(T)", False),
        ("peak_transient", "Peak Transient Norm M", True),
        ("kreiss_constant", "Kreiss Constant K(T)", True),
    ]
    for ax, (key, title, logy) in zip(axes, metrics):
        for kappa in kappas:
            sub = [r for r in rows if r["kappa"] == kappa]
            sub.sort(key=lambda r: r["beta2"])
            b2s = [r["beta2"] for r in sub]
            vals = [r[key] for r in sub]
            if logy:
                ax.semilogy(b2s, vals, marker="o", label=f"kappa={kappa:g}")
            else:
                ax.plot(b2s, vals, marker="o", label=f"kappa={kappa:g}")
        ax.set_xlabel("beta2")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_phase_diagram(rows: list[dict], out_path: str):
    _ensure_parent(out_path)
    dtypes = ["float16", "float32", "float64"]
    kappas = sorted(set(r["kappa"] for r in rows))
    noises = sorted(set(r["fstar_noise"] for r in rows if r["method"] == "polyak_hb"))
    status_map = {"converged": 0, "stagnated": 1, "diverged": 2}
    fig, axes = plt.subplots(1, len(dtypes), figsize=(4.5 * len(dtypes), 4.0), sharey=True)
    if len(dtypes) == 1:
        axes = [axes]
    for ax, dt in zip(axes, dtypes):
        grid = np.ones((len(noises), len(kappas)))
        for i, n in enumerate(noises):
            for j, k in enumerate(kappas):
                match = [r for r in rows if r["method"] == "polyak_hb" and r["dtype"] == dt and r["kappa"] == k and r["fstar_noise"] == n]
                if match:
                    grid[i, j] = status_map.get(match[0]["status"], 1)
        im = ax.imshow(grid, origin="lower", aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=2)
        ax.set_xticks(range(len(kappas)))
        ax.set_xticklabels([f"{k:.0e}" for k in kappas], rotation=45, fontsize=7)
        ax.set_yticks(range(len(noises)))
        ax.set_yticklabels([f"{n:g}" for n in noises], fontsize=8)
        ax.set_title(dt)
        ax.set_xlabel("kappa")
    axes[0].set_ylabel("fstar_noise")
    fig.colorbar(im, ax=axes, ticks=[0, 1, 2], label="0:converged, 1:stagnated, 2:diverged")
    fig.suptitle("Polyak-HB Precision Phase Diagram")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_real_validation(rows: list[dict], out_path: str):
    _ensure_parent(out_path)
    problems = ["ridge", "logistic"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, prob in zip(axes, problems):
        for r in rows:
            if r["problem"] == prob:
                ax.semilogy(np.maximum(r["losses"], 1e-16), label=f"{r['method']} (b2={r['beta2']})")
        ax.set_title(f"{prob.capitalize()} Regression")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Loss")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
