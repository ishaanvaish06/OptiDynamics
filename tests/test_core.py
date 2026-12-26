import numpy as np

from optiDymamics.spectra import SPECTRUM_KINDS, make_quadratic
from optiDymamics.methods import METHODS
from optiDymamics.stability import routh_hurwitz_bound, spectral_radius
from optiDymamics.lyapunov import orvieto_lyapunov


def test_compare_deterministic_and_finite():
    for kind in SPECTRUM_KINDS:
        A1, b1, xs1, x01, eigs1 = make_quadratic(20, 100.0, kind=kind, seed=123)
        A2, b2, xs2, x02, eigs2 = make_quadratic(20, 100.0, kind=kind, seed=123)
        np.testing.assert_allclose(A1, A2)
        for name, fn in METHODS.items():
            r1 = fn(A1, b1, xs1, x01, eigs1, iters=50)
            r2 = fn(A2, b2, xs2, x02, eigs2, iters=50)
            assert np.all(np.isfinite(r1["dists"])), f"{name} produced non-finite dists on {kind}"
            assert np.all(np.isfinite(r1["losses"])), f"{name} produced non-finite losses on {kind}"
            np.testing.assert_allclose(r1["dists"], r2["dists"])


def test_analytical_spectral_radius_gd_hb():
    kappa = 100.0
    A, b, xs, x0, eigs = make_quadratic(30, kappa, kind="geometric", seed=7)
    gd_res = METHODS["gd"](A, b, xs, x0, eigs, iters=10)
    expected_gd = (kappa - 1.0) / (kappa + 1.0)
    assert abs(gd_res["rho_theory"] - expected_gd) < 1e-10

    hb_res = METHODS["hb"](A, b, xs, x0, eigs, iters=10)
    sqrt_k = np.sqrt(kappa)
    expected_hb = (sqrt_k - 1.0) / (sqrt_k + 1.0)
    assert abs(hb_res["rho_theory"] - expected_hb) < 1e-10


def test_routh_hurwitz_matches_spectral_radius_crossing():
    eigs = np.array([0.01, 1.0])
    L = 1.0
    beta1, beta2 = 0.5, 0.25
    rh = routh_hurwitz_bound(beta1, beta2, L)
    assert spectral_radius(rh * 0.99, beta1, beta2, eigs) < 1.0
    assert spectral_radius(rh * 1.01, beta1, beta2, eigs) > 1.0


def test_orvieto_lyapunov_conserved_at_r2():
    A, b, xs, x0, eigs = make_quadratic(15, 50.0, kind="geometric", seed=11)
    res = orvieto_lyapunov(A, b, xs, x0, eigs, r=2.0, h2L=1.5, iters=40)
    diffs = np.abs(np.diff(res["V_full"]))
    assert np.max(diffs) < 1e-10


def test_compare_pairs_cli(tmp_path):
    from optiDymamics.cli import build_parser

    csv_path = tmp_path / "pairs.csv"
    plot_path = tmp_path / "pairs.png"
    parser = build_parser()
    args = parser.parse_args([
        "compare-pairs",
        "--dim", "20",
        "--kappa", "100",
        "--iters", "40",
        "--out", str(csv_path),
        "--plot", str(plot_path),
    ])
    args.func(args)
    assert csv_path.exists()
    assert plot_path.exists()
    content = csv_path.read_text()
    assert "gd+hb" in content
    assert "gd+nesterov" in content


def test_report_pairs_cli(tmp_path):
    from optiDymamics.cli import build_parser

    md_path = tmp_path / "report.md"
    html_path = tmp_path / "report.html"
    parser = build_parser()
    args = parser.parse_args([
        "report-pairs",
        "--dim", "15",
        "--iters", "30",
        "--out-md", str(md_path),
        "--out-html", str(html_path),
    ])
    args.func(args)
    assert md_path.exists()
    assert html_path.exists()
    assert "Comparative Analysis Report" in md_path.read_text()
    assert "Plotly.newPlot" in html_path.read_text()


def test_gate0_polyak_hb_converges_float64():
    A, b, xs, x0, eigs = make_quadratic(100, 1e4, kind="geometric", seed=42, dtype=np.float64)
    res = METHODS["polyak_hb"](A, b, xs, x0, eigs, iters=500, fstar_noise=0.0, dtype=np.float64)
    assert np.all(np.isfinite(res["dists"]))
    assert res["dists"][-1] < res["dists"][0] * 1e-3


def test_kreiss_and_peak_transient_bounds():
    from optiDymamics.stability import kreiss_constant, peak_transient_norm

    eigs = np.array([0.01, 1.0])
    M = peak_transient_norm(1.5, 0.5, 0.0, eigs, max_k=50)
    K = kreiss_constant(1.5, 0.5, 0.0, eigs)
    assert M >= 1.0
    assert K >= 1.0


def test_unrestricted_beta2_finite():
    from optiDymamics.stability import unrestricted_beta2_sweep

    rows = unrestricted_beta2_sweep(kappa=100.0, n_eig=200)
    assert len(rows) > 0
    assert all(np.isfinite(r["gap"]) for r in rows)


def test_real_benchmarks_end_to_end():
    from optiDymamics.real_benchmarks import run_real_validation

    rows = run_real_validation(reg=1e-4, iters=50)
    assert len(rows) == 6
    assert all(np.isfinite(r["final_loss"]) for r in rows)
