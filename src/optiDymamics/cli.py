import argparse
import csv
import os
import numpy as np

from optiDymamics.spectra import SPECTRUM_KINDS, make_quadratic
from optiDymamics.methods import METHODS
from optiDymamics.stability import compute_boundaries
from optiDymamics.lyapunov import orvieto_lyapunov
from optiDymamics.simulate import precision_phase_diagram, precision_stress_test, sweep_regimes
from optiDymamics.report import run_scenarios, write_interactive_html, write_markdown_report
from optiDymamics.plots import (
    plot_compare,
    plot_compare_pairs,
    plot_boundaries,
    plot_lyapunov,
    plot_precision,
    plot_regimes,
    plot_transient_kreiss,
    plot_phase_diagram,
    plot_real_validation,
)
from optiDymamics.real_benchmarks import run_real_validation
from optiDymamics.stability import compute_boundaries, compute_transient_kreiss, unrestricted_beta2_sweep


def _write_csv(path: str, fieldnames: list[str], rows: list[dict]):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})


def _cmd_compare(args):
    A, b, x_star, x0, eigs = make_quadratic(
        args.dim, args.kappa, kind=args.spectrum, seed=args.seed
    )
    results = []
    for name, fn in METHODS.items():
        res = fn(A, b, x_star, x0, eigs, iters=args.iters)
        results.append(res)

    print(f"{'method':<12} {'rho_theory':>12} {'final_dist':>12} {'final_loss':>12} {'final_grad':>12}")
    for res in results:
        print(
            f"{res['method']:<12} {res['rho_theory']:>12.6g} "
            f"{res['dists'][-1]:>12.4e} {res['losses'][-1]:>12.4e} {res['grads'][-1]:>12.4e}"
        )

    if args.out:
        rows = []
        for res in results:
            for k in range(len(res["dists"])):
                rows.append({
                    "method": res["method"],
                    "iter": k,
                    "dist": float(res["dists"][k]),
                    "loss": float(res["losses"][k]),
                    "grad": float(res["grads"][k]),
                })
        _write_csv(args.out, ["method", "iter", "dist", "loss", "grad"], rows)

    if args.plot:
        plot_compare(
            results,
            args.plot,
            title=f"Comparison (dim={args.dim}, kappa={args.kappa:g}, {args.spectrum})",
        )


def _print_pair_table(pair_label: str, group: list[dict]):
    print(f"\n=== {pair_label} ===")
    print(f"{'method':<12} {'rho_theory':>12} {'final_dist':>12} {'final_loss':>12} {'final_grad':>12}")
    for res in group:
        print(
            f"{res['method']:<12} {res['rho_theory']:>12.6g} "
            f"{res['dists'][-1]:>12.4e} {res['losses'][-1]:>12.4e} {res['grads'][-1]:>12.4e}"
        )


def _cmd_compare_pairs(args):
    """Compare GD+HB side by side against GD+Nesterov on the same quadratic."""
    A, b, x_star, x0, eigs = make_quadratic(
        args.dim, args.kappa, kind=args.spectrum, seed=args.seed
    )
    gd_res = METHODS["gd"](A, b, x_star, x0, eigs, iters=args.iters)
    hb_res = METHODS["hb"](A, b, x_star, x0, eigs, iters=args.iters)
    nesterov_names = ["nesterov1", "nesterov2"] if args.nesterov == "both" else [args.nesterov]
    nesterov_results = [
        METHODS[name](A, b, x_star, x0, eigs, iters=args.iters) for name in nesterov_names
    ]

    _print_pair_table("Pair 1: GD + HB", [gd_res, hb_res])
    _print_pair_table("Pair 2: GD + Nesterov", [gd_res, *nesterov_results])

    print("\n=== Summary vs GD ===")
    gd_dist = max(float(gd_res["dists"][-1]), 1e-300)
    for pair_label, res in [("GD+HB", hb_res)] + [("GD+Nesterov", r) for r in nesterov_results]:
        dist_ratio = float(res["dists"][-1]) / gd_dist
        print(
            f"{pair_label:<12} {res['method']:<12} "
            f"rho_ratio={res['rho_theory'] / gd_res['rho_theory']:.4f} "
            f"dist_ratio={dist_ratio:.4e}"
        )

    if args.out:
        rows = []
        for pair_label, group in [("gd+hb", [gd_res, hb_res]), ("gd+nesterov", [gd_res, *nesterov_results])]:
            for res in group:
                for k in range(len(res["dists"])):
                    rows.append({
                        "pair": pair_label,
                        "method": res["method"],
                        "iter": k,
                        "dist": float(res["dists"][k]),
                        "loss": float(res["losses"][k]),
                        "grad": float(res["grads"][k]),
                    })
        _write_csv(args.out, ["pair", "method", "iter", "dist", "loss", "grad"], rows)

    if args.plot:
        plot_compare_pairs(
            gd_res,
            hb_res,
            nesterov_results,
            args.plot,
            title=f"GD + HB vs GD + Nesterov (dim={args.dim}, kappa={args.kappa:g}, {args.spectrum})",
        )


def _cmd_report_pairs(args):
    """Run multi-scenario GD+HB vs GD+Nesterov comparison and generate reports."""
    scenario_results = run_scenarios(dim=args.dim, iters=args.iters, seed=args.seed)
    print(f"{'Scenario':<42} {'Winner':<26} {'HB Dist':>12} {'Best Nest':>12}")
    for item in scenario_results:
        sc = item["scenario"]
        hb_d = float(item["hb"]["dists"][-1])
        best_n = min(item["nesterov"], key=lambda r: float(r["dists"][-1]))
        print(f"{sc['name']:<42} {item['analysis']['winner']:<26} {hb_d:>12.3e} {float(best_n['dists'][-1]):>12.3e}")

    if args.out_md:
        write_markdown_report(scenario_results, args.out_md)
        print(f"Markdown report written to {args.out_md}")
    if args.out_html:
        write_interactive_html(scenario_results, args.out_html)
        print(f"Interactive HTML report written to {args.out_html}")


def _cmd_boundary(args):
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    kappas = [float(k.strip()) for k in args.kappa.split(",") if k.strip()]
    rows = compute_boundaries(methods, kappas, spectrum=args.spectrum, dim=args.dim, seed=args.seed)
    print(f"{'method':<12} {'kappa':>10} {'rh_alpha':>12} {'max_stable':>12}")
    for r in rows:
        print(f"{r['method']:<12} {r['kappa']:>10.4g} {r['routh_hurwitz_alpha']:>12.6g} {r['max_stable_alpha']:>12.6g}")
    if args.out:
        _write_csv(
            args.out,
            ["method", "kappa", "beta1", "beta2", "routh_hurwitz_alpha", "max_stable_alpha"],
            rows,
        )
    if args.plot:
        plot_boundaries(rows, args.plot)


def _cmd_lyapunov(args):
    r_vals = [float(v.strip()) for v in args.r.split(",") if v.strip()]
    A, b, x_star, x0, eigs = make_quadratic(args.dim, args.kappa, kind="geometric", seed=args.seed)
    lyap_data = {}
    for r in r_vals:
        res = orvieto_lyapunov(A, b, x_star, x0, eigs, r=r, iters=args.iters)
        lyap_data[f"r={r:g} full"] = res["V_full"]
        lyap_data[f"r={r:g} no-cross"] = res["V_no_cross"]
        print(f"r={r:g}: V_full[0]={res['V_full'][0]:.4e}, V_full[-1]={res['V_full'][-1]:.4e}")
    if args.plot:
        plot_lyapunov(lyap_data, args.plot)


def _cmd_precision(args):
    dtypes = tuple(d.strip() for d in args.dtypes.split(",") if d.strip())
    noises = tuple(float(n.strip()) for n in args.fstar_noise.split(",") if n.strip())
    if args.phase_diagram:
        kappas = tuple(float(k.strip()) for k in args.kappas.split(",") if k.strip())
        rows = precision_phase_diagram(
            kappas=kappas,
            dtypes=dtypes,
            fstar_noises=noises,
            dim=args.dim,
            iters=args.iters,
            seed=args.seed,
        )
        print(f"phase_diagram rows={len(rows)}")
        if args.out:
            _write_csv(args.out, ["method", "dtype", "kappa", "fstar_noise", "iters_to_1e6", "final_rel_err", "overshoot", "status"], rows)
        if args.plot:
            plot_phase_diagram(rows, args.plot)
        return
    rows = precision_stress_test(
        kappa=args.kappa,
        dim=args.dim,
        dtypes=dtypes,
        fstar_noises=noises,
        iters=args.iters,
        seed=args.seed,
    )
    print(f"{'dtype':<10} {'fstar_noise':>12} {'final_dist':>12} {'overshoot':>10}")
    for r in rows:
        print(f"{r['dtype']:<10} {r['fstar_noise']:>12.4e} {r['final_dist']:>12.4e} {r['overshoot']:>10.4f}")
    if args.out:
        _write_csv(args.out, ["method", "dtype", "fstar_noise", "final_dist", "overshoot"], rows)
    if args.plot:
        plot_precision(rows, args.plot)


def _cmd_sweep(args):
    kappas = [float(k.strip()) for k in args.kappa.split(",") if k.strip()]
    grid_n = int(args.grid.lower().split("x")[0])
    rows, grid_maps = sweep_regimes(kappas, grid_n=grid_n)
    print(f"{'kappa':>10} {'over%':>8} {'under%':>8} {'trans%':>8} {'stag%':>8} {'div%':>8}")
    for r in rows:
        print(
            f"{r['kappa']:>10.4g} {r['overdamped_pct']:>8.2f} {r['underdamped_pct']:>8.2f} "
            f"{r['transient_pct']:>8.2f} {r['stagnated_pct']:>8.2f} {r['divergent_pct']:>8.2f}"
        )
    if args.out:
        _write_csv(
            args.out,
            ["kappa", "overdamped_pct", "underdamped_pct", "transient_pct", "stagnated_pct", "divergent_pct"],
            rows,
        )
    if args.plot:
        plot_regimes(grid_maps, args.plot)


def _cmd_verify_polyak(args):
    A, b, x_star, x0, eigs = make_quadratic(args.dim, args.kappa, kind="geometric", seed=args.seed, dtype=np.float64)
    res = METHODS["polyak_hb"](A, b, x_star, x0, eigs, iters=args.iters, fstar_noise=0.0, dtype=np.float64)
    print(f"polyak_hb float64 (d={args.dim}, kappa={args.kappa:g}, iters={args.iters}): final_dist={res['dists'][-1]:.4e}, final_loss={res['losses'][-1]:.4e}")
    if args.plot:
        plot_compare([res], args.plot, title=f"Polyak-HB Verification (d={args.dim}, kappa={args.kappa:g})")


def _cmd_transient(args):
    kappas = [float(k.strip()) for k in args.kappa.split(",") if k.strip()]
    beta2_grid = [float(b.strip()) for b in args.beta2_grid.split(",") if b.strip()]
    rows = compute_transient_kreiss(kappas, beta2_grid, dim=args.dim, seed=args.seed)
    print(f"{'kappa':>10} {'beta2':>8} {'rho':>10} {'peak_M':>12} {'kreiss_K':>12} {'K*':>8}")
    for r in rows:
        print(f"{r['kappa']:>10.4g} {r['beta2']:>8.3f} {r['rho']:>10.6f} {r['peak_transient']:>12.4e} {r['kreiss_constant']:>12.4e} {r['crossover_k']:>8d}")
    if args.out:
        _write_csv(args.out, ["kappa", "beta2", "rho", "peak_transient", "kreiss_constant", "crossover_k"], rows)
    if args.plot:
        plot_transient_kreiss(rows, args.plot)


def _cmd_unrestricted_beta2(args):
    rows = unrestricted_beta2_sweep(kappa=args.kappa)
    violations = [r for r in rows if r["violation"]]
    max_gap = max(r["gap"] for r in rows)
    print(f"checked={len(rows)}, violations={len(violations)}, max_gap={max_gap:.4e}")
    if args.out:
        _write_csv(args.out, ["beta1", "beta2", "alpha", "rho_endpoints", "rho_interior", "gap", "violation"], rows)


def _cmd_validate_real(args):
    rows = run_real_validation(reg=args.reg, iters=args.iters)
    print(f"{'problem':<10} {'method':<14} {'beta2':>8} {'final_loss':>12} {'overshoot':>10} {'iters_tol':>10}")
    for r in rows:
        print(f"{r['problem']:<10} {r['method']:<14} {r['beta2']:>8.3f} {r['final_loss']:>12.4e} {r['overshoot']:>10.4f} {r['iters_to_tol']:>10d}")
    if args.out:
        _write_csv(args.out, ["problem", "method", "beta2", "final_loss", "overshoot", "iters_to_tol"], rows)
    if args.plot:
        plot_real_validation(rows, args.plot)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="optiDymamics")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--dim", type=int, default=50)
    p_cmp.add_argument("--kappa", type=float, default=100.0)
    p_cmp.add_argument("--spectrum", choices=SPECTRUM_KINDS, default="geometric")
    p_cmp.add_argument("--iters", type=int, default=300)
    p_cmp.add_argument("--seed", type=int, default=42)
    p_cmp.add_argument("--out", type=str, default=None)
    p_cmp.add_argument("--plot", type=str, default=None)
    p_cmp.set_defaults(func=_cmd_compare)

    p_pairs = sub.add_parser("compare-pairs")
    p_pairs.add_argument("--dim", type=int, default=50)
    p_pairs.add_argument("--kappa", type=float, default=100.0)
    p_pairs.add_argument("--spectrum", choices=SPECTRUM_KINDS, default="geometric")
    p_pairs.add_argument("--iters", type=int, default=300)
    p_pairs.add_argument("--seed", type=int, default=42)
    p_pairs.add_argument("--nesterov", choices=["nesterov1", "nesterov2", "both"], default="both")
    p_pairs.add_argument("--out", type=str, default=None)
    p_pairs.add_argument("--plot", type=str, default=None)
    p_pairs.set_defaults(func=_cmd_compare_pairs)

    p_rep = sub.add_parser("report-pairs")
    p_rep.add_argument("--dim", type=int, default=50)
    p_rep.add_argument("--iters", type=int, default=300)
    p_rep.add_argument("--seed", type=int, default=42)
    p_rep.add_argument("--out-md", type=str, default="results/pairs_report.md")
    p_rep.add_argument("--out-html", type=str, default="results/pairs_report.html")
    p_rep.set_defaults(func=_cmd_report_pairs)

    p_bnd = sub.add_parser("boundary")
    p_bnd.add_argument("--methods", type=str, default="gd,hb,nesterov2,twomom")
    p_bnd.add_argument("--kappa", type=str, default="10,100,1000")
    p_bnd.add_argument("--spectrum", choices=SPECTRUM_KINDS, default="geometric")
    p_bnd.add_argument("--dim", type=int, default=50)
    p_bnd.add_argument("--seed", type=int, default=42)
    p_bnd.add_argument("--out", type=str, default=None)
    p_bnd.add_argument("--plot", type=str, default=None)
    p_bnd.set_defaults(func=_cmd_boundary)

    p_lyp = sub.add_parser("lyapunov")
    p_lyp.add_argument("--method", type=str, default="hbr")
    p_lyp.add_argument("--r", type=str, default="2,3,5")
    p_lyp.add_argument("--kappa", type=float, default=1e4)
    p_lyp.add_argument("--dim", type=int, default=50)
    p_lyp.add_argument("--iters", type=int, default=200)
    p_lyp.add_argument("--seed", type=int, default=42)
    p_lyp.add_argument("--plot", type=str, default=None)
    p_lyp.set_defaults(func=_cmd_lyapunov)

    p_prc = sub.add_parser("precision-test")
    p_prc.add_argument("--method", type=str, default="polyak_hb")
    p_prc.add_argument("--kappa", type=float, default=1e5)
    p_prc.add_argument("--dim", type=int, default=50)
    p_prc.add_argument("--dtypes", type=str, default="float32,float64")
    p_prc.add_argument("--fstar-noise", type=str, default="0,1e-6,1e-3")
    p_prc.add_argument("--iters", type=int, default=300)
    p_prc.add_argument("--seed", type=int, default=42)
    p_prc.add_argument("--out", type=str, default=None)
    p_prc.add_argument("--plot", type=str, default=None)
    p_prc.add_argument("--phase-diagram", action="store_true")
    p_prc.add_argument("--kappas", type=str, default="1e1,1e2,1e3,1e4,1e5,1e6,1e7")
    p_prc.set_defaults(func=_cmd_precision)

    p_swp = sub.add_parser("sweep")
    p_swp.add_argument("--method", type=str, default="hb")
    p_swp.add_argument("--kappa", type=str, default="10,100,1000")
    p_swp.add_argument("--grid", type=str, default="150x150")
    p_swp.add_argument("--out", type=str, default=None)
    p_swp.add_argument("--plot", type=str, default=None)
    p_swp.set_defaults(func=_cmd_sweep)

    p_ver = sub.add_parser("verify-polyak")
    p_ver.add_argument("--dim", type=int, default=1000)
    p_ver.add_argument("--kappa", type=float, default=1e5)
    p_ver.add_argument("--iters", type=int, default=2000)
    p_ver.add_argument("--seed", type=int, default=42)
    p_ver.add_argument("--plot", type=str, default="results/gate0_polyak_verify.png")
    p_ver.set_defaults(func=_cmd_verify_polyak)

    p_trn = sub.add_parser("transient")
    p_trn.add_argument("--kappa", type=str, default="10,100,1000,10000")
    p_trn.add_argument("--beta2-grid", type=str, default="0,0.05,0.1,0.25,0.5")
    p_trn.add_argument("--dim", type=int, default=50)
    p_trn.add_argument("--seed", type=int, default=42)
    p_trn.add_argument("--out", type=str, default=None)
    p_trn.add_argument("--plot", type=str, default=None)
    p_trn.set_defaults(func=_cmd_transient)

    p_ub2 = sub.add_parser("unrestricted-beta2")
    p_ub2.add_argument("--kappa", type=float, default=100.0)
    p_ub2.add_argument("--out", type=str, default="results/unrestricted_beta2.csv")
    p_ub2.set_defaults(func=_cmd_unrestricted_beta2)

    p_val = sub.add_parser("validate-real")
    p_val.add_argument("--reg", type=float, default=1e-4)
    p_val.add_argument("--iters", type=int, default=300)
    p_val.add_argument("--out", type=str, default="results/real_validation.csv")
    p_val.add_argument("--plot", type=str, default="results/real_validation.png")
    p_val.set_defaults(func=_cmd_validate_real)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
