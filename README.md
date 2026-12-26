# OptiDynamics

A Python framework for comparative stability, Lyapunov energy, and precision analysis of momentum-based optimization methods on convex quadratics.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Features

- **Optimization Methods (`src/optiDymamics/methods.py`)**: Gradient Descent (`gd`), Heavy-Ball (`hb`), Nesterov Accelerated Gradient (`nesterov1`, `nesterov2`), Orvieto HBr (`hbr`), and Adaptive Polyak-HB (`polyak_hb`), plus Classical Conjugate Gradient (`cg` in `simulate.py`).
- **Stability Analysis (`src/optiDymamics/stability.py`)**: 2×2 companion matrix spectral radius $\rho(T)$, Routh-Hurwitz stability bounds, Goujaud et al.'s natural step-size boundary, non-normal peak transient norm $M$ and Kreiss constant $K(T)$, and unrestricted $\beta_2$ interior-eigenvalue sweeps.
- **Lyapunov & SDP Checks (`src/optiDymamics/lyapunov.py`)**: Orvieto's HBr Lyapunov energy $V_k$ and cross-term-free $\tilde{V}_k$, plus optional `cvxpy` SDP tightness checks.
- **Precision & Regime Sweeps (`src/optiDymamics/simulate.py`)**: `float16`/`float32`/`float64` trajectory rollouts with $f^*$ noise, transient overshoot ratios, precision phase diagrams, and 5-regime $(\alpha, \beta)$ phase-diagram classification.
- **Real Benchmarks (`src/optiDymamics/real_benchmarks.py`)**: L2-regularized Ridge and Logistic regression validation on standardized tabular data.
- **Reporting & Visualization (`src/optiDymamics/plots.py`, `src/optiDymamics/report.py`)**: Headless Matplotlib plots, CSV exports, and comparative Markdown/HTML reports.

## Reproducibility Commands

Run the CLI commands below to reproduce the CSV and PNG artifacts in `results/`:

```bash
optiDymamics verify-polyak --dim 1000 --kappa 1e5 --iters 2000 \
  --plot results/gate0_polyak_verify.png

optiDymamics transient --kappa 10,100,1000,10000 --beta2-grid 0,0.05,0.1,0.25,0.5 \
  --out results/transient_kreiss.csv --plot results/transient_kreiss.png

optiDymamics unrestricted-beta2 --out results/unrestricted_beta2.csv

optiDymamics precision-test --phase-diagram --dtypes float16,float32,float64 \
  --kappas 1e1,1e2,1e3,1e4,1e5,1e6,1e7 --fstar-noise 0,1e-12,1e-8,1e-6,1e-3 \
  --out results/phase_diagram.csv --plot results/phase_diagram.png

optiDymamics validate-real --out results/real_validation.csv --plot results/real_validation.png

optiDymamics lyapunov --method hbr --r 2,3,5 --kappa 1e4 \
  --plot results/hbr_cross.png

optiDymamics precision-test --method polyak_hb --kappa 1e5 \
  --dtypes float32,float64 --fstar-noise 0,1e-6,1e-3 \
  --out results/precision.csv --plot results/precision.png

optiDymamics sweep --method hb --kappa 10,100,1000 --grid 150x150 \
  --out results/hb_regimes.csv --plot results/hb_regimes.png
```

### Appendix Artifacts (`compare_k100.png`, `boundaries.csv`)

```bash
optiDymamics compare --dim 50 --kappa 100 --spectrum geometric --iters 300 \
  --out results/compare_k100.csv --plot results/compare_k100.png

optiDymamics boundary --methods gd,hb,nesterov2,twomom \
  --kappa 10,100,1000 --spectrum geometric --out results/boundaries.csv --plot results/boundaries.png
```

## Testing

```bash
pytest -q
```
