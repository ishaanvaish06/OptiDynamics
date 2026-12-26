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
- **Stability Analysis (`src/optiDymamics/stability.py`)**: 2×2 companion matrix spectral radius $\rho(T)$, Routh-Hurwitz stability bounds, Goujaud et al.'s natural step-size boundary, and unrestricted $\beta_2$ interior-eigenvalue sweeps.
- **Lyapunov & SDP Checks (`src/optiDymamics/lyapunov.py`)**: Orvieto's HBr Lyapunov energy $V_k$ and cross-term-free $\tilde{V}_k$, plus optional `cvxpy` SDP tightness checks.
- **Precision & Regime Sweeps (`src/optiDymamics/simulate.py`)**: `float32`/`float64` trajectory rollouts with $f^*$ noise, transient overshoot ratios, and 5-regime $(\alpha, \beta)$ phase-diagram classification.
- **Reporting & Visualization (`src/optiDymamics/plots.py`, `src/optiDymamics/report.py`)**: Headless Matplotlib plots, CSV exports, and comparative Markdown/HTML reports.

## Reproducibility Commands

Run the CLI commands below to reproduce the CSV and PNG artifacts in `results/`:

```bash
optiDymamics compare --dim 50 --kappa 100 --spectrum geometric --iters 300 \
  --out results/compare_k100.csv --plot results/compare_k100.png

optiDymamics boundary --methods gd,hb,nesterov2,twomom --kappa 10,100,1000 \
  --spectrum geometric --out results/boundaries.csv --plot results/boundaries.png

optiDymamics lyapunov --method hbr --r 2,3,5 --kappa 1e4 \
  --plot results/hbr_cross.png

optiDymamics precision-test --method polyak_hb --kappa 1e5 \
  --dtypes float32,float64 --fstar-noise 0,1e-6,1e-3 \
  --out results/precision.csv --plot results/precision.png

optiDymamics sweep --method hb --kappa 10,100,1000 --grid 150x150 \
  --out results/hb_regimes.csv --plot results/hb_regimes.png
```

## Testing

```bash
pytest -q
```
