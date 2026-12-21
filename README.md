# optiDymamics

CLI-driven Python framework for comparative stability analysis of momentum-based optimization methods on convex quadratics.

## Installation

```bash
pip install -e .[dev]
```

## Reproducibility Commands

```bash
optiDymamics compare --dim 50 --kappa 100 --spectrum geometric --iters 300 \
  --out results/compare_k100.csv --plot results/compare_k100.png

optiDymamics boundary --methods gd,hb,nesterov2,twomom \
  --kappa 10,100,1000 --spectrum geometric --out results/boundaries.csv --plot results/boundaries.png

optiDymamics lyapunov --method hbr --r 2,3,5 --kappa 1e4 --plot results/hbr_cross.png

optiDymamics precision-test --method polyak_hb --kappa 1e5 --dtypes float32,float64 \
  --fstar-noise 0,1e-6,1e-3 --out results/precision.csv --plot results/precision.png

optiDymamics sweep --method hb --kappa 10,100,1000 --grid 150x150 \
  --out results/hb_regimes.csv --plot results/hb_regimes.png
```
