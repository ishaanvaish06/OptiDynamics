# `optiDymamics` — CLI Implementation Roadmap

A modular, 100% CLI-driven Python framework for comparative stability analysis of momentum-based optimization methods on convex quadratic objectives.

Grounded directly in:
- **Orvieto (2025)** — *An accelerated Lyapunov function for Polyak's Heavy-ball on convex quadratics* (*Optimization Letters*, 19:307–328)
- **Krivovichev & Sergeeva (2024)** — *Analysis of a Two-Step Gradient Method with Two Momentum Parameters for Strongly Convex Unconstrained Optimization* (*Algorithms*, 17(3), 126)
- **Goujaud, Taylor & Dieuleveut (2024)** — *Quadratic minimization: from conjugate gradient to an adaptive Polyak's momentum method with Polyak step-sizes* (*OJMO*, Vol. 5, Art. 9)
- **Upadhyaya, Banert, Taylor & Giselsson (2025)** — *Automated tight Lyapunov analysis for first-order methods* (*Mathematical Programming*, 209:133–170)

---

## Phase 0 — Clean Packaging & Reproducibility

**Goal:** Turn the standalone `spectra.py`, `methods.py`, and `cli.py` scripts into an installable CLI tool so commands run directly as `optiDymamics ...` instead of `PYTHONPATH=src python -m ...`.

**Deliverables:**
- `pyproject.toml` defining the console entry point:
  `optiDymamics = "optiDymamics.cli:main"`
- Editable install: `pip install -e .`
- Smoke-test commands run and verified: `compare` at $\kappa = 10^2$ and $\kappa = 10^4$, saving both CSV and PNG artifacts in `results/`.
- Clean up the duplicate `run_hb` function in `methods.py` (keep `run_hb_fixed` and alias it as `"hb"`).

---

## Phase 1 — Objective 1: Unified Comparative Framework

**Paper basis:** Orvieto (2025), Krivovichev & Sergeeva (2024), Goujaud et al. (2024)

**Goal:** Side-by-side comparison of **GD**, **Heavy-Ball (HB)**, **Nesterov1**, **Nesterov2**, **Orvieto `HBr`**, and **Adaptive Polyak-HB** on identical quadratic instances.

**Modules:** `spectra.py`, `methods.py`, `cli.py`

**CLI command:**
```bash
optiDymamics compare --dim 50 --kappa 100 --spectrum geometric --iters 300 \
  --out results/compare_k100.csv --plot results/compare_k100.png
```

**Outputs:**
- Terminal summary table (`method`, `rho_theory`, `final_dist`, `final_loss`, `final_grad`).
- Dual-panel semi-log PNG ($\|x_k - x^*\|_2$ and $f(x_k) - f^*$ vs. iteration $k$).
- Full iteration-level CSV for report plots.

**Exit check:** All 6 methods run cleanly on `two_point`, `uniform`, `geometric`, and `clustered` spectra with zero NaNs or crashes.

---

## Phase 2 — Objective 2: Stability Boundaries vs. Hessian Conditioning

**Paper basis:** Krivovichev & Sergeeva (2024) Theorems 1 & 2, Goujaud et al. (2024) Remark 4

**Goal:** Compute exact companion matrices $T_i$, spectral radius $\rho(T)$, and analytical stability boundaries across $\kappa \in \{10^1, 10^2, 10^3, 10^4, 10^5\}$ and multiple spectral shapes.

**New module:** `stability.py`
- Build the $2 \times 2$ companion matrix $T_i(\alpha, \beta_1, \beta_2, \lambda_i)$ per eigenvalue.
- Compute $\rho(T) = \max_i \rho(T_i)$ and Routh-Hurwitz stability inequality:
  $$h < \frac{2(1 + \beta_1)}{(1 + 2\beta_2)L}$$
- Test Goujaud et al.'s natural step-size boundary $h_t = \frac{\gamma_t}{1 + m_t} \le \frac{2}{L}$ across GD, HB, Nesterov2, and two-momentum ($\beta_2 > 0$).
- Sweep unrestricted $\beta_2 > \frac{\beta_1}{1 - \beta_1}$ to check whether interior eigenvalues $\lambda \in (l, L)$ ever exceed $\{l, L\}$.

**CLI command:**
```bash
optiDymamics boundary --methods gd,hb,nesterov2,twomom \
  --kappa 10,100,1000 --spectrum geometric --out results/boundaries.csv --plot results/boundaries.png
```

**Outputs:** Stability contour overlays showing feasible $(\alpha, \beta)$ region shrinkage as $\kappa$ grows.

---

## Phase 3 — Objective 3: Theory vs. Numerical Behavior & Breakdown Analysis

**Paper basis:** Orvieto (2025) cross-term $V_k^{12}$, Goujaud et al. (2024) Section 3 (finite precision), Upadhyaya et al. (2025) SDP rate tightness

**Goal:** Quantify every place where exact real-arithmetic theory diverges from finite-iteration numerical simulations.

**New modules:** `lyapunov.py` and `simulate.py`
- **Transient overshoot:** Compare $\rho(T)$ against peak amplification $\max_k \frac{\|x^k - x^*\|_2}{\|x^0 - x^*\|_2}$.
- **Orvieto cross-term test:** Compare full Lyapunov function $V_k = V_k^{11} + V_k^{12} + V_k^2$ vs. cross-term-free $\tilde{V}_k = V_k^{11} + V_k^2$ across $r \in \{2, 3, 5\}$ and step ratios $h^2 L \in \{2.0, 3.8, 3.9\}$.
- **Precision & inexact-$f_*$ stress test:** Run Adaptive Polyak-HB and classical CG in `float32` vs. `float64` with perturbed $\hat{f}_* = f_* + \delta$ ($\delta \in \{0, 10^{-8}, 10^{-6}, 10^{-3}\}$).
- **Optional SDP tightness check (`cvxpy`):** Compare Upadhyaya et al.'s $\rho_{\text{SDP}}$ over $\mathcal{F}_{\sigma,\beta}$ against exact quadratic $\rho_{\text{quad}}$ on the same $(\gamma, \delta)$ grid.

**CLI commands:**
```bash
optiDymamics lyapunov --method hbr --r 2,3,5 --kappa 1e4 --plot results/hbr_cross.png
optiDymamics precision-test --method polyak_hb --kappa 1e5 --dtypes float32,float64 \
  --fstar-noise 0,1e-6,1e-3 --out results/precision.csv --plot results/precision.png
```

---

## Phase 4 — Objective 4: 5-Regime Dynamical Classifier & Sweep Maps

**Goal:** Move beyond binary converge/diverge plots by classifying every $(\alpha, \beta)$ grid point into 5 concrete dynamical regimes:
1. **Overdamped monotone** (no loss/distance overshoot, $\rho(T) < 1$)
2. **Underdamped oscillatory** (converges, but loss/gradient oscillates)
3. **Transiently amplifying** (theoretically stable $\rho(T) < 1$, spikes $> 1\times$ initial error before decaying)
4. **Precision-stagnated** (plateaus early due to floating-point/condition-number floor)
5. **Divergent** ($\rho(T) \ge 1$ or numerical blow-up)

**CLI command:**
```bash
optiDymamics sweep --method hb --kappa 10,100,1000 --grid 150x150 \
  --out results/hb_regimes.csv --plot results/hb_regimes.png
```

**Outputs:** High-resolution 2D regime heatmaps + summary percentages of each regime per $\kappa$.

---

## Phase 5 — Verification, Tests & Final Report Artifacts

**Automated checks (`pytest`):**
- Verify `compare` runs deterministically with fixed `--seed`.
- Verify analytical $\rho(T)$ for GD and HB matches exact textbook formulas within $10^{-10}$.
- Verify Routh-Hurwitz boundary matches companion-matrix spectral-radius crossing $\rho(T) = 1$.
- Verify Orvieto's $V_{k+1} - V_k = 0$ at $r = 2$ on exact quadratics.

**Final folder layout:**
```text
optiDymamics/
├── pyproject.toml
├── src/optiDymamics/
│   ├── spectra.py
│   ├── methods.py
│   ├── stability.py
│   ├── lyapunov.py
│   ├── simulate.py
│   ├── plots.py
│   └── cli.py
├── tests/
│   └── test_core.py
└── results/
```

**Submission-ready outputs:** All CSVs, PNG/PDF figures, and a concise `README.md` listing the exact CLI commands to reproduce every figure in your report.