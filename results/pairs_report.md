# Comparative Analysis Report: GD + HB vs GD + Nesterov

## Scenario Summary

| Scenario | Winner | GD Final Dist | HB Final Dist | Best Nesterov Dist |
|---|---|---:|---:|---:|
| Well-Conditioned (kappa=10, geometric) | Tie (HB & Nesterov) | 2.583e-15 | 2.477e-15 | 2.659e-15 |
| Moderate Conditioning (kappa=100, geometric) | Tie (HB & Nesterov) | 2.851e-03 | 1.991e-14 | 1.847e-14 |
| Ill-Conditioned (kappa=1000, geometric) | GD + HB | 9.788e-01 | 3.319e-06 | 1.628e-04 |
| Clustered Spectrum (kappa=100, clustered) | Tie (HB & Nesterov) | 3.236e-03 | 5.521e-14 | 6.061e-14 |
| Uniform Spectrum (kappa=100, uniform) | GD + Nesterov (nesterov2) | 2.715e-03 | 1.657e-14 | 1.097e-14 |
| Two-Point Spectrum (kappa=100, two_point) | GD + HB | 1.993e-02 | 7.929e-14 | 1.569e-13 |

## Detailed Scenario Breakdown

### Well-Conditioned (kappa=10, geometric)
- **Winner**: Tie (HB & Nesterov)
- **Analysis**: Both HB (2.48e-15) and nesterov2 (2.66e-15) converged to comparable precision within the iteration budget.

| Method | rho_theory | Final Dist | Final Loss | Final Grad |
|---|---:|---:|---:|---:|
| gd | 0.818182 | 2.5827e-15 | 6.0035e-31 | 5.0457e-16 |
| hb | 0.519494 | 2.4766e-15 | 6.4916e-31 | 5.9199e-16 |
| nesterov1 | 0.683772 | 3.0141e-15 | 8.0922e-31 | 4.0161e-16 |
| nesterov2 | 0.672653 | 2.6586e-15 | 7.6442e-31 | 7.1866e-16 |

### Moderate Conditioning (kappa=100, geometric)
- **Winner**: Tie (HB & Nesterov)
- **Analysis**: Both HB (1.99e-14) and nesterov2 (1.85e-14) converged to comparable precision within the iteration budget.

| Method | rho_theory | Final Dist | Final Loss | Final Grad |
|---|---:|---:|---:|---:|
| gd | 0.980198 | 2.8507e-03 | 2.8278e-06 | 2.3728e-03 |
| hb | 0.818182 | 1.9909e-14 | 4.0931e-30 | 6.6111e-16 |
| nesterov1 | 0.9 | 3.4415e-13 | 5.9623e-28 | 3.4944e-15 |
| nesterov2 | 0.898504 | 1.8474e-14 | 1.4416e-29 | 4.6496e-15 |

### Ill-Conditioned (kappa=1000, geometric)
- **Winner**: GD + HB
- **Analysis**: HB reached lower final distance (3.32e-06 vs 1.63e-04 for nesterov2) with better theoretical rate (rho=0.9387 vs 0.9682).

| Method | rho_theory | Final Dist | Final Loss | Final Grad |
|---|---:|---:|---:|---:|
| gd | 0.998002 | 9.7877e-01 | 1.3387e-01 | 5.1607e-01 |
| hb | 0.938693 | 3.3190e-06 | 5.5055e-12 | 3.3183e-06 |
| nesterov1 | 0.968377 | 4.1957e-04 | 1.3393e-10 | 8.4949e-07 |
| nesterov2 | 0.968216 | 1.6275e-04 | 4.7385e-10 | 2.9724e-05 |

### Clustered Spectrum (kappa=100, clustered)
- **Winner**: Tie (HB & Nesterov)
- **Analysis**: Both HB (5.52e-14) and nesterov2 (6.06e-14) converged to comparable precision within the iteration budget.

| Method | rho_theory | Final Dist | Final Loss | Final Grad |
|---|---:|---:|---:|---:|
| gd | 0.980198 | 3.2355e-03 | 4.2381e-06 | 2.9072e-03 |
| hb | 0.818182 | 5.5212e-14 | 6.8477e-29 | 1.0403e-14 |
| nesterov1 | 0.9 | 3.1075e-13 | 4.8931e-28 | 3.3633e-15 |
| nesterov2 | 0.898504 | 6.0614e-14 | 4.9586e-29 | 7.5262e-15 |

### Uniform Spectrum (kappa=100, uniform)
- **Winner**: GD + Nesterov (nesterov2)
- **Analysis**: nesterov2 reached lower final distance (1.10e-14 vs 1.66e-14 for HB) and outperformed HB on this spectrum.

| Method | rho_theory | Final Dist | Final Loss | Final Grad |
|---|---:|---:|---:|---:|
| gd | 0.980198 | 2.7152e-03 | 2.8236e-06 | 2.3728e-03 |
| hb | 0.818182 | 1.6572e-14 | 8.2894e-30 | 2.7621e-15 |
| nesterov1 | 0.9 | 3.4266e-13 | 5.8903e-28 | 3.5090e-15 |
| nesterov2 | 0.898504 | 1.0974e-14 | 1.9808e-29 | 5.9430e-15 |

### Two-Point Spectrum (kappa=100, two_point)
- **Winner**: GD + HB
- **Analysis**: HB reached lower final distance (7.93e-14 vs 1.57e-13 for nesterov2) with better theoretical rate (rho=0.8182 vs 0.8985).

| Method | rho_theory | Final Dist | Final Loss | Final Grad |
|---|---:|---:|---:|---:|
| gd | 0.980198 | 1.9927e-02 | 7.6965e-05 | 1.2309e-02 |
| hb | 0.818182 | 7.9291e-14 | 2.3532e-28 | 2.0505e-14 |
| nesterov1 | 0.9 | 4.0021e-12 | 8.0084e-26 | 4.0048e-14 |
| nesterov2 | 0.898504 | 1.5693e-13 | 4.5267e-28 | 2.5866e-14 |
