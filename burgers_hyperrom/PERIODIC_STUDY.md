# Periodic 2D Burgers ROM stress study

## Purpose

This study was added because the analytical traveling-front benchmark was too easy for POD-Galerkin. The goal here is to separate:

1. POD representation error,
2. Galerkin/LSPG dynamical error,
3. hyper-reduction error from DEIM, ECSW and GNAT.

The study is executable with:

```bash
make
PYTHONPATH=. pytest -q
PYTHONPATH=. python run_periodic_study.py
```

All plots and numerical results are written to `results_periodic/`.

## Governing equations

On the periodic square `[0,2*pi]^2`,

\[
 u_t+u u_x+v u_y=\nu\Delta u,\qquad
 v_t+u v_x+v v_y=\nu\Delta v.
\]

The initial condition is deliberately multi-scale:

\[
 u_0=\sin(x+\phi)+0.5\sin(2y-\phi)+0.25\sin(x+y+0.5\phi),
\]

\[
 v_0=-\sin(y-\phi)+0.5\sin(2x+\phi)-0.25\sin(x-y-\phi).
\]

The parameter `phi` shifts the interacting structures. Training uses `phi = {-0.12,0,0.12}` and the stress test uses the unseen value `phi=0.18`.

## Discrete FOM

The Fortran model uses:

- 24 x 24 periodic cells for the ROM sweep,
- two state variables per cell (1152 FOM unknowns),
- second-order centered first derivatives,
- centered Laplacian,
- backward Euler,
- Newton iteration,
- analytic matrix-free Jacobian-vector products,
- BiCGSTAB with a local 2x2 block preconditioner.

The stress configuration is

- `nu = 1e-2`,
- `dt = 5e-3`,
- `T = 0.6`.

## FOM validation and limitations

The maximum RMS backward-Euler residual over the computed test trajectory is

`1.60e-11`.

Thus the nonlinear algebraic systems are being solved accurately.

At `T=0.5`, reducing the timestep from `0.005` to `0.0025` gives

- full-trajectory relative difference: `1.15e-3`,
- final-state relative difference: `2.65e-3`.

At `T=0.5`, comparing 24x24 against a 48x48 solution sampled on common nodes gives

- trajectory difference: `1.31e-2`,
- final-state difference: `4.95e-2`.

Therefore this is a useful **discrete ROM stress benchmark**, but the centered finite-difference FOM should not be advertised as a shock-resolved DNS when the gradients become very steep near the end of the interval. A WENO/upwind FOM is the logical next refinement if the goal is a physically converged high-Re reference solution.

## Rank study: where Galerkin actually becomes problematic

The important result is that the stress case creates a genuine gap between best projection and integrated ROM dynamics at low rank.

| r | POD energy | Projection error | Galerkin error | LSPG error |
|---:|---:|---:|---:|---:|
| 3 | 95.512% | 6.392% | 11.303% | 11.142% |
| 4 | 98.475% | 5.679% | 10.372% | 10.325% |
| 5 | 99.335% | 4.255% | 9.819% | 9.690% |
| **6** | **99.702%** | **2.738%** | **5.690%** | **5.667%** |
| 8 | 99.902% | 1.893% | 2.185% | 2.164% |
| 10 | 99.985% | 1.155% | 1.268% | 1.267% |
| 12 | 99.997% | 0.955% | 0.994% | 0.997% |
| 16 | 99.9998% | 0.829% | 0.865% | 0.868% |

For the selected `r=6` case,

\[
E_{proj}=2.738\%,\quad E_{Gal}=5.690\%,\quad E_{LSPG}=5.667\%.
\]

So Galerkin amplifies the projection error by about `2.08x`. Full LSPG only marginally improves this (`2.07x` amplification), which shows that changing the projection formulation alone does not remove the low-rank deficiency in this case.

## Hyper-reduction sweep

DEIM and ECSW are applied to the Galerkin nonlinear term. GNAT is the hyper-reduced residual-minimizing (LSPG-type) method.

| Method | Nominal budget | Actual samples | Sample-mesh cells | Trajectory error |
|---|---:|---:|---:|---:|
| DEIM | 8 | 8 | 22 | 6.844% |
| DEIM | **12** | **12** | **29** | **4.993%** |
| DEIM | 16 | 16 | 42 | 5.210% |
| DEIM | 24 | 24 | 59 | 5.814% |
| DEIM | 32 | 32 | 73 | 5.773% |
| DEIM | 48 | 48 | 95 | 5.527% |
| ECSW | 8 | 8 | 21 | 22.646% |
| ECSW | 12 | 12 | 32 | 13.700% |
| ECSW | 16 | 16 | 44 | 9.046% |
| ECSW | 24 | 22 positive cells | 53 | 9.109% |
| ECSW | **32** | **28 positive cells** | **82** | **5.605%** |
| ECSW | 48 | 44 positive cells | 130 | 5.604% |
| GNAT | **12** | **12** | **31** | **5.185%** |
| GNAT | 16 | 16 | 32 | 5.174% |
| GNAT | 24 | 24 | 36 | 5.432% |
| GNAT | 32 | 32 | 38 | 6.202% |
| GNAT | 48 | 48 | 47 | 6.710% |

Two points matter:

1. More hyper-reduction samples do **not** monotonically improve the trajectory error. The hyper-reduced model changes the dynamics, and at low rank some approximation error can act as accidental regularization/dissipation.
2. ECSW behaves as expected as its quadrature training error is reduced: with enough cells it approaches the non-hyper-reduced Galerkin result rather than beating it by a large amount.

The DEIM-12 result (`4.99%`) is lower than full Galerkin (`5.69%`). The energy plot explains why this should be interpreted cautiously: DEIM adds an effective dissipative/regularizing perturbation that partially compensates the low-rank Galerkin energy error. It is not evidence that DEIM is intrinsically more accurate than exact Galerkin projection.

## Energy and residual diagnosis

All low-rank ROMs over-predict the FOM kinetic energy late in time. Galerkin and LSPG are almost indistinguishable, which is consistent with their nearly identical state errors. DEIM-12 remains more dissipative near the final steepening interval and this correlates with its lower aggregate trajectory error.

The reconstructed full backward-Euler residual grows sharply for all ROMs near the end of the interval. LSPG gives only a very small reduction over Galerkin, while GNAT minimizes its gappy residual objective rather than the exact full residual, so its full reconstructed residual need not be the smallest.

## Interpretation

The study now contains both regimes we wanted:

- At sufficiently high rank (`r >= 8-10`), Galerkin and LSPG are close to the POD projection floor.
- At low rank (`r=3...6`), the trial space still captures a large percentage of snapshot energy, but the integrated dynamics show a clear additional error. `r=6` is a useful compromise because the training energy is already 99.70% while the Galerkin trajectory error is about twice the best projection error.

This demonstrates why POD energy alone is not a safe ROM-quality criterion.

## Files

The numerical arrays are in `results_periodic/periodic_diagnostics.npz`, and all scalar results are in `results_periodic/study_results.json`.

Important plots:

- `01_pod_spectrum.png`: POD spectrum,
- `02_rank_error.png`: projection vs Galerkin vs LSPG,
- `03_error_time.png`: time-resolved error,
- `04_energy.png`: kinetic energy,
- `05_gradient_rms.png`: steepening indicator,
- `06_residual_rms.png`: reconstructed discrete residual,
- `07_error_vs_samples.png`: hyper-reduction budget,
- `08_error_vs_samplemesh.png`: fairer sample-mesh comparison,
- `09_error_vs_time.png`: online timing/error tradeoff,
- `10_samples_*.png`: spatial sample locations,
- `11_fom_final_u.png`, `12_*_final_u.png`, `13_*_error_u.png`: final fields and errors.
