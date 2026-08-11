# 2D Burgers intrusive POD ROM: Fortran FOM + Python hyper-reduction

This project solves the coupled 2D viscous Burgers equations

u_t + u u_x + v u_y = (1/Re) (u_xx + u_yy)
v_t + u v_x + v v_y = (1/Re) (v_xx + v_yy)

on [0,1]^2 with the exact traveling-front solution used for initial and Dirichlet boundary data.
Only interior grid values are unknowns.

## Numerical methods

- FOM: second-order centered finite differences in space.
- Time: backward Euler.
- Nonlinear solve: Newton with analytic matrix-free Jacobian-vector products.
- Linear Newton step: BiCGSTAB with a local 2x2 block-Jacobi preconditioner.
- POD: joint basis for stacked [u;v].
- POD-Galerkin: full Fortran RHS evaluation (accuracy baseline).
- DEIM: classical DEIM applied to nonlinear convective snapshots; Fortran evaluates only selected equations/stencils online.
- ECSW/MSW-style hyper-reduction: one positive weight per physical cell, trained by sparse greedy NNLS; Fortran evaluates only selected cell equations online.
- GNAT: least-squares residual minimization with a gappy-POD residual basis; Fortran evaluates sampled residual rows and sampled J*Phi analytically.

## Build

```bash
make
```

## Run the validated demo

```bash
PYTHONPATH=. python run_demo.py
```

Results are written to `results/validation_results.json`, `results/pod_spectrum.png`, `results/error_vs_time.png`, and `results/benchmark_fields.npz`.

## Scaling to a stronger benchmark

The included demo uses a 33x33 grid so it runs quickly. For Re=1000, use at least 65x65 or 81x81 and dt around 5e-4 or smaller before drawing discretization-accuracy conclusions. Then sweep POD rank and hyper-reduction sample budgets rather than comparing a single point.

## Harder out-of-training challenge

The challenge keeps the POD/hyper-reduction training at delta=0, then tests an unseen front shift delta=0.03 at Re=900:

```bash
PYTHONPATH=. python run_challenge.py
```

This deliberately exposes the limitation of a fixed global POD trial space for transported/shifting fronts. Compare each integrated ROM error with the reported POD projection floor before blaming hyper-reduction.

## Automated checks

```bash
PYTHONPATH=. pytest -q
```

The checks verify sampled nonlinear/residual kernels against full Fortran evaluations, analytic sampled J*Phi against finite differences, the diffusion offline/online split, and the FOM against the analytical solution.

## Periodic low-viscosity stress study

A second benchmark is included to expose low-rank dynamical error that the analytical traveling-front case does not reveal. It uses periodic 2D Burgers with multi-scale initial conditions and phase extrapolation, and compares POD projection, Galerkin, full LSPG, DEIM, ECSW and GNAT over sampling-budget sweeps.

Run:

```bash
PYTHONPATH=. python run_periodic_study.py
```

See `PERIODIC_STUDY.md` and `results_periodic/` for the diagnosis and plots.
