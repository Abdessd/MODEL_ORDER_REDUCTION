# Validation report

## PDE and exact solution

The code solves

u_t + u u_x + v u_y = (1/Re) (u_xx + u_yy)

v_t + u v_x + v v_y = (1/Re) (v_xx + v_yy)

on [0,1]^2. Initial and Dirichlet boundary values come from

u = 3/4 - 1/[4(1 + exp(Re(-4x+4y-t-delta)/32))]

v = 3/4 + 1/[4(1 + exp(Re(-4x+4y-t-delta)/32))].

Only interior unknowns are stored. The state is stacked as q=[u_interior; v_interior].

## FOM discretization

- centered second-order differences for first and second derivatives;
- backward Euler in time;
- Newton nonlinear solve;
- analytic matrix-free Jacobian-vector product;
- BiCGSTAB Newton linear solve;
- local 2x2 block-Jacobi preconditioner;
- damped Newton line search.

## Intrusive ROM organization

The POD approximation is q = q_ref + Phi a.

POD-Galerkin evaluates the full Fortran RHS and projects it.

DEIM uses a nonlinear POD basis of the convective term and classical DEIM interpolation indices. Online, Fortran reconstructs only the reduced-state stencil needed by the selected equations.

ECSW is implemented here as the mesh-sampling/weighting finite-difference analogue: one non-negative weight is attached to a physical grid cell and multiplies the combined u/v reduced nonlinear contribution from that cell. A greedy active-set procedure repeatedly solves NNLS on the active cells.

GNAT minimizes the gappy-POD approximation of the backward-Euler residual. Its residual POD basis is trained from residuals actually encountered along Fortran FOM Newton iterations. Online, Fortran returns only sampled residual rows and sampled J*Phi rows; Python solves the small Gauss-Newton least-squares problem.

## Operator-level verification

Executed checks from `python.validation.operator_consistency_checks`:

- sampled nonlinear vs full nonlinear selected entries: max absolute error = 2.668e-15;
- sampled backward-Euler residual vs full residual selected entries: max absolute error = 3.322e-16;
- analytic sampled J*Phi vs finite differences: relative error = 1.009e-08;
- reduced diffusion offline/online decomposition vs full projected diffusion: relative error = 2.347e-14.

These checks establish that the sampled/hyper-reduced Fortran kernels are consistent with the full-order operator.

## FOM verification against the exact traveling front

For Re=100 and final time 0.05, dt is reduced with grid spacing so temporal error does not mask spatial convergence:

| Grid | dt | Steps | Final relative state error |
|---|---:|---:|---:|
| 17 x 17 | 7.8125e-4 | 64 | 2.292e-4 |
| 25 x 25 | 3.4722e-4 | 144 | 1.019e-4 |
| 33 x 33 | 1.9531e-4 | 256 | 5.718e-5 |
| 49 x 49 | 8.6806e-5 | 576 | 2.527e-5 |

The observed decrease is consistent with the intended second-order spatial discretization, with backward-Euler time error controlled by the chosen dt sequence.

## Base ROM validation: unseen Reynolds number

Training:

- grid 33 x 33 (1922 state unknowns);
- Re = {100, 300, 600, 1000};
- dt = 1e-3, 120 timesteps;
- joint POD rank r=12;
- captured snapshot energy = 0.9999999597;
- DEIM: 20 nonlinear modes/equation samples;
- ECSW: 45 sampled physical cells;
- GNAT: 16 residual modes and 28 sampled residual equations.

Test: Re=500, not used for training.

POD projection floor on the test FOM trajectory: 3.733e-5.

Latest executed values are stored in `results/validation_results.json`. A representative run produced approximately:

- POD-G: 4.09e-5 trajectory error;
- DEIM: 5.34e-5;
- ECSW: 4.73e-5;
- GNAT: 9.84e-5.

Wall-clock timing on this very small grid is dominated by Python/Fortran call overhead, so it is useful for code-path validation, not for asymptotic performance claims. The sampled methods become more meaningful on larger FOM grids.

## Hard moving-front challenge

Training remains at delta=0. Test uses Re=900 and delta=0.03, so the front is shifted outside the training manifold.

POD projection floor = 9.789e-4.

Executed trajectory errors:

- POD-G = 1.061e-3;
- DEIM = 1.757e-3;
- ECSW = 1.070e-3;
- GNAT = 2.922e-3.

This is a useful diagnostic case. ECSW remains close to the non-hyper-reduced POD-G result, while DEIM and especially the aggressive GNAT sampling introduce more error. More importantly, the POD projection floor itself has risen by more than an order of magnitude: transport of a sharp front is becoming a trial-space problem, not only a hyper-reduction problem.

On the same small run, GNAT takes roughly three Gauss-Newton iterations per timestep after using the correct least-squares stationarity/step-size termination criterion.

## Important interpretation limits

1. Central differences need adequate resolution at Re=1000. A 33 x 33 grid is intentionally a fast ROM-development grid, not a high-fidelity reference for the sharpest front. For a stronger study use at least 65 x 65 or 81 x 81 and decrease dt.
2. Compare methods at several POD ranks and several sample budgets. A single sample count cannot establish a universal winner.
3. Compare actual sample-mesh/stencil size, not only the number of interpolation equations, because one selected equation requires neighboring state values.
4. ECSW here is the structure-preserving mesh-sampling/weighting finite-difference analogue, not a finite-element assembly implementation.
5. For translated sharp fronts, consider shifted POD, transport reversal, local ROMs, nonlinear manifolds, or adaptive bases once the fixed POD projection floor dominates.
