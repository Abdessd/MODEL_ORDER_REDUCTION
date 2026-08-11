"""
Validation and consistency-checking routines.

Two diagnostic functions:
  1. operator_consistency_checks  — verify that the Fortran sampling
     wrappers match the full-order evaluations, and that the precomputed
     reduced-diffusion operators are correct.
  2. fom_convergence               — spatial grid-convergence study of
     the full-order model against the analytical exact solution.
"""

from __future__ import annotations
import numpy as np
from .bindings import BurgersFortran


def operator_consistency_checks(bf: BurgersFortran, nx=17, ny=17, re=300.0, dt=1e-3, delta=0.0, r=6):
    """Validate Python-Fortran interface and reduced-operator correctness.

    Performs four checks on random ROM data:

    1. **Nonlinear sampling accuracy**:
       Compare `sample_nonlinear_reduced` at selected indices against the
       full nonlinear vector.  Expected: machine-precision agreement.

    2. **Residual sampling accuracy**:
       Same for the backward-Euler residual.

    3. **Reduced Jacobian accuracy** (finite-difference check):
       The `sample_jacobian_basis` subroutine returns the sensitivity of
       the sampled residual w.r.t. ROM coordinates a.  This is compared
       against a central finite-difference approximation:
         (R(a + ε e_j) − R(a)) / ε.

    4. **Diffusion splitting correctness**:
       The full RHS is f = f_diff + N.  We verify that:
         Φ^T f_diff ≈ cref + Lr·a + br(t).

    Returns:
        dict with keys:
          'sample_nonlinear_max_abs' — max absolute error in sampled N.
          'sample_residual_max_abs'  — max absolute error in sampled R.
          'sample_jacobian_rel'      — relative Frobenius error in J.
          'diffusion_split_rel'      — relative error in diffusion projection.
    """
    rng=np.random.default_rng(42); n=bf.nstate(nx,ny)
    # Generate a small FOM trajectory for a reference state.
    Q,_=bf.solve(nx,ny,10,dt,re,delta,stride=10)
    qref=Q.mean(axis=1)
    # Random orthonormal basis.
    Phi=np.linalg.qr(rng.normal(size=(n,r)))[0]
    # Random reduced coordinates.
    a=1e-2*rng.normal(size=r); aold=1e-2*rng.normal(size=r)
    q=qref+Phi@a; qold=qref+Phi@aold; t=0.01
    # Random subset of equations for sampling.
    ids=np.unique(rng.integers(0,n,size=20)).astype(np.int32)

    # --- Check 1: nonlinear sampling ---
    nl_full=bf.nonlinear(nx,ny,t,re,delta,q)
    nl_s=bf.sample_nonlinear_reduced(nx,ny,t,re,delta,qref,Phi,a,ids)
    err_nl=np.max(np.abs(nl_s-nl_full[ids]))

    # --- Check 2: residual sampling ---
    Rfull=bf.residual(nx,ny,dt,t,re,delta,q,qold)
    Rs=bf.sample_residual_reduced(nx,ny,dt,t,re,delta,qref,Phi,a,aold,ids)
    err_R=np.max(np.abs(Rs-Rfull[ids]))

    # --- Check 3: Jacobian via finite differences ---
    Js=bf.sample_jacobian_basis(nx,ny,dt,t,re,delta,qref,Phi,a,ids)
    eps=1e-7; Jfd=np.empty_like(Js)
    R0=bf.sample_residual_reduced(nx,ny,dt,t,re,delta,qref,Phi,a,aold,ids)
    for j in range(r):
        ap=a.copy(); ap[j]+=eps
        Rp=bf.sample_residual_reduced(nx,ny,dt,t,re,delta,qref,Phi,ap,aold,ids)
        Jfd[:,j]=(Rp-R0)/eps
    err_J=np.linalg.norm(Js-Jfd)/np.linalg.norm(Jfd)

    # --- Check 4: diffusion splitting ---
    rhs=bf.rhs(nx,ny,t,re,delta,q); nl=bf.nonlinear(nx,ny,t,re,delta,q)
    Lr,cref=bf.reduced_diffusion_setup(nx,ny,re,qref,Phi)
    br=bf.reduced_diffusion_boundary(nx,ny,t,re,delta,Phi)
    # Projected diffusion part of RHS: Φ^T (f - N).
    diff_proj=Phi.T@(rhs-nl)
    # Reconstructed diffusion: cref + Lr*a + br.
    diff_rom=cref+Lr@a+br
    err_diff=np.linalg.norm(diff_proj-diff_rom)/np.linalg.norm(diff_proj)
    return {'sample_nonlinear_max_abs':err_nl,'sample_residual_max_abs':err_R,
            'sample_jacobian_rel':err_J,'diffusion_split_rel':err_diff}


def fom_convergence(bf: BurgersFortran, grids=(17,25,33,49), re=100.0, tfinal=0.05):
    """Spatial convergence study of the FOM against the exact solution.

    Runs the FOM at increasing grid resolutions, compares the final
    state against the analytical traveling-front solution provided by
    `burgers_exact_state`.  The time step is scaled with h² to keep
    the temporal discretisation error sub-dominant relative to spatial
    error (see backward-Euler truncation error: O(Δt + Δx²)).

    Args:
        bf:      BurgersFortran bindings.
        grids:   Tuple of nx values (square grids, ny=nx).
        re:      Reynolds number.
        tfinal:  Final simulation time.

    Returns:
        List of (nx, dt, nsteps, rel_error) tuples.
    """
    rows=[]
    for nx in grids:
        # dt scales with h^2 enough to make spatial convergence visible for backward Euler.
        dt=0.2/(nx-1)**2
        nsteps=int(np.ceil(tfinal/dt)); dt=tfinal/nsteps
        # Run FOM; save only the final snapshot (stride=nsteps).
        Q,t=bf.solve(nx,nx,nsteps,dt,re,0.0,stride=nsteps)
        qe=bf.exact_state(nx,nx,t[-1],re,0.0)
        rel=np.linalg.norm(Q[:,-1]-qe)/np.linalg.norm(qe)
        rows.append((nx,dt,nsteps,rel))
    return rows
