"""
Offline training routines for the periodic Burgers ROM.

Equivalent to ``training.py`` but adapted for the periodic domain:
  - The parameter space is (ν, phase) instead of (Re, δ).
  - State snapshots are collected by the periodic FOM solver in Fortran.
  - The ncell = nx·ny cells span the full grid (no boundary ghosts).

Training pipeline:
  1. collect_training  — run FOM at multiple (ν, phase) pairs, gather snapshots.
  2. train_pod         — SVD-based POD basis + energy spectrum.
  3. nonlinear_snapshots — evaluate the nonlinear term N(q) on subsampled snapshots.
  4. train_deim        — POD on N(q) + greedy DEIM index selection.
  5. train_ecsw        — build the ECSW training matrix + greedy quadrature selection.
  6. residual_snapshots — capture Newton residuals from the FOM solver.
  7. train_gnat        — POD on residuals + gappy-POD sampling mask.
"""

from __future__ import annotations
import numpy as np
from .rom import pod_basis,deim_indices,ecsw_greedy,gnat_sample_indices

def collect_training(bf,nx,ny,dt,nsteps,nus,phases,stride=1):
    """Run the periodic FOM for all (ν, phase) pairs and collect snapshots.

    Args:
        bf:      PeriodicBurgersFortran bindings.
        nx, ny:  Grid dimensions.
        dt:      Time step.
        nsteps:  Number of time steps per run.
        nus:     List of viscosity values.
        phases:  List of initial-condition phase shifts.
        stride:  Snapshot subsampling factor.

    Returns:
        (traj, params, times, S):
          traj   — list of (nstate, n_snaps) arrays.
          params — list of (ν, phase) tuples.
          times  — 1-D array of snapshot times.
          S      — concatenated snapshot matrix.
    """
    traj=[]; params=[]; times=None
    for nu in nus:
        for ph in phases:
            Q,t=bf.solve(nx,ny,nsteps,dt,float(nu),float(ph),stride=stride)
            traj.append(Q); params.append((float(nu),float(ph))); times=t if times is None else times
    return traj,params,times,np.concatenate(traj,axis=1)

def train_pod(S,rmax):
    """POD of state snapshots: qref, basis Φ, singular values, cumulative energy.

    Args:
        S:    (nstate, n_snapshots) snapshot matrix.
        rmax: Number of modes to keep.

    Returns:
        (qref, Phi, s, en).
    """
    qref=np.mean(S,axis=1); Phi,s=pod_basis(S-qref[:,None],rmax); en=np.cumsum(s*s)/np.sum(s*s); return qref,Phi,s,en

def nonlinear_snapshots(bf,nx,ny,traj,stride=2):
    """Evaluate the nonlinear function N(q) on subsampled trajectory snapshots.

    The periodic nonlinear operator has no explicit time/Reynolds dependence,
    so the Fortran call needs only (nx, ny, q).

    Args:
        bf:     PeriodicBurgersFortran bindings.
        nx, ny: Grid dimensions.
        traj:   List of FOM state trajectories.
        stride: Evaluate every stride-th snapshot.

    Returns:
        (nstate, N_snap) matrix of nonlinear snapshots.
    """
    cols=[]
    for Q in traj:
        for k in range(0,Q.shape[1],stride): cols.append(bf.nonlinear(nx,ny,Q[:,k]))
    return np.column_stack(cols)

def train_deim(Nsnap,m):
    """DEIM training: SVD the nonlinear snapshots, keep m modes, select indices.

    Args:
        Nsnap: (nstate, *) nonlinear snapshot matrix.
        m:     Number of DEIM modes / interpolation points.

    Returns:
        (U, s, p): full nonlinear POD basis, singular values, DEIM indices.
    """
    U,s,_=np.linalg.svd(Nsnap,full_matrices=False); return U,s,deim_indices(U[:,:m])

def train_ecsw(Phi,Nsnap,ncell,max_cells,tol=1e-7):
    """ECSW training for the periodic domain.

    Builds the per-snapshot cell-contribution matrix and runs the greedy
    selection.  The state layout is [u_1…u_{ncell}, v_1…v_{ncell}].

    Args:
        Phi:       (nstate, r) POD basis.
        Nsnap:     (nstate, N_snap) nonlinear snapshots.
        ncell:     Number of grid cells = nx·ny.
        max_cells: Cell budget.
        tol:       Greedy convergence tolerance.

    Returns:
        (cells, weights, rel_residual).
    """
    blocks=[]
    for k in range(Nsnap.shape[1]):
        nl=Nsnap[:,k]
        # Cell e contributes Φ_u[e]*N_u[e] + Φ_v[e]*N_v[e] (sample weight for u and v).
        G=Phi[:ncell,:]*nl[:ncell,None]+Phi[ncell:,:]*nl[ncell:,None]; blocks.append(G.T)
    A=np.vstack(blocks); b=A@np.ones(ncell); cells,w,rel=ecsw_greedy(A,b,max_cells,tol); return cells,w,rel

def residual_snapshots(bf,nx,ny,dt,traj,params,stride=4):
    """Collect Newton residuals from the periodic FOM solver.

    Captures intermediate Newton residuals during convergence to the
    solution at each time step.  These form the training data for the
    GNAT residual basis.

    Args:
        bf:     PeriodicBurgersFortran bindings.
        nx, ny: Grid.
        dt:     Time step.
        traj:   List of FOM trajectories.
        params: Corresponding (ν, phase) tuples.
        stride: Collect from every stride-th time step.

    Returns:
        (nstate, *) residual snapshot matrix.
    """
    cols=[]
    for Q,(nu,ph) in zip(traj,params):
        for k in range(1,Q.shape[1],stride):
            # Fortran captures up to maxres residuals from one Newton solve.
            R=bf.newton_residual_snapshots(nx,ny,dt,nu,Q[:,k-1],maxres=6)
            cols.extend(R[:,j] for j in range(R.shape[1]))
    return np.column_stack(cols)

def train_gnat(Rsnap,rR,m):
    """GNAT training: residual POD basis + gappy sampling mask.

    Args:
        Rsnap: (nstate, *) residual snapshot matrix.
        rR:    Number of residual modes.
        m:     Number of sample equation indices.

    Returns:
        (PhiR, s, ids): residual basis, singular values, sampling mask.
    """
    U,s,_=np.linalg.svd(Rsnap,full_matrices=False); PhiR=U[:,:rR]; ids=gnat_sample_indices(PhiR,m); return PhiR,s,ids
