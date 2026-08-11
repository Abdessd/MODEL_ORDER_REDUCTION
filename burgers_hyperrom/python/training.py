"""
Offline training routines for ROM and hyper-reduction (Dirichlet BC).

Training follows the standard offline/online paradigm of projection-based ROM:

  OFFLINE PHASE (one-time, potentially expensive):
    1. Run the FOM for several training parameter values (Re) to generate
       snapshot matrices of the state, the nonlinear function, and the
       Newton residual.
    2. Compute the POD basis Φ from state snapshots.
    3. Compute POD bases for the nonlinear function (U_nl) and residual (Φ_R).
    4. Determine hyper-reduction sampling patterns:
         - DEIM indices (greedy interpolation point selection)
         - ECSW cells + weights (sparse quadrature)
         - GNAT sample mask (gappy-POD equation sampling)

  ONLINE PHASE (cheap, called for each new parameter):
    Use the precomputed operators (Φ, U_nl, DEIM indices, ECSW weights,
    GNAT mask) to run the ROM at new parameter values without revisiting
    the expensive full-order computations.

Snapshot collection strategies:
  - State snapshots: the full-state solutions of the FOM at every (or every
    stride-th) time step, stored column-wise in a matrix S.
  - Nonlinear snapshots: N(q) evaluated at a subset of the state snapshots.
  - Residual snapshots: the Newton residual vectors R(q) encountered by the
    FOM's Newton solver during the time-stepping loop.  These capture the
    range of residuals the ROM's GNAT iteration will see.
"""

from __future__ import annotations
import numpy as np
from .bindings import BurgersFortran
from .rom import pod_basis, deim_indices, ecsw_greedy, gnat_sample_indices


def collect_fom_training(bf: BurgersFortran, nx, ny, dt, nsteps, re_values, delta=0.0, snapshot_stride=1):
    """Run the FOM at multiple training Reynolds numbers and collect state snapshots.

    This is the first offline step: generate a snapshot matrix S whose columns
    are the FOM state vectors at selected time instants across all training
    parameter values.  These snapshots carry the dynamical information needed
    to build a low-dimensional subspace.

    Args:
        bf:              Fortran binding object.
        nx, ny:          Grid dimensions.
        dt:              Time step.
        nsteps:          Number of time steps per training run.
        re_values:       List of Reynolds numbers (parameter values).
        delta:           Forcing parameter.
        snapshot_stride: Save every stride-th time step (1 = every step).

    Returns:
        (trajectories, times, S):
          trajectories — list of (nstate, n_snaps) arrays, one per Re.
          times        — 1-D array of snapshot times (shared across runs).
          S            — (nstate, total_snapshots) concatenated snapshot matrix.
    """
    trajectories=[]; times=None
    for re in re_values:
        Q,t=bf.solve(nx,ny,nsteps,dt,float(re),delta,stride=snapshot_stride)
        trajectories.append(Q)
        if times is None: times=t
    S=np.concatenate(trajectories,axis=1)
    return trajectories, times, S


def train_pod(S: np.ndarray, r: int):
    """Compute the POD basis from a snapshot matrix.

    1. Compute the reference state qref as the mean of all snapshots.
    2. Centre the snapshot matrix: X = S - qref.
    3. SVD X = U Σ V^T; keep the first r left singular vectors as Φ.
    4. Compute the cumulative energy capture: E_k = (Σ_{i=1}^k σ_i²) / (Σ σ_i²).

    Args:
        S: Snapshot matrix (nstate, n_snapshots).
        r: Number of POD modes to retain.

    Returns:
        (qref, Phi, s, energy):
          qref   — (nstate,) mean state.
          Phi    — (nstate, r) POD basis.
          s      — (min(nstate, n_snapshots),) singular values.
          energy — cumulative energy fractions (same length as s).
    """
    qref=np.mean(S,axis=1)
    Phi,s=pod_basis(S-qref[:,None],r)
    energy=np.cumsum(s*s)/np.sum(s*s)
    return qref,Phi,s,energy


def collect_nonlinear_snapshots(bf, nx, ny, trajectories, times, re_values, delta=0.0, stride=2):
    """Evaluate the nonlinear function N(q) on a subset of state snapshots.

    The snapshots of N(q) are used to build the DEIM and ECSW bases.
    To keep the matrix manageable, we subsample at regular intervals (stride).

    Args:
        bf:           Fortran bindings.
        nx, ny:       Grid dimensions.
        trajectories: List of FOM state trajectories (one per Re).
        times:        Array of snapshot times.
        re_values:    Reynolds numbers (one per trajectory).
        delta:        Forcing parameter.
        stride:       Evaluate N(q) every `stride` snapshots.

    Returns:
        (nstate, N_snap) matrix of nonlinear snapshots.
    """
    cols=[]
    for Q,re in zip(trajectories,re_values):
        for k in range(0,Q.shape[1],stride):
            cols.append(bf.nonlinear(nx,ny,float(times[k]),float(re),delta,Q[:,k]))
    return np.column_stack(cols)


def train_deim(Nsnap: np.ndarray, m: int):
    """DEIM offline training: build nonlinear basis and select interpolation indices.

    1. SVD the nonlinear snapshot matrix Nsnap to get U_nl.
    2. Keep the first m modes as U_m.
    3. Run the greedy DEIM index selection algorithm on U_m.

    The resulting indices p define the "magic points" at which the
    nonlinear function will be evaluated during the online phase.

    Args:
        Nsnap: (nstate, *) matrix of nonlinear snapshots.
        m:     Number of DEIM modes / interpolation points.

    Returns:
        (Unl, s, p):
          Unl — full nonlinear POD basis (all modes, nstate × min(nstate, N_snap)).
          s   — singular values.
          p   — (m,) DEIM interpolation indices.
    """
    Unl,s,_=np.linalg.svd(Nsnap,full_matrices=False)
    Um=Unl[:,:m]
    p=deim_indices(Um)
    return Unl,s,p


def train_ecsw(Phi: np.ndarray, Nsnap: np.ndarray, nint: int, max_cells: int, tol=1e-6):
    """ECSW offline training: select cells and compute quadrature weights.

    The ECSW method approximates the ROM-projected nonlinear forcing

        Φ^T N(q) = Σ_{e=1}^{nint} [Φ_u[e]·N_u[e] + Φ_v[e]·N_v[e]]

    by a sparse weighted sum over a subset of K ≪ nint cells.  This routine
    builds the stacked training matrix A where each row-block corresponds
    to a snapshot and each column corresponds to a physical cell.  Column e
    stores the reduced contribution G[e,:] = Φ_u[e]*N_u[e] + Φ_v[e]*N_v[e]
    for that snapshot.

    The exact integral (all cells, unit weights) is b = A·1.  The sparse
    weights w are obtained by the greedy forward-selection algorithm
    `ecsw_greedy`, which tries to match A[:, selected]·w ≈ b.

    Args:
        Phi:       (nstate, r) POD basis.
        Nsnap:     (nstate, N_snap) nonlinear snapshots.
        nint:      Number of interior cells = (nx-2)*(ny-2).
        max_cells: Maximum number of cells to select (budget K).
        tol:       Relative tolerance for the greedy algorithm.

    Returns:
        (cells, weights, rel_residual):
          cells        — (K',) selected cell indices.
          weights      — (K',) non-negative ECSW weights.
          rel_residual — final ‖b - A·w‖ / ‖b‖.
    """
    blocks=[]
    for k in range(Nsnap.shape[1]):
        nl=Nsnap[:,k]
        # G[e,:] is the reduced contribution from physical cell e
        # (u and v equations share one weight).
        G=Phi[:nint,:]*nl[:nint,None] + Phi[nint:,:]*nl[nint:,None]
        blocks.append(G.T)
    A=np.vstack(blocks)
    # The exact integral is the sum over all cells (equivalently, w = ones).
    b=A@np.ones(nint)
    cells,w,rel=ecsw_greedy(A,b,max_cells=max_cells,tol=tol)
    return cells,w,rel


def collect_residual_snapshots(bf, nx, ny, dt, trajectories, times, re_values, delta=0.0, stride=2):
    """Collect *actual* Newton residuals encountered by the Fortran FOM solver.

    During each FOM time step, Newton's method produces a sequence of
    residual vectors R(q^k) as it converges to q^{n+1}.  These residuals
    span the range of the time-discrete operator and provide a rich basis
    for GNAT's gappy-POD reconstruction.

    The Fortran subroutine `newton_residual_snapshots` captures up to
    `maxres` residuals from a single Newton solve (including intermediate
    iterates, not just the final one).

    Args:
        bf:           Fortran bindings.
        nx, ny:       Grid dimensions.
        dt:           Time step.
        trajectories: List of FOM state trajectories.
        times:        Snapshot times.
        re_values:    Reynolds numbers (one per trajectory).
        delta:        Forcing parameter.
        stride:       Collect from every stride-th time step.

    Returns:
        (nstate, total) matrix of residual snapshot vectors.
    """
    cols=[]
    for Q,re in zip(trajectories,re_values):
        for k in range(1,Q.shape[1],stride):
            qold=Q[:,k-1]; tnew=float(times[k])
            # Ask Fortran to return the Newton residuals during the solve
            # starting from qold to the solution at tnew.
            Rpath=bf.newton_residual_snapshots(nx,ny,dt,tnew,float(re),delta,qold,maxres=8)
            for j in range(Rpath.shape[1]):
                cols.append(Rpath[:,j])
    if not cols:
        raise ValueError('No residual snapshots collected')
    return np.column_stack(cols)

def train_gnat(Rsnap: np.ndarray, rR: int, m: int):
    """GNAT offline training: residual POD and gappy sampling mask.

    1. SVD the residual snapshot matrix Rsnap to get Φ_R (the residual basis).
    2. Keep the first r_R modes.
    3. Use the gnat_sample_indices routine to select m equation indices
       that give a well-conditioned gappy-POD interpolation.

    Args:
        Rsnap: (nstate, *) residual snapshot matrix.
        rR:    Number of residual POD modes to retain.
        m:     Number of sample equation indices (m ≥ rR).

    Returns:
        (PhiR, s, ids):
          PhiR — (nstate, rR) residual POD basis.
          s    — singular values of Rsnap.
          ids  — (m,) gappy-POD sample equation indices.
    """
    PhiR,s,_=np.linalg.svd(Rsnap,full_matrices=False)
    PhiR=PhiR[:,:rR]
    ids=gnat_sample_indices(PhiR,m)
    return PhiR,s,ids
