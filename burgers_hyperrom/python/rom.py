"""
Reduced-order model (ROM) solvers for the 2D Burgers equation (Dirichlet BC).

This module implements the core model-order reduction machinery:
  - POD (Proper Orthogonal Decomposition) using SVD of snapshot data.
  - Galerkin ROM: project the FOM ODE onto the POD basis and time-step in the
    reduced space.
  - Hyper-reduction methods that accelerate the evaluation of the
    projected nonlinear term via sparse sampling:
      * DEIM  (Discrete Empirical Interpolation Method)
      * ECSW  (Energy-Conserving Sampling and Weighting)
      * GNAT  (Gauss-Newton with Approximated Tensors / LSPG with gappy POD)

Mathematical formulation
------------------------
The full-order model (FOM) discretises the 2D Burgers equation

    ∂_t u + u·∇u = ν Δu   in Ω,  u = 0 on ∂Ω

on a uniform finite-difference grid (nx×ny) using backward Euler in time.
The resulting nonlinear algebraic system at each time step is solved by
Newton's method in Fortran.  The state vector q ∈ ℝ^{2·nint} stacks the
u- and v-velocity components of every interior node (nint = (nx-2)(ny-2)).

The ROM seeks q(t) ≈ q_ref + Φ a(t), where
  - q_ref ∈ ℝ^{nstate} is a reference state (usually the snapshot mean),
  - Φ ∈ ℝ^{nstate × r} is the POD basis (r ≪ nstate),
  - a(t) ∈ ℝ^r are the reduced coordinates.

Substituting into the backward-Euler residual

    R(q^n, q^{n-1}) = q^n - q^{n-1} - Δt·f(t^n, q^n) = 0

and Galerkin-projecting (multiplying by Φ^T) yields the ROM residual

    r(a^n, a^{n-1}) = a^n - a^{n-1} - Δt·Φ^T f(t^n, q_ref + Φ a^n) = 0.

Because f is nonlinear, Φ^T f(…) still costs O(nstate) to assemble.
Hyper-reduction approximates the projected nonlinear term cheaply.

DEIM (Discrete Empirical Interpolation Method)
  Approximates the nonlinear function N(q) as

    N(q) ≈ U_m (P^T U_m)^{-1} P^T N(q),

  where U_m ∈ ℝ^{n×m} is a POD basis of nonlinear snapshots and P selects
  m interpolation points (DEIM indices).  Only m component evaluations are
  required instead of n.

ECSW (Energy-Conserving Sampling and Weighting)
  Approximates the nonlinear integral (projected residual) as

    Φ^T N(q) ≈ V_u^T diag(w) N_u(q) + V_v^T diag(w) N_v(q),

  where w ∈ ℝ^K are non-negative weights assigned to K selected mesh cells
  (K ≪ nint).  The weights are obtained by solving a sparse non-negative
  least-squares problem using the greedy `ecsw_greedy` algorithm.

GNAT (Gauss-Newton with Approximated Tensors / gappy-POD LSPG)
  Instead of Galerkin projection, the LSPG (Least-Squares Petrov-Galerkin)
  approach minimises the *sampled* residual norm:

    min_a  || (P^T Φ_R)^+ · P^T R(q_ref + Φ a, q_old) ||^2,

  where Φ_R is a POD basis of the residual snapshots and P selects a
  subset of equations (sample indices).  The minimisation is performed
  via Gauss-Newton iterations with a backtracking line search.  This
  converges to a stationary point (‖grad‖ ≤ tol) even when the residual
  cannot be driven to zero.
"""

from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from scipy.optimize import root, nnls
from scipy.linalg import qr

from .bindings import BurgersFortran


def pod_basis(X: np.ndarray, r: int):
    """Compute the first `r` POD basis vectors via the SVD of a snapshot matrix.

    Args:
        X: Snapshot matrix of shape (nstate, n_snapshots).  Each column is a
           centred state vector (q_k - q_ref).
        r: Number of POD modes to retain (r ≤ min(nstate, n_snapshots)).

    Returns:
        (Phi, s):  Phi ∈ ℝ^{nstate × r} (the POD basis, orthonormal columns),
        and the full vector of singular values s.
    """
    U, s, VT = np.linalg.svd(X, full_matrices=False)
    return U[:, :r], s


def relative_trajectory_error(Qrom: np.ndarray, Qfom: np.ndarray) -> float:
    """Frobenius-norm relative error between ROM and FOM trajectories.

    ||Q_{rom} - Q_{fom}||_F / ||Q_{fom}||_F
    """
    return float(np.linalg.norm(Qrom-Qfom) / np.linalg.norm(Qfom))


def deim_indices(U: np.ndarray) -> np.ndarray:
    """Classical DEIM greedy interpolation indices for columns of U.

    Given an orthonormal basis U ∈ ℝ^{n × m}, DEIM selects m row indices
    p = (p_1, …, p_m) such that the interpolation matrix U[p,:] is
    nonsingular and well-conditioned.  The algorithm is greedy:

      1. p_1 = argmax |u_1|                     (pick the largest entry of col 0)
      2. For ℓ = 2,…,m:
           solve  U[p, :ℓ] c = U[p, ℓ]          (interpolate col ℓ at past indices)
           residual  r = u_ℓ - U[:, :ℓ] c        (interpolation error)
           p_ℓ = argmax |r|                       (pick index of max remaining error)

    Args:
        U: (n, m) matrix whose columns are (usually nonlinear) POD modes.

    Returns:
        Integer array of length m containing the DEIM row indices.
    """
    n, m = U.shape
    # First index: row with largest absolute entry in the first column.
    p = [int(np.argmax(np.abs(U[:, 0])))]
    for ell in range(1, m):
        # Interpolation coefficients for column ell at previously selected rows.
        Up = U[np.asarray(p), :ell]
        rhs = U[np.asarray(p), ell]
        c = np.linalg.solve(Up, rhs)
        # Interpolation error over all rows.
        res = U[:, ell] - U[:, :ell] @ c
        p.append(int(np.argmax(np.abs(res))))
    return np.asarray(p, dtype=np.int32)


def gnat_sample_indices(PhiR: np.ndarray, m: int) -> np.ndarray:
    """Select m row indices for gappy-POD residual sampling (GNAT sample mask).

    A two-phase procedure:
      1. QR with column pivoting on Φ_R^T selects the first r_R rows that make
         the interpolation well-conditioned (≈ DEIM-like coverage).
      2. If m > r_R, the remaining slots are filled by rows with the largest
         *leverage scores* ‖Φ_R[i,:]‖² (i.e. rows where the residual basis
         has the most energy), avoiding duplicates with the QR-selected set.

    This balances numerical conditioning (QR) with reconstruction accuracy
    (leverage-score oversampling).

    Args:
        PhiR: (nstate, r_R) residual POD basis.
        m:     Total number of sample indices to select.  Must satisfy m ≥ r_R.

    Returns:
        Integer array of length m containing the selected equation indices.
    """
    rR = PhiR.shape[1]
    if m < rR:
        raise ValueError("GNAT needs at least as many samples as residual modes")
    # Phase 1: QR with column pivoting on the transpose picks rR well-conditioned rows.
    _, _, piv = qr(PhiR.T, mode='economic', pivoting=True)
    first = list(map(int, piv[:rR]))
    if m > rR:
        # Phase 2: leverage scores = squared row-norms; high-leverage rows
        # contribute most to the residual reconstruction.
        leverage = np.sum(PhiR**2, axis=1)
        remaining = [i for i in np.argsort(leverage)[::-1] if i not in set(first)]
        first.extend(map(int, remaining[:m-rR]))
    return np.asarray(first[:m], dtype=np.int32)


def ecsw_greedy(A: np.ndarray, b: np.ndarray, max_cells: int, tol: float = 1e-6):
    """
    Sparse non-negative mesh-sampling/weighting training (ECSW offline phase).

    The ECSW method seeks a sparse set of mesh cells and non-negative weights
    w ≥ 0 such that

        Σ_e w_e · A[:, e]  ≈  b

    where A[:, e] is the stacked reduced contribution of physical cell e over
    all training snapshots, and b = A·1 is the exact stacked reduced nonlinear
    vector (i.e. b is the integral approximated by a uniform-weight quadrature
    over all cells).

    The algorithm is a greedy forward selection with NNLS re-weighting:
      - At each iteration, select the cell with the largest correlation with
        the current residual (matching-pursuit style).
      - Solve the non-negative least-squares problem on the active set to
        update the weights.
      - Stop when the relative residual falls below `tol` or `max_cells` are
        selected.
      - Finally, prune weights smaller than a threshold (1e-12 of max weight).

    Args:
        A:         (n_snapshots*dim, nint) matrix of cell contributions.
        b:         Right-hand side vector (exact ROM nonlinear projection).
        max_cells: Maximum number of cells (budget).
        tol:       Relative residual tolerance for early stopping.

    Returns:
        (cells, weights, rel_residual):  cells are 0-indexed cell indices
        (int32), weights are the non-negative ECSW weights, rel_residual is
        ‖b - A[:, cells]·weights‖ / ‖b‖.
    """
    active: list[int] = []
    weights = np.zeros(A.shape[1])
    residual = b.copy()
    bnorm = max(np.linalg.norm(b), 1e-30)
    available = np.ones(A.shape[1], dtype=bool)  # tracks cells not yet selected
    for _ in range(max_cells):
        # Correlation of each cell with the current residual.
        corr = A.T @ residual
        corr[~available] = -np.inf
        j = int(np.argmax(corr))
        if not np.isfinite(corr[j]):
            break
        active.append(j)
        available[j] = False
        # Re-solve NNLS on the current active set.
        w, _ = nnls(A[:, active], b)
        residual = b - A[:, active] @ w
        if np.linalg.norm(residual)/bnorm <= tol:
            break
    if active:
        active_arr=np.asarray(active,dtype=np.int32)
        w=np.asarray(w,dtype=float)
        # Prune zero (or near-zero) weights.
        keep=w > 1e-12*max(1.0,float(np.max(w)))
        active_arr=active_arr[keep]; w=w[keep]
        residual=b-A[:,active_arr]@w if active_arr.size else b.copy()
        return active_arr,w,np.linalg.norm(residual)/bnorm
    return np.empty(0,dtype=np.int32),np.empty(0),1.0


@dataclass
class ReducedModelData:
    """Container for the reduced-order model's precomputed data.

    Attributes:
        nx, ny: Grid dimensions (including boundary nodes).
        dt:      Time-step size.
        delta:   Forcing parameter (traveling-front case).
        qref:    Reference state, shape (nstate,), typically the snapshot mean.
        Phi:     POD basis matrix, shape (nstate, r), orthonormal columns.
    """
    nx: int
    ny: int
    dt: float
    delta: float
    qref: np.ndarray
    Phi: np.ndarray

    @property
    def r(self):
        """Reduced dimension (number of POD modes)."""
        return self.Phi.shape[1]
    @property
    def nstate(self):
        """Full-order state dimension = 2 * (nx-2) * (ny-2)."""
        return self.Phi.shape[0]
    @property
    def nint(self):
        """Number of interior grid points (per component)."""
        return (self.nx-2)*(self.ny-2)


class ROMSolvers:
    """Online ROM solvers for the 2D Burgers equation with Dirichlet BC.

    Provides four time-stepping strategies:
      - POD-Galerkin (no hyper-reduction)
      - DEIM (interpolation-based hyper-reduction)
      - ECSW  (quadrature-based hyper-reduction)
      - GNAT  (least-squares Petrov-Galerkin with gappy-POD)

    All methods solve a root-finding problem at each time step (implicit
    backward-Euler formulation).
    """
    def __init__(self, bf: BurgersFortran, data: ReducedModelData):
        """
        Args:
            bf:   Fortran binding object (provides low-level operator evaluations).
            data: Precomputed ROM data (grid, basis, etc.).
        """
        self.bf = bf
        self.d = data

    def initial_coordinates(self, re: float):
        """Project the exact initial condition into reduced coordinates.

        a0 = Φ^T (q0(re) - q_ref)
        """
        q0 = self.bf.exact_state(self.d.nx, self.d.ny, 0.0, re, self.d.delta)
        return self.d.Phi.T @ (q0-self.d.qref)

    def reconstruct(self, A: np.ndarray):
        """Reconstruct full-order states from reduced-coordinate trajectories.

        Q[:, k] = q_ref + Φ · A[:, k]
        """
        return self.d.qref[:,None] + self.d.Phi @ A

    def galerkin(self, re: float, nsteps: int, tol=1e-10):
        """POD-Galerkin ROM: project the full-order residual Φ^T R(·) = 0.

        At each time step we solve the r-dimensional nonlinear system

            r(a) = a - a_old - Δt · Φ^T f(t, q_ref + Φ a) = 0

        via scipy's HYBRD (modified Powell hybrid) root-finder.  This requires
        one full-order RHS evaluation per residual call (no hyper-reduction),
        so it is "cheap" in the sense of state size but still costs O(nstate)
        per iteration.

        Args:
            re:      Reynolds number (1/ν).
            nsteps:  Number of time steps.
            tol:     Root-finding tolerance (xtol in HYBRD).

        Returns:
            (A, elapsed):
              A      — (r, nsteps+1) reduced-coordinate trajectory.
              elapsed — wall-clock time in seconds.
        """
        d=self.d; bf=self.bf; Phi=d.Phi
        A=np.empty((d.r,nsteps+1)); A[:,0]=self.initial_coordinates(re)
        t0=time.perf_counter()
        for n in range(1,nsteps+1):
            tn=n*d.dt; aold=A[:,n-1]
            def rr(a):
                # Full-order state reconstruction + RHS evaluation.
                q=d.qref+Phi@a
                return a-aold-d.dt*(Phi.T@bf.rhs(d.nx,d.ny,tn,re,d.delta,q))
            sol=root(rr,aold,method='hybr',options={'xtol':tol})
            if not sol.success and np.linalg.norm(rr(sol.x))>1e-8:
                raise RuntimeError(f'Galerkin solve failed at step {n}: {sol.message}')
            A[:,n]=sol.x
        elapsed=time.perf_counter()-t0
        return A, elapsed

    def deim(self, re: float, nsteps: int, Unl: np.ndarray, p: np.ndarray, tol=1e-10):
        """DEIM hyper-reduced Galerkin ROM.

        The nonlinear term N(q) is approximated via DEIM:

            N(q) ≈ U_m (P^T U_m)^{-1} P^T N(q)

        where U_m = Unl[:, :m] is a POD basis of nonlinear snapshots and
        P is a selector matrix defined by the DEIM indices p.  The projected
        nonlinear term becomes

            Φ^T N ≈ B · N(q)[p]   with   B = Φ^T U_m (P^T U_m)^{-1}.

        Only m = len(p) nonlinear function evaluations are computed per step
        (instead of nstate).  The linear diffusion term is treated exactly
        via precomputed reduced operators Lr, cref, br.

        Args:
            re:      Reynolds number.
            nsteps:  Number of time steps.
            Unl:     (nstate, *) nonlinear POD basis (full matrix, columns are modes).
            p:       DEIM interpolation indices (length m).
            tol:     Root-finding tolerance.

        Returns:
            (A, elapsed): reduced-coordinate trajectory and wall-clock time.
        """
        d=self.d; bf=self.bf; Phi=d.Phi
        m=len(p); Um=Unl[:,:m]
        # Interpolation matrix: restrict Um to the DEIM rows.
        interp=Um[p,:]
        # DEIM projection operator B = Φ^T Um (P^T Um)^{-1} ∈ ℝ^{r × m}
        B=(Phi.T@Um)@np.linalg.inv(interp)
        # Precomputed reduced diffusion: Lr (r×r), cref (r,).
        Lr,cref=bf.reduced_diffusion_setup(d.nx,d.ny,re,d.qref,Phi)
        A=np.empty((d.r,nsteps+1)); A[:,0]=self.initial_coordinates(re)
        t0=time.perf_counter()
        for n in range(1,nsteps+1):
            tn=n*d.dt; aold=A[:,n-1]
            br=bf.reduced_diffusion_boundary(d.nx,d.ny,tn,re,d.delta,Phi)
            def rr(a):
                # Sample nonlinear term only at the m DEIM indices.
                ns=bf.sample_nonlinear_reduced(d.nx,d.ny,tn,re,d.delta,d.qref,Phi,a,p)
                # ROM RHS = linear(diffusion) + DEIM-approximated nonlinear.
                rhsr=cref+Lr@a+br+B@ns
                return a-aold-d.dt*rhsr
            sol=root(rr,aold,method='hybr',options={'xtol':tol})
            if not sol.success and np.linalg.norm(rr(sol.x))>1e-8:
                raise RuntimeError(f'DEIM solve failed at step {n}: {sol.message}')
            A[:,n]=sol.x
        return A, time.perf_counter()-t0

    def ecsw(self, re: float, nsteps: int, cells: np.ndarray, weights: np.ndarray, tol=1e-10):
        """ECSW hyper-reduced Galerkin ROM.

        ECSW replaces the projected nonlinear integral

            Φ^T N(q) = Σ_e (Φ_e · N_e(q))                        (all nint cells)

        with a sparse weighted sum over selected cells:

            Φ^T N(q) ≈ Σ_{e∈cells} w_e (Φ_e · N_e(q)).

        Here the state vector stores (u,v) interleaved as [u_1…u_{nint}, v_1…v_{nint}],
        so cells indices for v are offset by nint.  The weight w_e is the same for
        both u and v contributions (one weight per physical cell).

        Args:
            re:      Reynolds number.
            nsteps:  Number of time steps.
            cells:   Selected physical cell indices (length K, 0-based).
            weights: Non-negative ECSW weights (length K).
            tol:     Root-finding tolerance.

        Returns:
            (A, elapsed): reduced-coordinate trajectory and wall-clock time.
        """
        d=self.d; bf=self.bf; Phi=d.Phi; nint=d.nint
        cells=np.asarray(cells,dtype=np.int32); weights=np.asarray(weights)
        # Build the full selection mask: cells for u (0..nint-1) and v (nint..2*nint-1).
        ids=np.concatenate([cells,nint+cells]).astype(np.int32)
        Vu=Phi[cells,:]; Vv=Phi[nint+cells,:]
        Lr,cref=bf.reduced_diffusion_setup(d.nx,d.ny,re,d.qref,Phi)
        A=np.empty((d.r,nsteps+1)); A[:,0]=self.initial_coordinates(re)
        t0=time.perf_counter()
        for n in range(1,nsteps+1):
            tn=n*d.dt; aold=A[:,n-1]
            br=bf.reduced_diffusion_boundary(d.nx,d.ny,tn,re,d.delta,Phi)
            def rr(a):
                # Evaluate nonlinear term only at the selected cells.
                vals=bf.sample_nonlinear_reduced(d.nx,d.ny,tn,re,d.delta,d.qref,Phi,a,ids)
                # Weighted sum: Vu^T·diag(w)·N_u + Vv^T·diag(w)·N_v.
                nlproj=Vu.T@(weights*vals[:len(cells)]) + Vv.T@(weights*vals[len(cells):])
                rhsr=cref+Lr@a+br+nlproj
                return a-aold-d.dt*rhsr
            sol=root(rr,aold,method='hybr',options={'xtol':tol})
            if not sol.success and np.linalg.norm(rr(sol.x))>1e-8:
                raise RuntimeError(f'ECSW solve failed at step {n}: {sol.message}')
            A[:,n]=sol.x
        return A, time.perf_counter()-t0

    def gnat(self, re: float, nsteps: int, PhiR: np.ndarray, sample_ids: np.ndarray,
             gn_tol=1e-10, gn_max=15):
        """GNAT (Gauss-Newton with Approximated Tensors / gappy-POD LSPG).

        Instead of solving the Galerkin-projected system Φ^T R = 0, GNAT
        solves the *sampled* least-squares problem

            min_a ½ ‖ (P^T Φ_R)^+ · P^T R(q_ref + Φ a, q_old) ‖²

        where Φ_R is a POD basis of FOM residual snapshots and P selects a
        subset of m ≪ nstate equations.  The operator (P^T Φ_R)^+ is the
        pseudo-inverse of the gappy restriction of the residual basis, giving
        an m-vector y = Pinv @ P^T R.  The Gauss-Newton iteration updates

            a ← a + λ · da,    da = -(J_g^T J_g)^{-1} J_g^T y,

        where J_g = Pinv @ P^T (∂R/∂a) is the sampled reduced Jacobian.
        A backtracking Armijo line search (halving λ up to 10 times) ensures
        sufficient decrease of ‖y‖.  The iteration stops when

           ‖J_g^T y‖ ≤ tol·(1 + ‖y‖)        (stationarity)
        or ‖da‖      ≤ tol·(1 + ‖a‖)         (step size convergence).

        Args:
            re:         Reynolds number.
            nsteps:     Number of time steps.
            PhiR:       (nstate, r_R) residual POD basis.
            sample_ids: Row indices of the gappy mask (length m ≥ r_R).
            gn_tol:     Gauss-Newton tolerance for stationarity/step size.
            gn_max:     Maximum Gauss-Newton iterations per time step.

        Returns:
            (A, elapsed, total_its):  reduced-coordinate trajectory,
            wall-clock time, and total number of GN iterations across all steps.
        """
        d=self.d; bf=self.bf; Phi=d.Phi
        Pmat=PhiR[sample_ids,:]
        # (P^T Φ_R)^+, precomputed once for all time steps.
        Pinv=np.linalg.pinv(Pmat)
        A=np.empty((d.r,nsteps+1)); A[:,0]=self.initial_coordinates(re)
        total_its=0; t0=time.perf_counter()
        for n in range(1,nsteps+1):
            tn=n*d.dt; aold=A[:,n-1]; a=aold.copy()
            for it in range(gn_max):
                # Sampled residual: P^T R.
                rs=bf.sample_residual_reduced(d.nx,d.ny,d.dt,tn,re,d.delta,d.qref,Phi,a,aold,sample_ids)
                # y = (P^T Φ_R)^+ · P^T R  (generalised residual).
                y=Pinv@rs
                # Sampled Jacobian: P^T (∂R/∂a).
                Js=bf.sample_jacobian_basis(d.nx,d.ny,d.dt,tn,re,d.delta,d.qref,Phi,a,sample_ids)
                Jg=Pinv@Js
                # Gradient of ½‖y‖² = J_g^T y.
                grad=Jg.T@y
                # Convergence check: stationarity of the objective.
                # Note: LSPG/GNAT minimizes a generally nonzero residual;
                # convergence is stationarity, not ‖R‖ → 0.
                # Also stop when the Gauss-Newton step is negligible.
                if np.linalg.norm(grad) <= gn_tol*(1.0+np.linalg.norm(y)):
                    break
                # Gauss-Newton direction.
                da=np.linalg.lstsq(Jg,-y,rcond=None)[0]
                if np.linalg.norm(da) <= gn_tol*(1.0+np.linalg.norm(a)):
                    break
                f0=np.linalg.norm(y)
                lam=1.0
                accepted=False
                # Backtracking line search: halve step until ‖y‖ decreases.
                for _ in range(10):
                    atr=a+lam*da
                    rt=bf.sample_residual_reduced(d.nx,d.ny,d.dt,tn,re,d.delta,d.qref,Phi,atr,aold,sample_ids)
                    if np.linalg.norm(Pinv@rt) < f0:
                        a=atr; accepted=True; break
                    lam*=0.5
                if not accepted:
                    # Fallback: take a small step in the GN direction anyway.
                    a=a+0.1*da
            total_its += it+1
            A[:,n]=a
        return A, time.perf_counter()-t0, total_its
