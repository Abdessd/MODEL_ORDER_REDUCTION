"""
ctypes bindings to the Fortran Burgers solvers (libburgers.so).

This module provides two wrapper classes that bridge Python (numpy) and
Fortran via the ctypes FFI (Foreign Function Interface):

  - BurgersFortran           — Dirichlet BC, traveling-front benchmark.
  - PeriodicBurgersFortran   — Periodic BC, low-viscosity stress test.

Data-layout conventions
-----------------------
Both solvers use a flattened, interleaved state vector:

    q = [u_1, u_2, …, u_{n}, v_1, v_2, …, v_{n}]

For Dirichlet BC:  n = nint  = (nx-2)*(ny-2)   (interior nodes only)
For periodic BC:   n = ncell = nx*ny             (all nodes)

Interior nodes are stored in row-major (C) order in memory but the Fortran
subroutines expect column-major (Fortran) layout.  This is handled by:
  - Using `np.asfortranarray()` for arrays that Fortran will read/write
    as 2-D slices (e.g., the POD basis Φ, the snapshot array).
  - Using `order='F'` when pre-allocating output arrays.
  - Using `.copy()` with `order='F'` or `order='C'` on return to decouple
    from Fortran-allocated memory.

Type mapping
------------
  Fortran INTEGER    ↔  ctypes.c_int
  Fortran REAL(8)    ↔  ctypes.c_double
  Fortran array      ↔  numpy array passed via `.ctypes.data_as(POINTER(…))`

Pointer helpers
---------------
  _dptr(a)  — returns a.ctypes.data_as(PDouble) for float64 arrays.
  _iptr(a)  — returns a.ctypes.data_as(PInt)    for int32 arrays.

All Fortran routines are passed via ctypes.CDLL and have their argument
types explicitly declared (via .argtypes) to prevent stack corruption and
enable safe calling.  Return types are set to None (void) because Fortran
subroutines return via pointer arguments.
"""

from __future__ import annotations
import ctypes as ct
from pathlib import Path
import numpy as np

# Locate the shared library relative to this source file.
# Layout:  burgers_hyperrom/python/bindings.py
#          burgers_hyperrom/libburgers.so
_ROOT = Path(__file__).resolve().parents[1]
_LIB = _ROOT / 'libburgers.so'

# ctypes type aliases for Fortran interoperability.
c_int = ct.c_int
c_double = ct.c_double
PDouble = ct.POINTER(c_double)   # pointer to float64
PInt = ct.POINTER(c_int)         # pointer to int32


def _dptr(a: np.ndarray) -> PDouble:
    """Get a ctypes pointer to a numpy float64 array's data buffer."""
    return a.ctypes.data_as(PDouble)


def _iptr(a: np.ndarray) -> PInt:
    """Get a ctypes pointer to a numpy int32 array's data buffer."""
    return a.ctypes.data_as(PInt)


class BurgersFortran:
    """ctypes wrapper for the Dirichlet-BC Burgers FOM (traveling-front benchmark).

    Wraps the Fortran subroutines in libburgers.so:
      burgers_exact_state             — exact analytical solution (for validation).
      burgers_rhs                     — full right-hand side  f(t,q).
      burgers_nonlinear               — nonlinear term N(q) = (u·∇)u.
      burgers_residual                — backward-Euler residual R(qnew, qold).
      burgers_solve                   — FOM time-stepper (Newton in Fortran).
      burgers_newton_residual_snapshots — capture Newton residuals during a solve.
      burgers_sample_nonlinear_reduced   — evaluate N at selected equation indices.
      burgers_sample_residual_reduced    — evaluate R at selected equation indices.
      burgers_sample_jacobian_basis      — finite-difference reduced Jacobian at
                                           selected equation indices.
      burgers_reduced_diffusion_setup    — precompute Lr, cref for linear diffusion.
      burgers_reduced_diffusion_boundary — compute boundary forcing term br(t).
    """
    def __init__(self, libpath: str | Path = _LIB):
        self.lib = ct.CDLL(str(libpath))
        self._set_signatures()

    def _set_signatures(self):
        """Declare Fortran subroutine argument types for type-safe calling.

        All subroutines are void (return nothing); results are written into
        pointer arguments.  Arrays are always the last arguments (Fortran
        convention: scalar args first, then arrays).
        """
        L = self.lib
        L.burgers_exact_state.argtypes = [c_int,c_int,c_double,c_double,c_double,PDouble]
        L.burgers_rhs.argtypes = [c_int,c_int,c_double,c_double,c_double,PDouble,PDouble]
        L.burgers_nonlinear.argtypes = [c_int,c_int,c_double,c_double,c_double,PDouble,PDouble]
        L.burgers_residual.argtypes = [c_int,c_int,c_double,c_double,c_double,c_double,PDouble,PDouble,PDouble]
        L.burgers_solve.argtypes = [c_int,c_int,c_int,c_double,c_double,c_double,c_int,PDouble,PDouble,c_int,PInt,
                                     c_double,c_int,c_double,c_int,PInt]
        L.burgers_newton_residual_snapshots.argtypes = [c_int,c_int,c_double,c_double,c_double,c_double,PDouble,PDouble,c_int,PInt,c_double,c_int,c_double,c_int,PInt]
        L.burgers_sample_nonlinear_reduced.argtypes = [c_int,c_int,c_double,c_double,c_double,PDouble,PDouble,c_int,PDouble,c_int,PInt,PDouble]
        L.burgers_sample_residual_reduced.argtypes = [c_int,c_int,c_double,c_double,c_double,c_double,PDouble,PDouble,c_int,PDouble,PDouble,c_int,PInt,PDouble]
        L.burgers_sample_jacobian_basis.argtypes = [c_int,c_int,c_double,c_double,c_double,c_double,PDouble,PDouble,c_int,PDouble,c_int,PInt,PDouble]
        L.burgers_reduced_diffusion_setup.argtypes = [c_int,c_int,c_double,PDouble,PDouble,c_int,PDouble,PDouble]
        L.burgers_reduced_diffusion_boundary.argtypes = [c_int,c_int,c_double,c_double,c_double,PDouble,c_int,PDouble]
        for name in [
            'burgers_exact_state','burgers_rhs','burgers_nonlinear','burgers_residual','burgers_solve',
            'burgers_newton_residual_snapshots','burgers_sample_nonlinear_reduced','burgers_sample_residual_reduced','burgers_sample_jacobian_basis',
            'burgers_reduced_diffusion_setup','burgers_reduced_diffusion_boundary']:
            getattr(L,name).restype = None

    @staticmethod
    def nstate(nx: int, ny: int) -> int:
        """Full state dimension = 2 * interior nodes = 2*(nx-2)*(ny-2)."""
        return 2*(nx-2)*(ny-2)

    def exact_state(self,nx,ny,t,re,delta=0.0):
        """Evaluate the analytical exact solution (traveling front) at time t."""
        q=np.empty(self.nstate(nx,ny),dtype=np.float64)
        self.lib.burgers_exact_state(nx,ny,t,re,delta,_dptr(q))
        return q

    def rhs(self,nx,ny,t,re,delta,q):
        """Full right-hand side f(t,q) of the Burgers PDE."""
        q=np.ascontiguousarray(q,dtype=np.float64)
        out=np.empty_like(q)
        self.lib.burgers_rhs(nx,ny,t,re,delta,_dptr(q),_dptr(out))
        return out

    def nonlinear(self,nx,ny,t,re,delta,q):
        """Nonlinear advection term N(q) = (u·∇)u."""
        q=np.ascontiguousarray(q,dtype=np.float64)
        out=np.empty_like(q)
        self.lib.burgers_nonlinear(nx,ny,t,re,delta,_dptr(q),_dptr(out))
        return out

    def residual(self,nx,ny,dt,tnew,re,delta,qnew,qold):
        """Backward-Euler residual: R = q_new - q_old - Δt·f(t_new, q_new)."""
        qnew=np.ascontiguousarray(qnew,dtype=np.float64); qold=np.ascontiguousarray(qold,dtype=np.float64)
        out=np.empty_like(qnew)
        self.lib.burgers_residual(nx,ny,dt,tnew,re,delta,_dptr(qnew),_dptr(qold),_dptr(out))
        return out

    def solve(self,nx,ny,nsteps,dt,re,delta=0.0,stride=1,newton_tol=1e-10,newton_max=15,lin_tol=1e-8,lin_max=300):
        """Run the FOM time-stepper (backward Euler with Newton in Fortran).

        Args:
            nx, ny:      Grid dimensions.
            nsteps:      Number of time steps.
            dt:          Time-step size.
            re:          Reynolds number (1/ν).
            delta:       Forcing parameter.
            stride:      Save every stride-th snapshot to the output.
            newton_tol:  Newton convergence tolerance.
            newton_max:  Max Newton iterations per step.
            lin_tol:     Linear solver tolerance (GMRES or similar).
            lin_max:     Max linear solver iterations.

        Returns:
            (Q, times):  Q is (nstate, n_snapshots) state array,
            times is (n_snapshots,) array of snapshot times.
        """
        n=self.nstate(nx,ny)
        maxsnaps=nsteps//stride+3  # +3 for safety margin
        # Fortran writes column-major; use order='F'.
        snaps=np.empty((n,maxsnaps),dtype=np.float64,order='F')
        times=np.empty(maxsnaps,dtype=np.float64)
        ns=c_int(0); status=c_int(0)
        self.lib.burgers_solve(nx,ny,nsteps,dt,re,delta,stride,_dptr(snaps),_dptr(times),maxsnaps,ct.byref(ns),
                               newton_tol,newton_max,lin_tol,lin_max,ct.byref(status))
        if status.value != 0:
            raise RuntimeError(f'Fortran FOM failed at status={status.value}')
        return np.array(snaps[:,:ns.value],order='F',copy=True), times[:ns.value].copy()


    def newton_residual_snapshots(self,nx,ny,dt,tnew,re,delta,qold,maxres=12,newton_tol=1e-10,newton_max=15,lin_tol=1e-8,lin_max=300):
        """Collect Newton residual vectors during one FOM time-step solve.

        Starting from qold, the Fortran Newton solver iterates toward the
        solution at tnew.  This captures the intermediate residual vectors
        R(q^k) at each Newton iterate, which are saved into the output matrix
        for offline GNAT residual-basis training.

        Args:
            qold:       Previous time-step state (nstate,).
            maxres:     Max number of residuals to capture (buffer size).
            other args: Same as solve().

        Returns:
            (nstate, n_captured) matrix of residual vectors.
        """
        qold=np.ascontiguousarray(qold,dtype=np.float64)
        n=self.nstate(nx,ny)
        R=np.empty((n,maxres),dtype=np.float64,order='F')
        nres=c_int(0); status=c_int(0)
        self.lib.burgers_newton_residual_snapshots(nx,ny,dt,tnew,re,delta,_dptr(qold),_dptr(R),maxres,ct.byref(nres),
                                                    newton_tol,newton_max,lin_tol,lin_max,ct.byref(status))
        if status.value != 0:
            raise RuntimeError(f'Newton residual capture failed, status={status.value}')
        return np.array(R[:,:nres.value],copy=True,order='F')

    def sample_nonlinear_reduced(self,nx,ny,t,re,delta,qref,Phi,a,eqids):
        """Evaluate the nonlinear term N at selected equation indices (hyper-reduction).

        Computes the nonlinear function at the state q = qref + Φ·a, then
        returns only the components indexed by eqids.  Used by DEIM and
        ECSW solvers to avoid computing the full N(q).

        Args:
            qref:  Reference state (nstate,).
            Phi:   POD basis (nstate, r), Fortran-ordered.
            a:     Reduced coordinates (r,).
            eqids: Equation indices to sample (int32).

        Returns:
            (len(eqids),) sampled nonlinear values.
        """
        qref=np.ascontiguousarray(qref,dtype=np.float64)
        Phi=np.asfortranarray(Phi,dtype=np.float64); a=np.ascontiguousarray(a,dtype=np.float64)
        ids=np.ascontiguousarray(eqids,dtype=np.int32)
        out=np.empty(ids.size,dtype=np.float64)
        self.lib.burgers_sample_nonlinear_reduced(nx,ny,t,re,delta,_dptr(qref),_dptr(Phi),Phi.shape[1],_dptr(a),ids.size,_iptr(ids),_dptr(out))
        return out

    def sample_residual_reduced(self,nx,ny,dt,tnew,re,delta,qref,Phi,anew,aold,eqids):
        """Evaluate the backward-Euler residual at selected equation indices.

        R = q_new - q_old - Δt·f(t_new, q_new), evaluated only at eqids.
        Used by the GNAT solver to compute the sampled residual P^T R.

        Args:
            anew:  Reduced coordinates a^{n} (current step).
            aold:  Reduced coordinates a^{n-1} (previous step).
            eqids: Sampled equation indices.

        Returns:
            (len(eqids),) sampled residual values.
        """
        qref=np.ascontiguousarray(qref,dtype=np.float64); Phi=np.asfortranarray(Phi,dtype=np.float64)
        anew=np.ascontiguousarray(anew,dtype=np.float64); aold=np.ascontiguousarray(aold,dtype=np.float64)
        ids=np.ascontiguousarray(eqids,dtype=np.int32); out=np.empty(ids.size,dtype=np.float64)
        self.lib.burgers_sample_residual_reduced(nx,ny,dt,tnew,re,delta,_dptr(qref),_dptr(Phi),Phi.shape[1],_dptr(anew),_dptr(aold),ids.size,_iptr(ids),_dptr(out))
        return out

    def sample_jacobian_basis(self,nx,ny,dt,tnew,re,delta,qref,Phi,a,eqids):
        """Compute the reduced Jacobian ∂(P^T R)/∂a at sampled equation indices.

        Using finite differences on the sampled residual, the Fortran
        subroutine computes the (n_samples × r) Jacobian submatrix.
        This is the J_s matrix used in Gauss-Newton iterations for GNAT.

        Args:
            qref, Phi, a: ROM state representation.
            eqids:        Sampled equation indices.

        Returns:
            (len(eqids), r) Jacobian matrix (C-contiguous).
        """
        qref=np.ascontiguousarray(qref,dtype=np.float64); Phi=np.asfortranarray(Phi,dtype=np.float64)
        a=np.ascontiguousarray(a,dtype=np.float64); ids=np.ascontiguousarray(eqids,dtype=np.int32)
        J=np.empty((ids.size,Phi.shape[1]),dtype=np.float64,order='F')
        self.lib.burgers_sample_jacobian_basis(nx,ny,dt,tnew,re,delta,_dptr(qref),_dptr(Phi),Phi.shape[1],_dptr(a),ids.size,_iptr(ids),_dptr(J))
        return np.array(J,copy=True,order='F')

    def reduced_diffusion_setup(self,nx,ny,re,qref,Phi):
        """Precompute the reduced linear diffusion operator Lr and constant cref.

        The linear (diffusion + linearised forcing) part of the RHS is
        separated from the nonlinear convection term:

            Φ^T f_lin = cref + Lr·a + br(t)

        This routine computes the time-independent terms Lr (r×r) and cref (r,).
        The boundary term br(t) must be computed at each time step via
        `reduced_diffusion_boundary`.

        Args:
            qref, Phi: ROM data.
            re:        Reynolds number.

        Returns:
            (Lr, cref):
              Lr   — (r, r) matrix (C-contiguous).
              cref — (r,) constant vector.
        """
        qref=np.ascontiguousarray(qref,dtype=np.float64); Phi=np.asfortranarray(Phi,dtype=np.float64)
        r=Phi.shape[1]
        Lr=np.empty((r,r),dtype=np.float64,order='F'); cref=np.empty(r,dtype=np.float64)
        self.lib.burgers_reduced_diffusion_setup(nx,ny,re,_dptr(qref),_dptr(Phi),r,_dptr(Lr),_dptr(cref))
        return np.array(Lr,copy=True,order='C'), cref

    def reduced_diffusion_boundary(self,nx,ny,t,re,delta,Phi):
        """Compute the time-dependent boundary forcing term br(t) for the ROM.

        This vector accounts for the Dirichlet boundary conditions when
        projecting the diffusion operator, yielding a time-varying contribution
        that must be added to the ROM RHS at each step.

        Returns:
            (r,) boundary forcing vector br.
        """
        Phi=np.asfortranarray(Phi,dtype=np.float64); r=Phi.shape[1]; br=np.empty(r,dtype=np.float64)
        self.lib.burgers_reduced_diffusion_boundary(nx,ny,t,re,delta,_dptr(Phi),r,_dptr(br))
        return br

class PeriodicBurgersFortran:
    """ctypes binding for the periodic low-viscosity Burgers stress test.

    Wraps Fortran subroutines with the `pburgers_` prefix.  The API is
    analogous to BurgersFortran but adapted for periodic BC:

      - No boundary ghost nodes: nstate = 2*nx*ny.
      - Parameterised by ν (viscosity) and phase (initial-condition shift)
        instead of Re and δ.
      - The convection operator uses pseudo-spectral or high-order FD
        with periodic wrap-around handled implicitly.
      - reduced_diffusion_boundary is absent (no boundary forcing needed
        for periodic BC).

    Data layout: same interleaved [u_1…u_{ncell}, v_1…v_{ncell}] format.
    """
    def __init__(self, libpath: str | Path = _LIB):
        self.lib = ct.CDLL(str(libpath))
        self._set_signatures()

    def _set_signatures(self):
        """Declare argument types for all pburgers_* Fortran subroutines."""
        L=self.lib
        L.pburgers_initial_state.argtypes=[c_int,c_int,c_double,PDouble]
        L.pburgers_rhs.argtypes=[c_int,c_int,c_double,PDouble,PDouble]
        L.pburgers_nonlinear.argtypes=[c_int,c_int,PDouble,PDouble]
        L.pburgers_residual.argtypes=[c_int,c_int,c_double,c_double,PDouble,PDouble,PDouble]
        L.pburgers_solve.argtypes=[c_int,c_int,c_int,c_double,c_double,c_double,c_int,PDouble,PDouble,c_int,PInt,
                                   c_double,c_int,c_double,c_int,PInt]
        L.pburgers_newton_residual_snapshots.argtypes=[c_int,c_int,c_double,c_double,PDouble,PDouble,c_int,PInt,
                                                        c_double,c_int,c_double,c_int,PInt]
        L.pburgers_sample_nonlinear_reduced.argtypes=[c_int,c_int,PDouble,PDouble,c_int,PDouble,c_int,PInt,PDouble]
        L.pburgers_sample_residual_reduced.argtypes=[c_int,c_int,c_double,c_double,PDouble,PDouble,c_int,PDouble,PDouble,c_int,PInt,PDouble]
        L.pburgers_sample_jacobian_basis.argtypes=[c_int,c_int,c_double,c_double,PDouble,PDouble,c_int,PDouble,c_int,PInt,PDouble]
        L.pburgers_reduced_diffusion_setup.argtypes=[c_int,c_int,c_double,PDouble,PDouble,c_int,PDouble,PDouble]
        for name in ['pburgers_initial_state','pburgers_rhs','pburgers_nonlinear','pburgers_residual','pburgers_solve',
                     'pburgers_newton_residual_snapshots','pburgers_sample_nonlinear_reduced',
                     'pburgers_sample_residual_reduced','pburgers_sample_jacobian_basis','pburgers_reduced_diffusion_setup']:
            getattr(L,name).restype=None

    @staticmethod
    def nstate(nx:int,ny:int)->int:
        """Full state dimension = 2 * nx * ny (all grid points, periodic)."""
        return 2*nx*ny

    def initial_state(self,nx,ny,phase=0.0):
        """Generate the periodic initial condition for a given phase shift."""
        q=np.empty(self.nstate(nx,ny),dtype=np.float64)
        self.lib.pburgers_initial_state(nx,ny,phase,_dptr(q)); return q

    def rhs(self,nx,ny,nu,q):
        """Full RHS f(q) of the periodic Burgers PDE."""
        q=np.ascontiguousarray(q,dtype=np.float64); out=np.empty_like(q)
        self.lib.pburgers_rhs(nx,ny,nu,_dptr(q),_dptr(out)); return out

    def nonlinear(self,nx,ny,q):
        """Nonlinear convection term N(q) for the periodic case (no t,Re dependence)."""
        q=np.ascontiguousarray(q,dtype=np.float64); out=np.empty_like(q)
        self.lib.pburgers_nonlinear(nx,ny,_dptr(q),_dptr(out)); return out

    def residual(self,nx,ny,dt,nu,qnew,qold):
        """Backward-Euler residual for periodic BC."""
        qnew=np.ascontiguousarray(qnew,dtype=np.float64); qold=np.ascontiguousarray(qold,dtype=np.float64); out=np.empty_like(qnew)
        self.lib.pburgers_residual(nx,ny,dt,nu,_dptr(qnew),_dptr(qold),_dptr(out)); return out

    def solve(self,nx,ny,nsteps,dt,nu,phase=0.0,stride=1,newton_tol=1e-10,newton_max=20,lin_tol=1e-9,lin_max=400):
        """Run the periodic FOM time-stepper.

        Args:
            nu, phase: Viscosity and initial-condition phase shift.
            Other args: Same as BurgersFortran.solve().

        Returns:
            (Q, times):  state trajectory and snapshot times.
        """
        n=self.nstate(nx,ny); maxsnaps=nsteps//stride+3
        snaps=np.empty((n,maxsnaps),dtype=np.float64,order='F'); times=np.empty(maxsnaps,dtype=np.float64)
        ns=c_int(0); status=c_int(0)
        self.lib.pburgers_solve(nx,ny,nsteps,dt,nu,phase,stride,_dptr(snaps),_dptr(times),maxsnaps,ct.byref(ns),
                                newton_tol,newton_max,lin_tol,lin_max,ct.byref(status))
        if status.value!=0: raise RuntimeError(f'Periodic Fortran FOM failed at step/status={status.value}')
        return np.array(snaps[:,:ns.value],copy=True,order='F'),times[:ns.value].copy()

    def newton_residual_snapshots(self,nx,ny,dt,nu,qold,maxres=10,newton_tol=1e-10,newton_max=20,lin_tol=1e-9,lin_max=400):
        """Collect Newton residual vectors during one periodic FOM time step."""
        qold=np.ascontiguousarray(qold,dtype=np.float64); n=self.nstate(nx,ny)
        R=np.empty((n,maxres),dtype=np.float64,order='F'); nr=c_int(0); status=c_int(0)
        self.lib.pburgers_newton_residual_snapshots(nx,ny,dt,nu,_dptr(qold),_dptr(R),maxres,ct.byref(nr),
                                                     newton_tol,newton_max,lin_tol,lin_max,ct.byref(status))
        if status.value!=0: raise RuntimeError(f'Periodic Newton residual capture failed status={status.value}')
        return np.array(R[:,:nr.value],copy=True,order='F')

    def sample_nonlinear_reduced(self,nx,ny,qref,Phi,a,eqids):
        """Evaluate periodic nonlinear term at selected equation indices."""
        qref=np.ascontiguousarray(qref,dtype=np.float64); Phi=np.asfortranarray(Phi,dtype=np.float64); a=np.ascontiguousarray(a,dtype=np.float64)
        ids=np.ascontiguousarray(eqids,dtype=np.int32); out=np.empty(ids.size,dtype=np.float64)
        self.lib.pburgers_sample_nonlinear_reduced(nx,ny,_dptr(qref),_dptr(Phi),Phi.shape[1],_dptr(a),ids.size,_iptr(ids),_dptr(out)); return out

    def sample_residual_reduced(self,nx,ny,dt,nu,qref,Phi,anew,aold,eqids):
        """Evaluate periodic backward-Euler residual at selected equations."""
        qref=np.ascontiguousarray(qref,dtype=np.float64); Phi=np.asfortranarray(Phi,dtype=np.float64)
        anew=np.ascontiguousarray(anew,dtype=np.float64); aold=np.ascontiguousarray(aold,dtype=np.float64)
        ids=np.ascontiguousarray(eqids,dtype=np.int32); out=np.empty(ids.size,dtype=np.float64)
        self.lib.pburgers_sample_residual_reduced(nx,ny,dt,nu,_dptr(qref),_dptr(Phi),Phi.shape[1],_dptr(anew),_dptr(aold),ids.size,_iptr(ids),_dptr(out)); return out

    def sample_jacobian_basis(self,nx,ny,dt,nu,qref,Phi,a,eqids):
        """Compute reduced Jacobian at sampled equations (periodic)."""
        qref=np.ascontiguousarray(qref,dtype=np.float64); Phi=np.asfortranarray(Phi,dtype=np.float64); a=np.ascontiguousarray(a,dtype=np.float64)
        ids=np.ascontiguousarray(eqids,dtype=np.int32); J=np.empty((ids.size,Phi.shape[1]),dtype=np.float64,order='F')
        self.lib.pburgers_sample_jacobian_basis(nx,ny,dt,nu,_dptr(qref),_dptr(Phi),Phi.shape[1],_dptr(a),ids.size,_iptr(ids),_dptr(J)); return np.array(J,copy=True,order='F')

    def reduced_diffusion_setup(self,nx,ny,nu,qref,Phi):
        """Precompute the reduced diffusion operator for the periodic case.

        No boundary forcing term is needed (periodic BC), so only
        Lr and cref are returned.

        Returns:
            (Lr, cref): (r×r) C-contiguous matrix and (r,) vector.
        """
        qref=np.ascontiguousarray(qref,dtype=np.float64); Phi=np.asfortranarray(Phi,dtype=np.float64); r=Phi.shape[1]
        Lr=np.empty((r,r),dtype=np.float64,order='F'); cref=np.empty(r,dtype=np.float64)
        self.lib.pburgers_reduced_diffusion_setup(nx,ny,nu,_dptr(qref),_dptr(Phi),r,_dptr(Lr),_dptr(cref))
        return np.array(Lr,copy=True,order='C'),cref
