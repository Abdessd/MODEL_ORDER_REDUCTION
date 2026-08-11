"""
Reduced-order model solvers for the periodic 2D Burgers equation.

This module is the periodic counterpart of ``rom.py``.  Instead of Dirichlet
boundary conditions it addresses the periodic domain [0, 2π]² with a
low-viscosity (ν ≈ 0.01) stress-test setup.  The velocity field u(x,y),
v(x,y) is stored at all nx×ny grid points (including the periodic wrap-around
rows/columns, handled implicitly by the Fortran backend).

The ROM framework is identical to the Dirichlet case:
  q(t) ≈ q_ref + Φ a(t),   q ∈ ℝ^{2·ncell},   ncell = nx·ny

Supported ROM solves:
  - POD-Galerkin       (no hyper-reduction)
  - LSPG               (least-squares Petrov-Galerkin, full residual—no mask)
  - DEIM               (interpolation-based hyper-reduction)
  - ECSW               (quadrature-based hyper-reduction)
  - GNAT               (LSPG with gappy-POD sampling)
"""

from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from scipy.optimize import root
from .bindings import PeriodicBurgersFortran

@dataclass
class PeriodicROMData:
    """Precomputed data container for the periodic ROM.

    Attributes:
        nx, ny: Grid dimensions (number of points in each direction).
        dt:      Time-step size.
        qref:    Reference state, shape (nstate,).
        Phi:     POD basis matrix, shape (nstate, r).
    """
    nx:int; ny:int; dt:float; qref:np.ndarray; Phi:np.ndarray
    @property
    def r(self):
        """Number of POD modes (reduced dimension)."""
        return self.Phi.shape[1]
    @property
    def nstate(self):
        """Total state dimension = 2·nx·ny (u + v on every grid point)."""
        return self.Phi.shape[0]
    @property
    def ncell(self):
        """Number of grid cells (per component) = nx·ny."""
        return self.nx*self.ny

class PeriodicROMSolvers:
    """Online ROM solvers for the periodic 2D Burgers equation.

    Provides: Galerkin, LSPG, DEIM, ECSW, GNAT.
    All methods use implicit backward-Euler time stepping.
    """
    def __init__(self,bf:PeriodicBurgersFortran,data:PeriodicROMData):
        """
        Args:
            bf:   Fortran bindings for the periodic Burgers operators.
            data: ROM data (grid, POD basis, reference state).
        """
        self.bf=bf; self.d=data

    def initial_coordinates(self,phase):
        """Project the initial condition (parametrised by phase) to reduced space.

        a0 = Φ^T (q0(phase) - q_ref).
        """
        return self.d.Phi.T@(self.bf.initial_state(self.d.nx,self.d.ny,phase)-self.d.qref)

    def reconstruct(self,A):
        """Reconstruct full-order states: Q = q_ref + Φ·A."""
        return self.d.qref[:,None]+self.d.Phi@A

    def galerkin(self,nu,phase,nsteps,tol=1e-10):
        """POD-Galerkin ROM: solve Φ^T R(a) = 0 with scipy's HYBRD root finder.

        Args:
            nu:      Viscosity parameter.
            phase:   Initial-condition phase shift.
            nsteps:  Number of time steps.
            tol:     Root-finding tolerance.

        Returns:
            (A, elapsed): reduced-coordinate trajectory and wall-clock time.
        """
        d=self.d; Phi=d.Phi; A=np.empty((d.r,nsteps+1)); A[:,0]=self.initial_coordinates(phase); t0=time.perf_counter()
        for n in range(1,nsteps+1):
            aold=A[:,n-1]
            # ROM residual: r(a) = a - aold - Δt·Φ^T f(q_ref + Φ a).
            def rr(a): return a-aold-d.dt*(Phi.T@self.bf.rhs(d.nx,d.ny,nu,d.qref+Phi@a))
            sol=root(rr,aold,method='hybr',options={'xtol':tol})
            if (not sol.success) and np.linalg.norm(rr(sol.x))>1e-8: raise RuntimeError(f'periodic Galerkin failed step {n}: {sol.message}')
            A[:,n]=sol.x
        return A,time.perf_counter()-t0

    def lspg(self,nu,phase,nsteps,gn_tol=1e-9,gn_max=15):
        """LSPG (Least-Squares Petrov-Galerkin) ROM with *full* residual.

        Minimises ‖R(q_ref + Φ a, q_old)‖ via Gauss-Newton.  No hyper-reduction
        mask is used (ids = all equations), so this benchmarks the LSPG
        formulation itself against POD-Galerkin.

        The objective at each time step:

            min_a ½ ‖R(q_ref + Φ a, q_old)‖²,

        solved by GN iterations with backtracking line search.

        Args:
            nu:      Viscosity.
            phase:   Initial-condition phase.
            nsteps:  Number of time steps.
            gn_tol:  Gauss-Newton convergence tolerance (gradient/step norms).
            gn_max:  Max GN iterations per time step.

        Returns:
            (A, elapsed, total_its):  reduced-coordinate trajectory,
            wall-clock time, total GN iterations.
        """
        d=self.d
        # Sample *all* equations (no hyper-reduction mask).
        ids=np.arange(d.nstate,dtype=np.int32); A=np.empty((d.r,nsteps+1)); A[:,0]=self.initial_coordinates(phase)
        total=0; t0=time.perf_counter()
        for n in range(1,nsteps+1):
            aold=A[:,n-1]; a=aold.copy()
            for it in range(gn_max):
                r=self.bf.sample_residual_reduced(d.nx,d.ny,d.dt,nu,d.qref,d.Phi,a,aold,ids)
                J=self.bf.sample_jacobian_basis(d.nx,d.ny,d.dt,nu,d.qref,d.Phi,a,ids)
                grad=J.T@r
                # Stationarity check: ‖J^T r‖ ≈ 0.
                if np.linalg.norm(grad)<=gn_tol*(1+np.linalg.norm(r)): break
                da=np.linalg.lstsq(J,-r,rcond=None)[0]
                if np.linalg.norm(da)<=gn_tol*(1+np.linalg.norm(a)): break
                f0=np.linalg.norm(r); lam=1.0
                for _ in range(10):
                    at=a+lam*da; rt=self.bf.sample_residual_reduced(d.nx,d.ny,d.dt,nu,d.qref,d.Phi,at,aold,ids)
                    if np.linalg.norm(rt)<f0: a=at; break
                    lam*=0.5
                else: a=a+0.1*da  # fallback: small step
            total+=it+1; A[:,n]=a
        return A,time.perf_counter()-t0,total

    def deim(self,nu,phase,nsteps,Unl,p,tol=1e-10):
        """DEIM hyper-reduced Galerkin ROM for the periodic case.

        Identical formulation to the Dirichlet DEIM solver (see rom.py).
        The nonlinear term is interpolated at m = len(p) points using
        the interpolation operator B = Φ^T U_m (P^T U_m)^{-1}.

        Args:
            nu:      Viscosity.
            phase:   Initial-condition phase.
            nsteps:  Number of time steps.
            Unl:     Nonlinear POD basis (nstate, *).
            p:       DEIM interpolation indices (length m).
            tol:     Root-finding tolerance.

        Returns:
            (A, elapsed): reduced-coordinate trajectory and wall-clock time.
        """
        d=self.d; m=len(p); Um=Unl[:,:m]
        # DEIM projection operator for the periodic case.
        B=(d.Phi.T@Um)@np.linalg.inv(Um[p,:])
        Lr,cref=self.bf.reduced_diffusion_setup(d.nx,d.ny,nu,d.qref,d.Phi)
        A=np.empty((d.r,nsteps+1)); A[:,0]=self.initial_coordinates(phase); t0=time.perf_counter()
        for n in range(1,nsteps+1):
            aold=A[:,n-1]
            def rr(a):
                ns=self.bf.sample_nonlinear_reduced(d.nx,d.ny,d.qref,d.Phi,a,p)
                return a-aold-d.dt*(cref+Lr@a+B@ns)
            sol=root(rr,aold,method='hybr',options={'xtol':tol})
            if (not sol.success) and np.linalg.norm(rr(sol.x))>1e-8: raise RuntimeError(f'periodic DEIM failed step {n}')
            A[:,n]=sol.x
        return A,time.perf_counter()-t0

    def ecsw(self,nu,phase,nsteps,cells,weights,tol=1e-10):
        """ECSW hyper-reduced Galerkin ROM for the periodic case.

        Same weighted-sum approximation as the Dirichlet solver.
        The state layout is [u_1…u_{ncell}, v_1…v_{ncell}].

        Args:
            nu:      Viscosity.
            phase:   Initial-condition phase.
            nsteps:  Number of time steps.
            cells:   Selected cell indices (length K).
            weights: ECSW weights (length K).
            tol:     Root-finding tolerance.

        Returns:
            (A, elapsed): reduced-coordinate trajectory and wall-clock time.
        """
        d=self.d; cells=np.asarray(cells,dtype=np.int32); weights=np.asarray(weights)
        # Combine u and v cell selections (v offset by ncell).
        ids=np.concatenate([cells,d.ncell+cells]).astype(np.int32)
        Vu=d.Phi[cells,:]; Vv=d.Phi[d.ncell+cells,:]
        Lr,cref=self.bf.reduced_diffusion_setup(d.nx,d.ny,nu,d.qref,d.Phi)
        A=np.empty((d.r,nsteps+1)); A[:,0]=self.initial_coordinates(phase); t0=time.perf_counter()
        for n in range(1,nsteps+1):
            aold=A[:,n-1]
            def rr(a):
                vals=self.bf.sample_nonlinear_reduced(d.nx,d.ny,d.qref,d.Phi,a,ids)
                nl=Vu.T@(weights*vals[:len(cells)])+Vv.T@(weights*vals[len(cells):])
                return a-aold-d.dt*(cref+Lr@a+nl)
            sol=root(rr,aold,method='hybr',options={'xtol':tol})
            if (not sol.success) and np.linalg.norm(rr(sol.x))>1e-8: raise RuntimeError(f'periodic ECSW failed step {n}')
            A[:,n]=sol.x
        return A,time.perf_counter()-t0

    def gnat(self,nu,phase,nsteps,PhiR,ids,gn_tol=1e-9,gn_max=15):
        """GNAT (gappy-POD LSPG) for the periodic case.

        Minimises ‖(P^T Φ_R)^+ P^T R‖ with Gauss-Newton iterations.
        See the Dirichlet GNAT solver (rom.py) for the full formulation.

        Args:
            nu:      Viscosity.
            phase:   Initial-condition phase.
            nsteps:  Number of time steps.
            PhiR:    Residual POD basis (nstate, r_R).
            ids:     Sample equation indices (length m ≥ r_R).
            gn_tol:  GN tolerance.
            gn_max:  Max GN iterations per step.

        Returns:
            (A, elapsed, total_its): reduced-coordinate trajectory,
            wall-clock time, total GN iterations.
        """
        d=self.d; Pinv=np.linalg.pinv(PhiR[ids,:]); A=np.empty((d.r,nsteps+1)); A[:,0]=self.initial_coordinates(phase); total=0; t0=time.perf_counter()
        for n in range(1,nsteps+1):
            aold=A[:,n-1]; a=aold.copy()
            for it in range(gn_max):
                rs=self.bf.sample_residual_reduced(d.nx,d.ny,d.dt,nu,d.qref,d.Phi,a,aold,ids); y=Pinv@rs
                Js=self.bf.sample_jacobian_basis(d.nx,d.ny,d.dt,nu,d.qref,d.Phi,a,ids); Jg=Pinv@Js; grad=Jg.T@y
                if np.linalg.norm(grad)<=gn_tol*(1+np.linalg.norm(y)): break
                da=np.linalg.lstsq(Jg,-y,rcond=None)[0]
                if np.linalg.norm(da)<=gn_tol*(1+np.linalg.norm(a)): break
                f0=np.linalg.norm(y); lam=1.0
                for _ in range(10):
                    at=a+lam*da; yt=Pinv@self.bf.sample_residual_reduced(d.nx,d.ny,d.dt,nu,d.qref,d.Phi,at,aold,ids)
                    if np.linalg.norm(yt)<f0: a=at; break
                    lam*=0.5
                else: a=a+0.1*da
            total+=it+1; A[:,n]=a
        return A,time.perf_counter()-t0,total
