from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from scipy.optimize import root, nnls
from scipy.linalg import qr

from .bindings import BurgersFortran


def pod_basis(X: np.ndarray, r: int):
    U, s, VT = np.linalg.svd(X, full_matrices=False)
    return U[:, :r], s


def relative_trajectory_error(Qrom: np.ndarray, Qfom: np.ndarray) -> float:
    return float(np.linalg.norm(Qrom-Qfom) / np.linalg.norm(Qfom))


def deim_indices(U: np.ndarray) -> np.ndarray:
    """Classical DEIM greedy interpolation indices for columns of U."""
    n, m = U.shape
    p = [int(np.argmax(np.abs(U[:, 0])))]
    for ell in range(1, m):
        Up = U[np.asarray(p), :ell]
        rhs = U[np.asarray(p), ell]
        c = np.linalg.solve(Up, rhs)
        res = U[:, ell] - U[:, :ell] @ c
        p.append(int(np.argmax(np.abs(res))))
    return np.asarray(p, dtype=np.int32)


def gnat_sample_indices(PhiR: np.ndarray, m: int) -> np.ndarray:
    """QR-pivoted gappy-POD samples, then leverage-score oversampling."""
    rR = PhiR.shape[1]
    if m < rR:
        raise ValueError("GNAT needs at least as many samples as residual modes")
    _, _, piv = qr(PhiR.T, mode='economic', pivoting=True)
    first = list(map(int, piv[:rR]))
    if m > rR:
        leverage = np.sum(PhiR**2, axis=1)
        remaining = [i for i in np.argsort(leverage)[::-1] if i not in set(first)]
        first.extend(map(int, remaining[:m-rR]))
    return np.asarray(first[:m], dtype=np.int32)


def ecsw_greedy(A: np.ndarray, b: np.ndarray, max_cells: int, tol: float = 1e-6):
    """
    Sparse non-negative mesh-sampling/weighting training.

    A[:,e] is the stacked reduced contribution of physical cell e over all
    training snapshots; b is the exact stacked reduced nonlinear vector.
    """
    active: list[int] = []
    weights = np.zeros(A.shape[1])
    residual = b.copy()
    bnorm = max(np.linalg.norm(b), 1e-30)
    available = np.ones(A.shape[1], dtype=bool)
    for _ in range(max_cells):
        corr = A.T @ residual
        corr[~available] = -np.inf
        j = int(np.argmax(corr))
        if not np.isfinite(corr[j]):
            break
        active.append(j)
        available[j] = False
        w, _ = nnls(A[:, active], b)
        residual = b - A[:, active] @ w
        if np.linalg.norm(residual)/bnorm <= tol:
            break
    if active:
        active_arr=np.asarray(active,dtype=np.int32)
        w=np.asarray(w,dtype=float)
        keep=w > 1e-12*max(1.0,float(np.max(w)))
        active_arr=active_arr[keep]; w=w[keep]
        residual=b-A[:,active_arr]@w if active_arr.size else b.copy()
        return active_arr,w,np.linalg.norm(residual)/bnorm
    return np.empty(0,dtype=np.int32),np.empty(0),1.0


@dataclass
class ReducedModelData:
    nx: int
    ny: int
    dt: float
    delta: float
    qref: np.ndarray
    Phi: np.ndarray

    @property
    def r(self): return self.Phi.shape[1]
    @property
    def nstate(self): return self.Phi.shape[0]
    @property
    def nint(self): return (self.nx-2)*(self.ny-2)


class ROMSolvers:
    def __init__(self, bf: BurgersFortran, data: ReducedModelData):
        self.bf = bf
        self.d = data

    def initial_coordinates(self, re: float):
        q0 = self.bf.exact_state(self.d.nx, self.d.ny, 0.0, re, self.d.delta)
        return self.d.Phi.T @ (q0-self.d.qref)

    def reconstruct(self, A: np.ndarray):
        return self.d.qref[:,None] + self.d.Phi @ A

    def galerkin(self, re: float, nsteps: int, tol=1e-10):
        d=self.d; bf=self.bf; Phi=d.Phi
        A=np.empty((d.r,nsteps+1)); A[:,0]=self.initial_coordinates(re)
        t0=time.perf_counter()
        for n in range(1,nsteps+1):
            tn=n*d.dt; aold=A[:,n-1]
            def rr(a):
                q=d.qref+Phi@a
                return a-aold-d.dt*(Phi.T@bf.rhs(d.nx,d.ny,tn,re,d.delta,q))
            sol=root(rr,aold,method='hybr',options={'xtol':tol})
            if not sol.success and np.linalg.norm(rr(sol.x))>1e-8:
                raise RuntimeError(f'Galerkin solve failed at step {n}: {sol.message}')
            A[:,n]=sol.x
        elapsed=time.perf_counter()-t0
        return A, elapsed

    def deim(self, re: float, nsteps: int, Unl: np.ndarray, p: np.ndarray, tol=1e-10):
        d=self.d; bf=self.bf; Phi=d.Phi
        m=len(p); Um=Unl[:,:m]
        interp=Um[p,:]
        B=(Phi.T@Um)@np.linalg.inv(interp)
        Lr,cref=bf.reduced_diffusion_setup(d.nx,d.ny,re,d.qref,Phi)
        A=np.empty((d.r,nsteps+1)); A[:,0]=self.initial_coordinates(re)
        t0=time.perf_counter()
        for n in range(1,nsteps+1):
            tn=n*d.dt; aold=A[:,n-1]
            br=bf.reduced_diffusion_boundary(d.nx,d.ny,tn,re,d.delta,Phi)
            def rr(a):
                ns=bf.sample_nonlinear_reduced(d.nx,d.ny,tn,re,d.delta,d.qref,Phi,a,p)
                rhsr=cref+Lr@a+br+B@ns
                return a-aold-d.dt*rhsr
            sol=root(rr,aold,method='hybr',options={'xtol':tol})
            if not sol.success and np.linalg.norm(rr(sol.x))>1e-8:
                raise RuntimeError(f'DEIM solve failed at step {n}: {sol.message}')
            A[:,n]=sol.x
        return A, time.perf_counter()-t0

    def ecsw(self, re: float, nsteps: int, cells: np.ndarray, weights: np.ndarray, tol=1e-10):
        d=self.d; bf=self.bf; Phi=d.Phi; nint=d.nint
        cells=np.asarray(cells,dtype=np.int32); weights=np.asarray(weights)
        ids=np.concatenate([cells,nint+cells]).astype(np.int32)
        Vu=Phi[cells,:]; Vv=Phi[nint+cells,:]
        Lr,cref=bf.reduced_diffusion_setup(d.nx,d.ny,re,d.qref,Phi)
        A=np.empty((d.r,nsteps+1)); A[:,0]=self.initial_coordinates(re)
        t0=time.perf_counter()
        for n in range(1,nsteps+1):
            tn=n*d.dt; aold=A[:,n-1]
            br=bf.reduced_diffusion_boundary(d.nx,d.ny,tn,re,d.delta,Phi)
            def rr(a):
                vals=bf.sample_nonlinear_reduced(d.nx,d.ny,tn,re,d.delta,d.qref,Phi,a,ids)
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
        d=self.d; bf=self.bf; Phi=d.Phi
        Pmat=PhiR[sample_ids,:]
        Pinv=np.linalg.pinv(Pmat)
        A=np.empty((d.r,nsteps+1)); A[:,0]=self.initial_coordinates(re)
        total_its=0; t0=time.perf_counter()
        for n in range(1,nsteps+1):
            tn=n*d.dt; aold=A[:,n-1]; a=aold.copy()
            for it in range(gn_max):
                rs=bf.sample_residual_reduced(d.nx,d.ny,d.dt,tn,re,d.delta,d.qref,Phi,a,aold,sample_ids)
                y=Pinv@rs
                Js=bf.sample_jacobian_basis(d.nx,d.ny,d.dt,tn,re,d.delta,d.qref,Phi,a,sample_ids)
                Jg=Pinv@Js
                grad=Jg.T@y
                # LSPG/GNAT minimizes a generally nonzero residual; convergence is stationarity,
                # not ||R|| -> 0. Also stop when the Gauss-Newton step is negligible.
                if np.linalg.norm(grad) <= gn_tol*(1.0+np.linalg.norm(y)):
                    break
                da=np.linalg.lstsq(Jg,-y,rcond=None)[0]
                if np.linalg.norm(da) <= gn_tol*(1.0+np.linalg.norm(a)):
                    break
                f0=np.linalg.norm(y)
                lam=1.0
                accepted=False
                for _ in range(10):
                    atr=a+lam*da
                    rt=bf.sample_residual_reduced(d.nx,d.ny,d.dt,tn,re,d.delta,d.qref,Phi,atr,aold,sample_ids)
                    if np.linalg.norm(Pinv@rt) < f0:
                        a=atr; accepted=True; break
                    lam*=0.5
                if not accepted:
                    a=a+0.1*da
            total_its += it+1
            A[:,n]=a
        return A, time.perf_counter()-t0, total_its
