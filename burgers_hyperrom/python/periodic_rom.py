from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from scipy.optimize import root
from .bindings import PeriodicBurgersFortran

@dataclass
class PeriodicROMData:
    nx:int; ny:int; dt:float; qref:np.ndarray; Phi:np.ndarray
    @property
    def r(self): return self.Phi.shape[1]
    @property
    def nstate(self): return self.Phi.shape[0]
    @property
    def ncell(self): return self.nx*self.ny

class PeriodicROMSolvers:
    def __init__(self,bf:PeriodicBurgersFortran,data:PeriodicROMData): self.bf=bf; self.d=data
    def initial_coordinates(self,phase): return self.d.Phi.T@(self.bf.initial_state(self.d.nx,self.d.ny,phase)-self.d.qref)
    def reconstruct(self,A): return self.d.qref[:,None]+self.d.Phi@A

    def galerkin(self,nu,phase,nsteps,tol=1e-10):
        d=self.d; Phi=d.Phi; A=np.empty((d.r,nsteps+1)); A[:,0]=self.initial_coordinates(phase); t0=time.perf_counter()
        for n in range(1,nsteps+1):
            aold=A[:,n-1]
            def rr(a): return a-aold-d.dt*(Phi.T@self.bf.rhs(d.nx,d.ny,nu,d.qref+Phi@a))
            sol=root(rr,aold,method='hybr',options={'xtol':tol})
            if (not sol.success) and np.linalg.norm(rr(sol.x))>1e-8: raise RuntimeError(f'periodic Galerkin failed step {n}: {sol.message}')
            A[:,n]=sol.x
        return A,time.perf_counter()-t0

    def lspg(self,nu,phase,nsteps,gn_tol=1e-9,gn_max=15):
        d=self.d; ids=np.arange(d.nstate,dtype=np.int32); A=np.empty((d.r,nsteps+1)); A[:,0]=self.initial_coordinates(phase)
        total=0; t0=time.perf_counter()
        for n in range(1,nsteps+1):
            aold=A[:,n-1]; a=aold.copy()
            for it in range(gn_max):
                r=self.bf.sample_residual_reduced(d.nx,d.ny,d.dt,nu,d.qref,d.Phi,a,aold,ids)
                J=self.bf.sample_jacobian_basis(d.nx,d.ny,d.dt,nu,d.qref,d.Phi,a,ids)
                grad=J.T@r
                if np.linalg.norm(grad)<=gn_tol*(1+np.linalg.norm(r)): break
                da=np.linalg.lstsq(J,-r,rcond=None)[0]
                if np.linalg.norm(da)<=gn_tol*(1+np.linalg.norm(a)): break
                f0=np.linalg.norm(r); lam=1.0
                for _ in range(10):
                    at=a+lam*da; rt=self.bf.sample_residual_reduced(d.nx,d.ny,d.dt,nu,d.qref,d.Phi,at,aold,ids)
                    if np.linalg.norm(rt)<f0: a=at; break
                    lam*=0.5
                else: a=a+0.1*da
            total+=it+1; A[:,n]=a
        return A,time.perf_counter()-t0,total

    def deim(self,nu,phase,nsteps,Unl,p,tol=1e-10):
        d=self.d; m=len(p); Um=Unl[:,:m]; B=(d.Phi.T@Um)@np.linalg.inv(Um[p,:]); Lr,cref=self.bf.reduced_diffusion_setup(d.nx,d.ny,nu,d.qref,d.Phi)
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
        d=self.d; cells=np.asarray(cells,dtype=np.int32); weights=np.asarray(weights); ids=np.concatenate([cells,d.ncell+cells]).astype(np.int32)
        Vu=d.Phi[cells,:]; Vv=d.Phi[d.ncell+cells,:]; Lr,cref=self.bf.reduced_diffusion_setup(d.nx,d.ny,nu,d.qref,d.Phi)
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
