from __future__ import annotations
import ctypes as ct
from pathlib import Path
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_LIB = _ROOT / 'libburgers.so'

c_int = ct.c_int
c_double = ct.c_double
PDouble = ct.POINTER(c_double)
PInt = ct.POINTER(c_int)


def _dptr(a: np.ndarray) -> PDouble:
    return a.ctypes.data_as(PDouble)


def _iptr(a: np.ndarray) -> PInt:
    return a.ctypes.data_as(PInt)


class BurgersFortran:
    def __init__(self, libpath: str | Path = _LIB):
        self.lib = ct.CDLL(str(libpath))
        self._set_signatures()

    def _set_signatures(self):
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
        return 2*(nx-2)*(ny-2)

    def exact_state(self,nx,ny,t,re,delta=0.0):
        q=np.empty(self.nstate(nx,ny),dtype=np.float64)
        self.lib.burgers_exact_state(nx,ny,t,re,delta,_dptr(q))
        return q

    def rhs(self,nx,ny,t,re,delta,q):
        q=np.ascontiguousarray(q,dtype=np.float64)
        out=np.empty_like(q)
        self.lib.burgers_rhs(nx,ny,t,re,delta,_dptr(q),_dptr(out))
        return out

    def nonlinear(self,nx,ny,t,re,delta,q):
        q=np.ascontiguousarray(q,dtype=np.float64)
        out=np.empty_like(q)
        self.lib.burgers_nonlinear(nx,ny,t,re,delta,_dptr(q),_dptr(out))
        return out

    def residual(self,nx,ny,dt,tnew,re,delta,qnew,qold):
        qnew=np.ascontiguousarray(qnew,dtype=np.float64); qold=np.ascontiguousarray(qold,dtype=np.float64)
        out=np.empty_like(qnew)
        self.lib.burgers_residual(nx,ny,dt,tnew,re,delta,_dptr(qnew),_dptr(qold),_dptr(out))
        return out

    def solve(self,nx,ny,nsteps,dt,re,delta=0.0,stride=1,newton_tol=1e-10,newton_max=15,lin_tol=1e-8,lin_max=300):
        n=self.nstate(nx,ny)
        maxsnaps=nsteps//stride+3
        snaps=np.empty((n,maxsnaps),dtype=np.float64,order='F')
        times=np.empty(maxsnaps,dtype=np.float64)
        ns=c_int(0); status=c_int(0)
        self.lib.burgers_solve(nx,ny,nsteps,dt,re,delta,stride,_dptr(snaps),_dptr(times),maxsnaps,ct.byref(ns),
                               newton_tol,newton_max,lin_tol,lin_max,ct.byref(status))
        if status.value != 0:
            raise RuntimeError(f'Fortran FOM failed at status={status.value}')
        return np.array(snaps[:,:ns.value],order='F',copy=True), times[:ns.value].copy()



    def newton_residual_snapshots(self,nx,ny,dt,tnew,re,delta,qold,maxres=12,newton_tol=1e-10,newton_max=15,lin_tol=1e-8,lin_max=300):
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
        qref=np.ascontiguousarray(qref,dtype=np.float64)
        Phi=np.asfortranarray(Phi,dtype=np.float64); a=np.ascontiguousarray(a,dtype=np.float64)
        ids=np.ascontiguousarray(eqids,dtype=np.int32)
        out=np.empty(ids.size,dtype=np.float64)
        self.lib.burgers_sample_nonlinear_reduced(nx,ny,t,re,delta,_dptr(qref),_dptr(Phi),Phi.shape[1],_dptr(a),ids.size,_iptr(ids),_dptr(out))
        return out

    def sample_residual_reduced(self,nx,ny,dt,tnew,re,delta,qref,Phi,anew,aold,eqids):
        qref=np.ascontiguousarray(qref,dtype=np.float64); Phi=np.asfortranarray(Phi,dtype=np.float64)
        anew=np.ascontiguousarray(anew,dtype=np.float64); aold=np.ascontiguousarray(aold,dtype=np.float64)
        ids=np.ascontiguousarray(eqids,dtype=np.int32); out=np.empty(ids.size,dtype=np.float64)
        self.lib.burgers_sample_residual_reduced(nx,ny,dt,tnew,re,delta,_dptr(qref),_dptr(Phi),Phi.shape[1],_dptr(anew),_dptr(aold),ids.size,_iptr(ids),_dptr(out))
        return out

    def sample_jacobian_basis(self,nx,ny,dt,tnew,re,delta,qref,Phi,a,eqids):
        qref=np.ascontiguousarray(qref,dtype=np.float64); Phi=np.asfortranarray(Phi,dtype=np.float64)
        a=np.ascontiguousarray(a,dtype=np.float64); ids=np.ascontiguousarray(eqids,dtype=np.int32)
        J=np.empty((ids.size,Phi.shape[1]),dtype=np.float64,order='F')
        self.lib.burgers_sample_jacobian_basis(nx,ny,dt,tnew,re,delta,_dptr(qref),_dptr(Phi),Phi.shape[1],_dptr(a),ids.size,_iptr(ids),_dptr(J))
        return np.array(J,copy=True,order='F')

    def reduced_diffusion_setup(self,nx,ny,re,qref,Phi):
        qref=np.ascontiguousarray(qref,dtype=np.float64); Phi=np.asfortranarray(Phi,dtype=np.float64)
        r=Phi.shape[1]
        Lr=np.empty((r,r),dtype=np.float64,order='F'); cref=np.empty(r,dtype=np.float64)
        self.lib.burgers_reduced_diffusion_setup(nx,ny,re,_dptr(qref),_dptr(Phi),r,_dptr(Lr),_dptr(cref))
        return np.array(Lr,copy=True,order='C'), cref

    def reduced_diffusion_boundary(self,nx,ny,t,re,delta,Phi):
        Phi=np.asfortranarray(Phi,dtype=np.float64); r=Phi.shape[1]; br=np.empty(r,dtype=np.float64)
        self.lib.burgers_reduced_diffusion_boundary(nx,ny,t,re,delta,_dptr(Phi),r,_dptr(br))
        return br

class PeriodicBurgersFortran:
    """ctypes binding for the periodic low-viscosity Burgers stress test."""
    def __init__(self, libpath: str | Path = _LIB):
        self.lib = ct.CDLL(str(libpath))
        self._set_signatures()

    def _set_signatures(self):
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
    def nstate(nx:int,ny:int)->int: return 2*nx*ny

    def initial_state(self,nx,ny,phase=0.0):
        q=np.empty(self.nstate(nx,ny),dtype=np.float64)
        self.lib.pburgers_initial_state(nx,ny,phase,_dptr(q)); return q

    def rhs(self,nx,ny,nu,q):
        q=np.ascontiguousarray(q,dtype=np.float64); out=np.empty_like(q)
        self.lib.pburgers_rhs(nx,ny,nu,_dptr(q),_dptr(out)); return out

    def nonlinear(self,nx,ny,q):
        q=np.ascontiguousarray(q,dtype=np.float64); out=np.empty_like(q)
        self.lib.pburgers_nonlinear(nx,ny,_dptr(q),_dptr(out)); return out

    def residual(self,nx,ny,dt,nu,qnew,qold):
        qnew=np.ascontiguousarray(qnew,dtype=np.float64); qold=np.ascontiguousarray(qold,dtype=np.float64); out=np.empty_like(qnew)
        self.lib.pburgers_residual(nx,ny,dt,nu,_dptr(qnew),_dptr(qold),_dptr(out)); return out

    def solve(self,nx,ny,nsteps,dt,nu,phase=0.0,stride=1,newton_tol=1e-10,newton_max=20,lin_tol=1e-9,lin_max=400):
        n=self.nstate(nx,ny); maxsnaps=nsteps//stride+3
        snaps=np.empty((n,maxsnaps),dtype=np.float64,order='F'); times=np.empty(maxsnaps,dtype=np.float64)
        ns=c_int(0); status=c_int(0)
        self.lib.pburgers_solve(nx,ny,nsteps,dt,nu,phase,stride,_dptr(snaps),_dptr(times),maxsnaps,ct.byref(ns),
                                newton_tol,newton_max,lin_tol,lin_max,ct.byref(status))
        if status.value!=0: raise RuntimeError(f'Periodic Fortran FOM failed at step/status={status.value}')
        return np.array(snaps[:,:ns.value],copy=True,order='F'),times[:ns.value].copy()

    def newton_residual_snapshots(self,nx,ny,dt,nu,qold,maxres=10,newton_tol=1e-10,newton_max=20,lin_tol=1e-9,lin_max=400):
        qold=np.ascontiguousarray(qold,dtype=np.float64); n=self.nstate(nx,ny)
        R=np.empty((n,maxres),dtype=np.float64,order='F'); nr=c_int(0); status=c_int(0)
        self.lib.pburgers_newton_residual_snapshots(nx,ny,dt,nu,_dptr(qold),_dptr(R),maxres,ct.byref(nr),
                                                     newton_tol,newton_max,lin_tol,lin_max,ct.byref(status))
        if status.value!=0: raise RuntimeError(f'Periodic Newton residual capture failed status={status.value}')
        return np.array(R[:,:nr.value],copy=True,order='F')

    def sample_nonlinear_reduced(self,nx,ny,qref,Phi,a,eqids):
        qref=np.ascontiguousarray(qref,dtype=np.float64); Phi=np.asfortranarray(Phi,dtype=np.float64); a=np.ascontiguousarray(a,dtype=np.float64)
        ids=np.ascontiguousarray(eqids,dtype=np.int32); out=np.empty(ids.size,dtype=np.float64)
        self.lib.pburgers_sample_nonlinear_reduced(nx,ny,_dptr(qref),_dptr(Phi),Phi.shape[1],_dptr(a),ids.size,_iptr(ids),_dptr(out)); return out

    def sample_residual_reduced(self,nx,ny,dt,nu,qref,Phi,anew,aold,eqids):
        qref=np.ascontiguousarray(qref,dtype=np.float64); Phi=np.asfortranarray(Phi,dtype=np.float64)
        anew=np.ascontiguousarray(anew,dtype=np.float64); aold=np.ascontiguousarray(aold,dtype=np.float64)
        ids=np.ascontiguousarray(eqids,dtype=np.int32); out=np.empty(ids.size,dtype=np.float64)
        self.lib.pburgers_sample_residual_reduced(nx,ny,dt,nu,_dptr(qref),_dptr(Phi),Phi.shape[1],_dptr(anew),_dptr(aold),ids.size,_iptr(ids),_dptr(out)); return out

    def sample_jacobian_basis(self,nx,ny,dt,nu,qref,Phi,a,eqids):
        qref=np.ascontiguousarray(qref,dtype=np.float64); Phi=np.asfortranarray(Phi,dtype=np.float64); a=np.ascontiguousarray(a,dtype=np.float64)
        ids=np.ascontiguousarray(eqids,dtype=np.int32); J=np.empty((ids.size,Phi.shape[1]),dtype=np.float64,order='F')
        self.lib.pburgers_sample_jacobian_basis(nx,ny,dt,nu,_dptr(qref),_dptr(Phi),Phi.shape[1],_dptr(a),ids.size,_iptr(ids),_dptr(J)); return np.array(J,copy=True,order='F')

    def reduced_diffusion_setup(self,nx,ny,nu,qref,Phi):
        qref=np.ascontiguousarray(qref,dtype=np.float64); Phi=np.asfortranarray(Phi,dtype=np.float64); r=Phi.shape[1]
        Lr=np.empty((r,r),dtype=np.float64,order='F'); cref=np.empty(r,dtype=np.float64)
        self.lib.pburgers_reduced_diffusion_setup(nx,ny,nu,_dptr(qref),_dptr(Phi),r,_dptr(Lr),_dptr(cref))
        return np.array(Lr,copy=True,order='C'),cref
