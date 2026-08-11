from __future__ import annotations
import numpy as np
from .bindings import BurgersFortran
from .rom import pod_basis, deim_indices, ecsw_greedy, gnat_sample_indices


def collect_fom_training(bf: BurgersFortran, nx, ny, dt, nsteps, re_values, delta=0.0, snapshot_stride=1):
    trajectories=[]; times=None
    for re in re_values:
        Q,t=bf.solve(nx,ny,nsteps,dt,float(re),delta,stride=snapshot_stride)
        trajectories.append(Q)
        if times is None: times=t
    S=np.concatenate(trajectories,axis=1)
    return trajectories, times, S


def train_pod(S: np.ndarray, r: int):
    qref=np.mean(S,axis=1)
    Phi,s=pod_basis(S-qref[:,None],r)
    energy=np.cumsum(s*s)/np.sum(s*s)
    return qref,Phi,s,energy


def collect_nonlinear_snapshots(bf, nx, ny, trajectories, times, re_values, delta=0.0, stride=2):
    cols=[]
    for Q,re in zip(trajectories,re_values):
        for k in range(0,Q.shape[1],stride):
            cols.append(bf.nonlinear(nx,ny,float(times[k]),float(re),delta,Q[:,k]))
    return np.column_stack(cols)


def train_deim(Nsnap: np.ndarray, m: int):
    Unl,s,_=np.linalg.svd(Nsnap,full_matrices=False)
    Um=Unl[:,:m]
    p=deim_indices(Um)
    return Unl,s,p


def train_ecsw(Phi: np.ndarray, Nsnap: np.ndarray, nint: int, max_cells: int, tol=1e-6):
    blocks=[]
    for k in range(Nsnap.shape[1]):
        nl=Nsnap[:,k]
        # G[e,:] is the reduced contribution from physical cell e (u and v equations share one weight).
        G=Phi[:nint,:]*nl[:nint,None] + Phi[nint:,:]*nl[nint:,None]
        blocks.append(G.T)
    A=np.vstack(blocks)
    b=A@np.ones(nint)
    cells,w,rel=ecsw_greedy(A,b,max_cells=max_cells,tol=tol)
    return cells,w,rel


def collect_residual_snapshots(bf, nx, ny, dt, trajectories, times, re_values, delta=0.0, stride=2):
    """Collect *actual* residuals encountered by the Fortran FOM Newton solver."""
    cols=[]
    for Q,re in zip(trajectories,re_values):
        for k in range(1,Q.shape[1],stride):
            qold=Q[:,k-1]; tnew=float(times[k])
            Rpath=bf.newton_residual_snapshots(nx,ny,dt,tnew,float(re),delta,qold,maxres=8)
            for j in range(Rpath.shape[1]):
                cols.append(Rpath[:,j])
    if not cols:
        raise ValueError('No residual snapshots collected')
    return np.column_stack(cols)

def train_gnat(Rsnap: np.ndarray, rR: int, m: int):
    PhiR,s,_=np.linalg.svd(Rsnap,full_matrices=False)
    PhiR=PhiR[:,:rR]
    ids=gnat_sample_indices(PhiR,m)
    return PhiR,s,ids
