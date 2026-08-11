from __future__ import annotations
import numpy as np
from .rom import pod_basis,deim_indices,ecsw_greedy,gnat_sample_indices

def collect_training(bf,nx,ny,dt,nsteps,nus,phases,stride=1):
    traj=[]; params=[]; times=None
    for nu in nus:
        for ph in phases:
            Q,t=bf.solve(nx,ny,nsteps,dt,float(nu),float(ph),stride=stride)
            traj.append(Q); params.append((float(nu),float(ph))); times=t if times is None else times
    return traj,params,times,np.concatenate(traj,axis=1)

def train_pod(S,rmax):
    qref=np.mean(S,axis=1); Phi,s=pod_basis(S-qref[:,None],rmax); en=np.cumsum(s*s)/np.sum(s*s); return qref,Phi,s,en

def nonlinear_snapshots(bf,nx,ny,traj,stride=2):
    cols=[]
    for Q in traj:
        for k in range(0,Q.shape[1],stride): cols.append(bf.nonlinear(nx,ny,Q[:,k]))
    return np.column_stack(cols)

def train_deim(Nsnap,m):
    U,s,_=np.linalg.svd(Nsnap,full_matrices=False); return U,s,deim_indices(U[:,:m])

def train_ecsw(Phi,Nsnap,ncell,max_cells,tol=1e-7):
    blocks=[]
    for k in range(Nsnap.shape[1]):
        nl=Nsnap[:,k]; G=Phi[:ncell,:]*nl[:ncell,None]+Phi[ncell:,:]*nl[ncell:,None]; blocks.append(G.T)
    A=np.vstack(blocks); b=A@np.ones(ncell); cells,w,rel=ecsw_greedy(A,b,max_cells,tol); return cells,w,rel

def residual_snapshots(bf,nx,ny,dt,traj,params,stride=4):
    cols=[]
    for Q,(nu,ph) in zip(traj,params):
        for k in range(1,Q.shape[1],stride):
            R=bf.newton_residual_snapshots(nx,ny,dt,nu,Q[:,k-1],maxres=6)
            cols.extend(R[:,j] for j in range(R.shape[1]))
    return np.column_stack(cols)

def train_gnat(Rsnap,rR,m):
    U,s,_=np.linalg.svd(Rsnap,full_matrices=False); PhiR=U[:,:rR]; ids=gnat_sample_indices(PhiR,m); return PhiR,s,ids
