from __future__ import annotations
import numpy as np
from .bindings import BurgersFortran


def operator_consistency_checks(bf: BurgersFortran, nx=17, ny=17, re=300.0, dt=1e-3, delta=0.0, r=6):
    rng=np.random.default_rng(42); n=bf.nstate(nx,ny)
    Q,_=bf.solve(nx,ny,10,dt,re,delta,stride=10)
    qref=Q.mean(axis=1)
    Phi=np.linalg.qr(rng.normal(size=(n,r)))[0]
    a=1e-2*rng.normal(size=r); aold=1e-2*rng.normal(size=r)
    q=qref+Phi@a; qold=qref+Phi@aold; t=0.01
    ids=np.unique(rng.integers(0,n,size=20)).astype(np.int32)

    nl_full=bf.nonlinear(nx,ny,t,re,delta,q)
    nl_s=bf.sample_nonlinear_reduced(nx,ny,t,re,delta,qref,Phi,a,ids)
    err_nl=np.max(np.abs(nl_s-nl_full[ids]))

    Rfull=bf.residual(nx,ny,dt,t,re,delta,q,qold)
    Rs=bf.sample_residual_reduced(nx,ny,dt,t,re,delta,qref,Phi,a,aold,ids)
    err_R=np.max(np.abs(Rs-Rfull[ids]))

    Js=bf.sample_jacobian_basis(nx,ny,dt,t,re,delta,qref,Phi,a,ids)
    eps=1e-7; Jfd=np.empty_like(Js)
    R0=bf.sample_residual_reduced(nx,ny,dt,t,re,delta,qref,Phi,a,aold,ids)
    for j in range(r):
        ap=a.copy(); ap[j]+=eps
        Rp=bf.sample_residual_reduced(nx,ny,dt,t,re,delta,qref,Phi,ap,aold,ids)
        Jfd[:,j]=(Rp-R0)/eps
    err_J=np.linalg.norm(Js-Jfd)/np.linalg.norm(Jfd)

    rhs=bf.rhs(nx,ny,t,re,delta,q); nl=bf.nonlinear(nx,ny,t,re,delta,q)
    Lr,cref=bf.reduced_diffusion_setup(nx,ny,re,qref,Phi)
    br=bf.reduced_diffusion_boundary(nx,ny,t,re,delta,Phi)
    diff_proj=Phi.T@(rhs-nl)
    diff_rom=cref+Lr@a+br
    err_diff=np.linalg.norm(diff_proj-diff_rom)/np.linalg.norm(diff_proj)
    return {'sample_nonlinear_max_abs':err_nl,'sample_residual_max_abs':err_R,
            'sample_jacobian_rel':err_J,'diffusion_split_rel':err_diff}


def fom_convergence(bf: BurgersFortran, grids=(17,25,33,49), re=100.0, tfinal=0.05):
    rows=[]
    for nx in grids:
        # dt scales with h^2 enough to make spatial convergence visible for backward Euler.
        dt=0.2/(nx-1)**2
        nsteps=int(np.ceil(tfinal/dt)); dt=tfinal/nsteps
        Q,t=bf.solve(nx,nx,nsteps,dt,re,0.0,stride=nsteps)
        qe=bf.exact_state(nx,nx,t[-1],re,0.0)
        rel=np.linalg.norm(Q[:,-1]-qe)/np.linalg.norm(qe)
        rows.append((nx,dt,nsteps,rel))
    return rows
