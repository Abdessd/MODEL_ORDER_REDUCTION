import numpy as np
from python.bindings import PeriodicBurgersFortran


def test_periodic_sampled_operators_and_jacobian():
    bf=PeriodicBurgersFortran(); nx=10;ny=8;dt=2e-3;nu=1e-2
    q0=bf.initial_state(nx,ny,0.03); Q,_=bf.solve(nx,ny,2,dt,nu,0.03)
    S=np.column_stack([q0,Q[:,-1]]);qref=S.mean(1);U,_,_=np.linalg.svd(S-qref[:,None],full_matrices=False);Phi=U[:,:2]
    a=np.array([0.08,-0.04]);aold=np.array([0.05,-0.02]);q=qref+Phi@a;qold=qref+Phi@aold
    ids=np.array([0,7,nx*ny+4,2*nx*ny-1],dtype=np.int32)
    assert np.max(np.abs(bf.sample_nonlinear_reduced(nx,ny,qref,Phi,a,ids)-bf.nonlinear(nx,ny,q)[ids])) < 1e-12
    rs=bf.sample_residual_reduced(nx,ny,dt,nu,qref,Phi,a,aold,ids);rf=bf.residual(nx,ny,dt,nu,q,qold)[ids]
    assert np.max(np.abs(rs-rf)) < 1e-12
    J=bf.sample_jacobian_basis(nx,ny,dt,nu,qref,Phi,a,ids);eps=1e-7
    Jfd=np.column_stack([(bf.sample_residual_reduced(nx,ny,dt,nu,qref,Phi,a+eps*np.eye(2)[k],aold,ids)-rs)/eps for k in range(2)])
    assert np.linalg.norm(J-Jfd)/np.linalg.norm(Jfd) < 1e-7


def test_periodic_diffusion_offline_online():
    bf=PeriodicBurgersFortran();nx=10;ny=10;nu=.01
    q0=bf.initial_state(nx,ny,.0);q1=bf.initial_state(nx,ny,.1);qref=.5*(q0+q1)
    U,_,_=np.linalg.svd(np.column_stack([q0-qref,q1-qref]),full_matrices=False);Phi=U[:,:2];a=np.array([.1,-.05]);q=qref+Phi@a
    Lr,c=bf.reduced_diffusion_setup(nx,ny,nu,qref,Phi)
    lin=bf.rhs(nx,ny,nu,q)-bf.nonlinear(nx,ny,q)
    assert np.linalg.norm(Phi.T@lin-(c+Lr@a))/max(np.linalg.norm(Phi.T@lin),1e-14) < 1e-11
