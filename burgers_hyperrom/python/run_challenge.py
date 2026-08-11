from __future__ import annotations
from pathlib import Path
import json, time
import numpy as np
from .bindings import BurgersFortran
from .training import (collect_fom_training, train_pod, collect_nonlinear_snapshots,
                       train_deim, train_ecsw, collect_residual_snapshots, train_gnat)
from .rom import ReducedModelData, ROMSolvers, relative_trajectory_error

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)

def main():
    bf=BurgersFortran(); nx=33; ny=33; dt=1e-3; nsteps=120
    train_re=[100.,300.,600.,1000.]; train_delta=0.0
    test_re=900.; test_delta=0.03
    r=12; m_deim=20; max_ecsw=45; rR=16; m_gnat=28

    traj,t,S=collect_fom_training(bf,nx,ny,dt,nsteps,train_re,train_delta,1)
    qref,Phi,s,en=train_pod(S,r)
    Ns=collect_nonlinear_snapshots(bf,nx,ny,traj,t,train_re,train_delta,3)
    Unl,_,p=train_deim(Ns,m_deim)
    cells,w,etr=train_ecsw(Phi,Ns,(nx-2)*(ny-2),max_ecsw,1e-8)
    Rs=collect_residual_snapshots(bf,nx,ny,dt,traj,t,train_re,train_delta,3)
    PhiR,_,gids=train_gnat(Rs,rR,m_gnat)

    t0=time.perf_counter(); Qf,times=bf.solve(nx,ny,nsteps,dt,test_re,test_delta,1); tf=time.perf_counter()-t0
    d=ReducedModelData(nx,ny,dt,test_delta,qref,Phi); sol=ROMSolvers(bf,d)
    Qproj=qref[:,None]+Phi@(Phi.T@(Qf-qref[:,None]))
    projection=relative_trajectory_error(Qproj,Qf)

    methods={}
    A,tm=sol.galerkin(test_re,nsteps); methods['POD-G']={'error':relative_trajectory_error(sol.reconstruct(A),Qf),'time':tm}
    A,tm=sol.deim(test_re,nsteps,Unl,p); methods['DEIM']={'error':relative_trajectory_error(sol.reconstruct(A),Qf),'time':tm}
    A,tm=sol.ecsw(test_re,nsteps,cells,w); methods['ECSW']={'error':relative_trajectory_error(sol.reconstruct(A),Qf),'time':tm}
    A,tm,it=sol.gnat(test_re,nsteps,PhiR,gids); methods['GNAT']={'error':relative_trajectory_error(sol.reconstruct(A),Qf),'time':tm,'iterations':it}
    for v in methods.values(): v['speedup_vs_fom']=tf/v['time']

    out={'case':{'nx':nx,'dt':dt,'nsteps':nsteps,'train_re':train_re,'train_delta':train_delta,
                 'test_re':test_re,'test_delta':test_delta,'r':r,'projection_error':projection,
                 'deim_samples':len(p),'ecsw_cells':len(cells),'ecsw_training_error':etr,
                 'gnat_residual_modes':rR,'gnat_samples':len(gids),'fom_time':tf},'methods':methods}
    (OUT/'challenge_results.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
