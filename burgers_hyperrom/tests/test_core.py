import numpy as np
from python.bindings import BurgersFortran
from python.validation import operator_consistency_checks


def test_operator_consistency():
    c=operator_consistency_checks(BurgersFortran())
    assert c['sample_nonlinear_max_abs'] < 1e-11
    assert c['sample_residual_max_abs'] < 1e-11
    assert c['sample_jacobian_rel'] < 5e-7
    assert c['diffusion_split_rel'] < 1e-11


def test_fom_exact_solution_small_case():
    bf=BurgersFortran(); nx=25; dt=2e-4; nsteps=100; re=100.0
    Q,t=bf.solve(nx,nx,nsteps,dt,re,0.0,stride=nsteps)
    qe=bf.exact_state(nx,nx,t[-1],re,0.0)
    rel=np.linalg.norm(Q[:,-1]-qe)/np.linalg.norm(qe)
    assert rel < 1.5e-4
