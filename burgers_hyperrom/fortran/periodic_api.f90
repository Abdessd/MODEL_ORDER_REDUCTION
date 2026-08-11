module periodic_api
  use iso_c_binding
  use periodic_burgers_core
  implicit none
contains
  subroutine pburgers_initial_state(nx,ny,phase,q) bind(C,name='pburgers_initial_state')
    integer(c_int),value::nx,ny; real(c_double),value::phase; real(c_double)::q(*)
    call periodic_initial_state(nx,ny,phase,q)
  end subroutine
  subroutine pburgers_rhs(nx,ny,nu,q,rhs) bind(C,name='pburgers_rhs')
    integer(c_int),value::nx,ny; real(c_double),value::nu; real(c_double)::q(*),rhs(*)
    call periodic_rhs_full(nx,ny,nu,q,rhs)
  end subroutine
  subroutine pburgers_nonlinear(nx,ny,q,nl) bind(C,name='pburgers_nonlinear')
    integer(c_int),value::nx,ny; real(c_double)::q(*),nl(*)
    call periodic_nonlinear_full(nx,ny,q,nl)
  end subroutine
  subroutine pburgers_residual(nx,ny,dt,nu,qnew,qold,res) bind(C,name='pburgers_residual')
    integer(c_int),value::nx,ny; real(c_double),value::dt,nu; real(c_double)::qnew(*),qold(*),res(*)
    call periodic_residual_full(nx,ny,dt,nu,qnew,qold,res)
  end subroutine
  subroutine pburgers_solve(nx,ny,nsteps,dt,nu,phase,stride,snaps,times,maxsnaps,nsnaps,newton_tol,newton_max,lin_tol,lin_max,status) &
      bind(C,name='pburgers_solve')
    integer(c_int),value::nx,ny,nsteps,stride,maxsnaps,newton_max,lin_max
    real(c_double),value::dt,nu,phase,newton_tol,lin_tol
    real(c_double)::snaps(*),times(*); integer(c_int)::nsnaps,status
    call periodic_solve_transient(nx,ny,nsteps,dt,nu,phase,stride,snaps,times,maxsnaps,nsnaps,newton_tol,newton_max,lin_tol,lin_max,status)
  end subroutine
  subroutine pburgers_newton_residual_snapshots(nx,ny,dt,nu,qold,res_snaps,maxres,nres,newton_tol,newton_max,lin_tol,lin_max,status) &
      bind(C,name='pburgers_newton_residual_snapshots')
    integer(c_int),value::nx,ny,maxres,newton_max,lin_max; real(c_double),value::dt,nu,newton_tol,lin_tol
    real(c_double)::qold(*),res_snaps(*); integer(c_int)::nres,status
    call periodic_newton_residual_snapshots(nx,ny,dt,nu,qold,res_snaps,maxres,nres,newton_tol,newton_max,lin_tol,lin_max,status)
  end subroutine
  subroutine pburgers_sample_nonlinear_reduced(nx,ny,qref,Phi,r,a,nsamp,eqids,out) bind(C,name='pburgers_sample_nonlinear_reduced')
    integer(c_int),value::nx,ny,r,nsamp; integer(c_int)::eqids(*)
    real(c_double)::qref(*),Phi(*),a(*),out(*)
    call periodic_sample_nonlinear_reduced(nx,ny,qref,Phi,r,a,nsamp,eqids,out)
  end subroutine
  subroutine pburgers_sample_residual_reduced(nx,ny,dt,nu,qref,Phi,r,anew,aold,nsamp,eqids,out) bind(C,name='pburgers_sample_residual_reduced')
    integer(c_int),value::nx,ny,r,nsamp; integer(c_int)::eqids(*)
    real(c_double),value::dt,nu; real(c_double)::qref(*),Phi(*),anew(*),aold(*),out(*)
    call periodic_sample_residual_reduced(nx,ny,dt,nu,qref,Phi,r,anew,aold,nsamp,eqids,out)
  end subroutine
  subroutine pburgers_sample_jacobian_basis(nx,ny,dt,nu,qref,Phi,r,a,nsamp,eqids,Jout) bind(C,name='pburgers_sample_jacobian_basis')
    integer(c_int),value::nx,ny,r,nsamp; integer(c_int)::eqids(*)
    real(c_double),value::dt,nu; real(c_double)::qref(*),Phi(*),a(*),Jout(*)
    call periodic_sample_jacobian_basis(nx,ny,dt,nu,qref,Phi,r,a,nsamp,eqids,Jout)
  end subroutine
  subroutine pburgers_reduced_diffusion_setup(nx,ny,nu,qref,Phi,r,Lr,cref) bind(C,name='pburgers_reduced_diffusion_setup')
    integer(c_int),value::nx,ny,r; real(c_double),value::nu; real(c_double)::qref(*),Phi(*),Lr(*),cref(*)
    call periodic_reduced_diffusion_setup(nx,ny,nu,qref,Phi,r,Lr,cref)
  end subroutine
end module periodic_api
