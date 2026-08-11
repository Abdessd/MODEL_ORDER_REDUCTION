module burgers_api
  use iso_c_binding
  use burgers_core
  implicit none
contains
  subroutine burgers_exact_state(nx,ny,t,re,delta,q) bind(C,name='burgers_exact_state')
    integer(c_int),value::nx,ny
    real(c_double),value::t,re,delta
    real(c_double)::q(*)
    call exact_state(nx,ny,t,re,delta,q)
  end subroutine

  subroutine burgers_rhs(nx,ny,t,re,delta,q,rhs) bind(C,name='burgers_rhs')
    integer(c_int),value::nx,ny
    real(c_double),value::t,re,delta
    real(c_double)::q(*),rhs(*)
    call rhs_full(nx,ny,t,re,delta,q,rhs)
  end subroutine

  subroutine burgers_nonlinear(nx,ny,t,re,delta,q,nl) bind(C,name='burgers_nonlinear')
    integer(c_int),value::nx,ny
    real(c_double),value::t,re,delta
    real(c_double)::q(*),nl(*)
    call nonlinear_full(nx,ny,t,re,delta,q,nl)
  end subroutine

  subroutine burgers_residual(nx,ny,dt,tnew,re,delta,qnew,qold,res) bind(C,name='burgers_residual')
    integer(c_int),value::nx,ny
    real(c_double),value::dt,tnew,re,delta
    real(c_double)::qnew(*),qold(*),res(*)
    call residual_full(nx,ny,dt,tnew,re,delta,qnew,qold,res)
  end subroutine

  subroutine burgers_solve(nx,ny,nsteps,dt,re,delta,stride,snaps,times,maxsnaps,nsnaps, &
                           newton_tol,newton_max,lin_tol,lin_max,status) bind(C,name='burgers_solve')
    integer(c_int),value::nx,ny,nsteps,stride,maxsnaps,newton_max,lin_max
    real(c_double),value::dt,re,delta,newton_tol,lin_tol
    real(c_double)::snaps(*),times(*)
    integer(c_int)::nsnaps,status
    call solve_transient(nx,ny,nsteps,dt,re,delta,stride,snaps,times,maxsnaps,nsnaps, &
                         newton_tol,newton_max,lin_tol,lin_max,status)
  end subroutine



  subroutine burgers_newton_residual_snapshots(nx,ny,dt,tnew,re,delta,qold,res_snaps,maxres,nres, &
      newton_tol,newton_max,lin_tol,lin_max,status) bind(C,name='burgers_newton_residual_snapshots')
    integer(c_int),value::nx,ny,maxres,newton_max,lin_max
    real(c_double),value::dt,tnew,re,delta,newton_tol,lin_tol
    real(c_double)::qold(*),res_snaps(*)
    integer(c_int)::nres,status
    call newton_residual_snapshots(nx,ny,dt,tnew,re,delta,qold,res_snaps,maxres,nres, &
                                   newton_tol,newton_max,lin_tol,lin_max,status)
  end subroutine

  subroutine burgers_sample_nonlinear_reduced(nx,ny,t,re,delta,qref,Phi,r,a,nsamp,eqids,out) &
      bind(C,name='burgers_sample_nonlinear_reduced')
    integer(c_int),value::nx,ny,r,nsamp
    integer(c_int)::eqids(*)
    real(c_double),value::t,re,delta
    real(c_double)::qref(*),Phi(*),a(*),out(*)
    call sample_nonlinear_reduced(nx,ny,t,re,delta,qref,Phi,r,a,nsamp,eqids,out)
  end subroutine

  subroutine burgers_sample_residual_reduced(nx,ny,dt,tnew,re,delta,qref,Phi,r,anew,aold,nsamp,eqids,out) &
      bind(C,name='burgers_sample_residual_reduced')
    integer(c_int),value::nx,ny,r,nsamp
    integer(c_int)::eqids(*)
    real(c_double),value::dt,tnew,re,delta
    real(c_double)::qref(*),Phi(*),anew(*),aold(*),out(*)
    call sample_residual_reduced(nx,ny,dt,tnew,re,delta,qref,Phi,r,anew,aold,nsamp,eqids,out)
  end subroutine

  subroutine burgers_sample_jacobian_basis(nx,ny,dt,tnew,re,delta,qref,Phi,r,a,nsamp,eqids,Jout) &
      bind(C,name='burgers_sample_jacobian_basis')
    integer(c_int),value::nx,ny,r,nsamp
    integer(c_int)::eqids(*)
    real(c_double),value::dt,tnew,re,delta
    real(c_double)::qref(*),Phi(*),a(*),Jout(*)
    call sample_jacobian_basis(nx,ny,dt,tnew,re,delta,qref,Phi,r,a,nsamp,eqids,Jout)
  end subroutine

  subroutine burgers_reduced_diffusion_setup(nx,ny,re,qref,Phi,r,Lr,cref) bind(C,name='burgers_reduced_diffusion_setup')
    integer(c_int),value::nx,ny,r
    real(c_double),value::re
    real(c_double)::qref(*),Phi(*),Lr(*),cref(*)
    call reduced_diffusion_setup(nx,ny,re,qref,Phi,r,Lr,cref)
  end subroutine

  subroutine burgers_reduced_diffusion_boundary(nx,ny,t,re,delta,Phi,r,br) bind(C,name='burgers_reduced_diffusion_boundary')
    integer(c_int),value::nx,ny,r
    real(c_double),value::t,re,delta
    real(c_double)::Phi(*),br(*)
    call reduced_diffusion_boundary(nx,ny,t,re,delta,Phi,r,br)
  end subroutine
end module burgers_api
