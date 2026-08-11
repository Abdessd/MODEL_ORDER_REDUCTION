!===============================================================================
!  periodic_api.f90 — C-compatible wrappers for the Periodic Burgers FOM.
!
!  Same pattern as burgers_api.f90 but for the periodic domain [0,2pi]^2.
!  Every subroutine in periodic_burgers_core is exposed with a "pburgers_"
!  name prefix so that Python ctypes can call them via libburgers.so.
!
!  Key differences from the Dirichlet API:
!    - No delta shift parameter; uses phase parameter for the IC instead.
!    - Uses viscosity nu directly (not Reynolds number Re).
!    - No `reduced_diffusion_boundary` wrapper (periodic domain has no boundaries).
!
!  For the C-binding conventions, see burgers_api.f90.
!===============================================================================
module periodic_api
  use iso_c_binding
  use periodic_burgers_core
  implicit none
contains

  !---------------------------------------------------------------------------
  !  Fill q with the multi-scale periodic initial condition shifted by `phase`.
  !---------------------------------------------------------------------------
  subroutine pburgers_initial_state(nx,ny,phase,q) bind(C,name='pburgers_initial_state')
    integer(c_int),value::nx,ny; real(c_double),value::phase; real(c_double)::q(*)
    call periodic_initial_state(nx,ny,phase,q)
  end subroutine

  !---------------------------------------------------------------------------
  !  Full RHS:  f(q) = -(u.nabla)u + nu nabla^2 u  (periodic BCs).
  !---------------------------------------------------------------------------
  subroutine pburgers_rhs(nx,ny,nu,q,rhs) bind(C,name='pburgers_rhs')
    integer(c_int),value::nx,ny; real(c_double),value::nu; real(c_double)::q(*),rhs(*)
    call periodic_rhs_full(nx,ny,nu,q,rhs)
  end subroutine

  !---------------------------------------------------------------------------
  !  Convective (nonlinear) part:  N(q) = -(u.nabla)u.
  !  Used for DEIM/ECSW nonlinear snapshot collection.
  !---------------------------------------------------------------------------
  subroutine pburgers_nonlinear(nx,ny,q,nl) bind(C,name='pburgers_nonlinear')
    integer(c_int),value::nx,ny; real(c_double)::q(*),nl(*)
    call periodic_nonlinear_full(nx,ny,q,nl)
  end subroutine

  !---------------------------------------------------------------------------
  !  Backward-Euler residual:  R = q_new - q_old - dt * f(q_new).
  !---------------------------------------------------------------------------
  subroutine pburgers_residual(nx,ny,dt,nu,qnew,qold,res) bind(C,name='pburgers_residual')
    integer(c_int),value::nx,ny; real(c_double),value::dt,nu; real(c_double)::qnew(*),qold(*),res(*)
    call periodic_residual_full(nx,ny,dt,nu,qnew,qold,res)
  end subroutine

  !---------------------------------------------------------------------------
  !  Transient solve: nsteps of backward Euler + Newton-BiCGSTAB.
  !  Snapshots saved every `stride` steps in column-major order.
  !---------------------------------------------------------------------------
  subroutine pburgers_solve(nx,ny,nsteps,dt,nu,phase,stride,snaps,times,maxsnaps,nsnaps,newton_tol,newton_max,lin_tol,lin_max,status) &
      bind(C,name='pburgers_solve')
    integer(c_int),value::nx,ny,nsteps,stride,maxsnaps,newton_max,lin_max
    real(c_double),value::dt,nu,phase,newton_tol,lin_tol
    real(c_double)::snaps(*),times(*); integer(c_int)::nsnaps,status
    call periodic_solve_transient(nx,ny,nsteps,dt,nu,phase,stride,snaps,times,maxsnaps,nsnaps,newton_tol,newton_max,lin_tol,lin_max,status)
  end subroutine

  !---------------------------------------------------------------------------
  !  Collect Newton residual vectors along one time-step's Newton iteration
  !  for building the gappy-POD residual basis (GNAT training).
  !---------------------------------------------------------------------------
  subroutine pburgers_newton_residual_snapshots(nx,ny,dt,nu,qold,res_snaps,maxres,nres,newton_tol,newton_max,lin_tol,lin_max,status) &
      bind(C,name='pburgers_newton_residual_snapshots')
    integer(c_int),value::nx,ny,maxres,newton_max,lin_max; real(c_double),value::dt,nu,newton_tol,lin_tol
    real(c_double)::qold(*),res_snaps(*); integer(c_int)::nres,status
    call periodic_newton_residual_snapshots(nx,ny,dt,nu,qold,res_snaps,maxres,nres,newton_tol,newton_max,lin_tol,lin_max,status)
  end subroutine

  !---------------------------------------------------------------------------
  !  DEIM/ECSW hyper-reduction: evaluate nonlinear term N(qref+Phi.a) only at
  !  the equation indices eqids(0..nsamp-1) (0-based).
  !---------------------------------------------------------------------------
  subroutine pburgers_sample_nonlinear_reduced(nx,ny,qref,Phi,r,a,nsamp,eqids,out) bind(C,name='pburgers_sample_nonlinear_reduced')
    integer(c_int),value::nx,ny,r,nsamp; integer(c_int)::eqids(*)
    real(c_double)::qref(*),Phi(*),a(*),out(*)
    call periodic_sample_nonlinear_reduced(nx,ny,qref,Phi,r,a,nsamp,eqids,out)
  end subroutine

  !---------------------------------------------------------------------------
  !  GNAT hyper-reduction: evaluate backward-Euler residual only at the
  !  equations indexed by eqids.  State is qref + Phi.a.
  !---------------------------------------------------------------------------
  subroutine pburgers_sample_residual_reduced(nx,ny,dt,nu,qref,Phi,r,anew,aold,nsamp,eqids,out) bind(C,name='pburgers_sample_residual_reduced')
    integer(c_int),value::nx,ny,r,nsamp; integer(c_int)::eqids(*)
    real(c_double),value::dt,nu; real(c_double)::qref(*),Phi(*),anew(*),aold(*),out(*)
    call periodic_sample_residual_reduced(nx,ny,dt,nu,qref,Phi,r,anew,aold,nsamp,eqids,out)
  end subroutine

  !---------------------------------------------------------------------------
  !  GNAT hyper-reduction: evaluate the sampled reduced Jacobian
  !  J in R^(nsamp x r).  J[s,k] = Phi(row,k) - dt * Df_s[Phi_k].
  !  Stored column-major as Jout(s + (k-1)*nsamp).
  !---------------------------------------------------------------------------
  subroutine pburgers_sample_jacobian_basis(nx,ny,dt,nu,qref,Phi,r,a,nsamp,eqids,Jout) bind(C,name='pburgers_sample_jacobian_basis')
    integer(c_int),value::nx,ny,r,nsamp; integer(c_int)::eqids(*)
    real(c_double),value::dt,nu; real(c_double)::qref(*),Phi(*),a(*),Jout(*)
    call periodic_sample_jacobian_basis(nx,ny,dt,nu,qref,Phi,r,a,nsamp,eqids,Jout)
  end subroutine

  !---------------------------------------------------------------------------
  !  Offline: precompute reduced diffusion matrix Lr and reference cref.
  !  Lr.a + cref = Phi^T.A.(qref + Phi.a)  exactly.
  !---------------------------------------------------------------------------
  subroutine pburgers_reduced_diffusion_setup(nx,ny,nu,qref,Phi,r,Lr,cref) bind(C,name='pburgers_reduced_diffusion_setup')
    integer(c_int),value::nx,ny,r; real(c_double),value::nu; real(c_double)::qref(*),Phi(*),Lr(*),cref(*)
    call periodic_reduced_diffusion_setup(nx,ny,nu,qref,Phi,r,Lr,cref)
  end subroutine
end module periodic_api
