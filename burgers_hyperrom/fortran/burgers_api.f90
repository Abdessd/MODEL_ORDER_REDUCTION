!===============================================================================
!  burgers_api.f90 — C-compatible wrappers for the Dirichlet Burgers FOM.
!
!  Every subroutine in burgers_core is exposed through ISO C Binding with
!  a "burgers_" name prefix so that Python ctypes can call them via the
!  shared library (libburgers.so).
!
!  RULES for C interoperability:
!    - Scalar inputs use VALUE attribute (passed by value from C).
!    - Array arguments are passed as pointers (C arrays / numpy buffers).
!    - All integer/C_double types use c_int / c_double from iso_c_binding.
!    - bind(C,name=...) specifies the symbol name exported to the linker.
!
!  This module is purely a thin wrapper — no computation, only delegation.
!===============================================================================
module burgers_api
  use iso_c_binding
  use burgers_core
  implicit none
contains

  !---------------------------------------------------------------------------
  !  Fill state vector q with the analytical traveling-front solution at
  !  time t, Reynolds number Re, and shift parameter delta.
  !---------------------------------------------------------------------------
  subroutine burgers_exact_state(nx,ny,t,re,delta,q) bind(C,name='burgers_exact_state')
    integer(c_int),value::nx,ny
    real(c_double),value::t,re,delta
    real(c_double)::q(*)
    call exact_state(nx,ny,t,re,delta,q)
  end subroutine

  !---------------------------------------------------------------------------
  !  Full right-hand side:  f(q) = -(u·∇)u + ν∇²u   (u and v components).
  !---------------------------------------------------------------------------
  subroutine burgers_rhs(nx,ny,t,re,delta,q,rhs) bind(C,name='burgers_rhs')
    integer(c_int),value::nx,ny
    real(c_double),value::t,re,delta
    real(c_double)::q(*),rhs(*)
    call rhs_full(nx,ny,t,re,delta,q,rhs)
  end subroutine

  !---------------------------------------------------------------------------
  !  Nonlinear (convective) part only:  N(q) = -(u·∇)u.
  !  Used to build DEIM/ECSW nonlinear snapshots.
  !---------------------------------------------------------------------------
  subroutine burgers_nonlinear(nx,ny,t,re,delta,q,nl) bind(C,name='burgers_nonlinear')
    integer(c_int),value::nx,ny
    real(c_double),value::t,re,delta
    real(c_double)::q(*),nl(*)
    call nonlinear_full(nx,ny,t,re,delta,q,nl)
  end subroutine

  !---------------------------------------------------------------------------
  !  Backward-Euler residual:  R = q_new - q_old - dt * f(q_new, t_new).
  !---------------------------------------------------------------------------
  subroutine burgers_residual(nx,ny,dt,tnew,re,delta,qnew,qold,res) bind(C,name='burgers_residual')
    integer(c_int),value::nx,ny
    real(c_double),value::dt,tnew,re,delta
    real(c_double)::qnew(*),qold(*),res(*)
    call residual_full(nx,ny,dt,tnew,re,delta,qnew,qold,res)
  end subroutine

  !---------------------------------------------------------------------------
  !  Transient solve: run nsteps of backward Euler + Newton-BiCGSTAB.
  !  Writes snapshots (every `stride` steps) into snaps(1..nstate, 1..nsnaps)
  !  in Fortran column-major order, with corresponding times in times(*).
  !  On failure, `status` is set to the failing step index.
  !---------------------------------------------------------------------------
  subroutine burgers_solve(nx,ny,nsteps,dt,re,delta,stride,snaps,times,maxsnaps,nsnaps, &
                           newton_tol,newton_max,lin_tol,lin_max,status) bind(C,name='burgers_solve')
    integer(c_int),value::nx,ny,nsteps,stride,maxsnaps,newton_max,lin_max
    real(c_double),value::dt,re,delta,newton_tol,lin_tol
    real(c_double)::snaps(*),times(*)
    integer(c_int)::nsnaps,status
    call solve_transient(nx,ny,nsteps,dt,re,delta,stride,snaps,times,maxsnaps,nsnaps, &
                         newton_tol,newton_max,lin_tol,lin_max,status)
  end subroutine

  !---------------------------------------------------------------------------
  !  Run one Newton solve and collect the residual vectors encountered along
  !  the iteration path.  These are used to build the gappy-POD residual
  !  basis for GNAT training.  Returns up to `maxres` residual vectors.
  !---------------------------------------------------------------------------
  subroutine burgers_newton_residual_snapshots(nx,ny,dt,tnew,re,delta,qold,res_snaps,maxres,nres, &
      newton_tol,newton_max,lin_tol,lin_max,status) bind(C,name='burgers_newton_residual_snapshots')
    integer(c_int),value::nx,ny,maxres,newton_max,lin_max
    real(c_double),value::dt,tnew,re,delta,newton_tol,lin_tol
    real(c_double)::qold(*),res_snaps(*)
    integer(c_int)::nres,status
    call newton_residual_snapshots(nx,ny,dt,tnew,re,delta,qold,res_snaps,maxres,nres, &
                                   newton_tol,newton_max,lin_tol,lin_max,status)
  end subroutine

  !---------------------------------------------------------------------------
  !  DEIM/ECSW hyper-reduction: evaluate the nonlinear term only at the
  !  equations indexed (0-based) by eqids(0..nsamp-1).  The state is
  !  reconstructed from POD coordinates:  q = qref + Phi·a.
  !---------------------------------------------------------------------------
  subroutine burgers_sample_nonlinear_reduced(nx,ny,t,re,delta,qref,Phi,r,a,nsamp,eqids,out) &
      bind(C,name='burgers_sample_nonlinear_reduced')
    integer(c_int),value::nx,ny,r,nsamp
    integer(c_int)::eqids(*)
    real(c_double),value::t,re,delta
    real(c_double)::qref(*),Phi(*),a(*),out(*)
    call sample_nonlinear_reduced(nx,ny,t,re,delta,qref,Phi,r,a,nsamp,eqids,out)
  end subroutine

  !---------------------------------------------------------------------------
  !  GNAT hyper-reduction: evaluate the full backward-Euler residual only at
  !  the equations indexed by eqids.  State reconstructed from POD coords.
  !---------------------------------------------------------------------------
  subroutine burgers_sample_residual_reduced(nx,ny,dt,tnew,re,delta,qref,Phi,r,anew,aold,nsamp,eqids,out) &
      bind(C,name='burgers_sample_residual_reduced')
    integer(c_int),value::nx,ny,r,nsamp
    integer(c_int)::eqids(*)
    real(c_double),value::dt,tnew,re,delta
    real(c_double)::qref(*),Phi(*),anew(*),aold(*),out(*)
    call sample_residual_reduced(nx,ny,dt,tnew,re,delta,qref,Phi,r,anew,aold,nsamp,eqids,out)
  end subroutine

  !---------------------------------------------------------------------------
  !  GNAT hyper-reduction: evaluate the sampled reduced Jacobian.
  !  Returns J ∈ R^(nsamp × r) in column-major order (indexed by
  !  s + (k-1)*nsamp for sample s and basis mode k).
  !  J[s,k] = Phi(row,k) - dt * Df_s[Phi_k]
  !  where Df_s is the Frechet derivative of the RHS at equation `eqids(s)`.
  !---------------------------------------------------------------------------
  subroutine burgers_sample_jacobian_basis(nx,ny,dt,tnew,re,delta,qref,Phi,r,a,nsamp,eqids,Jout) &
      bind(C,name='burgers_sample_jacobian_basis')
    integer(c_int),value::nx,ny,r,nsamp
    integer(c_int)::eqids(*)
    real(c_double),value::dt,tnew,re,delta
    real(c_double)::qref(*),Phi(*),a(*),Jout(*)
    call sample_jacobian_basis(nx,ny,dt,tnew,re,delta,qref,Phi,r,a,nsamp,eqids,Jout)
  end subroutine

  !---------------------------------------------------------------------------
  !  Offline: precompute the reduced diffusion matrix Lr and reference
  !  contribution cref, so that  Phiᵀ·(A·Φ)·a + Phiᵀ·(A·qref) = Lr·a + cref.
  !  This avoids evaluating the full Laplacian stencil in the online ROM.
  !---------------------------------------------------------------------------
  subroutine burgers_reduced_diffusion_setup(nx,ny,re,qref,Phi,r,Lr,cref) bind(C,name='burgers_reduced_diffusion_setup')
    integer(c_int),value::nx,ny,r
    real(c_double),value::re
    real(c_double)::qref(*),Phi(*),Lr(*),cref(*)
    call reduced_diffusion_setup(nx,ny,re,qref,Phi,r,Lr,cref)
  end subroutine

  !---------------------------------------------------------------------------
  !  Offline: precompute the boundary contribution to the reduced diffusion.
  !  br[k] = Σ interior-points-i  Phi_i^k * (ν/h²) * u_boundary(i)
  !  This is time-dependent (the Dirichlet BC changes with t), so it must be
  !  recomputed at each ROM time step — but it's only O(r) work.
  !---------------------------------------------------------------------------
  subroutine burgers_reduced_diffusion_boundary(nx,ny,t,re,delta,Phi,r,br) bind(C,name='burgers_reduced_diffusion_boundary')
    integer(c_int),value::nx,ny,r
    real(c_double),value::t,re,delta
    real(c_double)::Phi(*),br(*)
    call reduced_diffusion_boundary(nx,ny,t,re,delta,Phi,r,br)
  end subroutine
end module burgers_api
