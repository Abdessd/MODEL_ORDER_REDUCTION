module burgers_core
  use iso_c_binding, only: c_double, c_int
  implicit none
  private
  public :: exact_state, rhs_full, nonlinear_full, residual_full
  public :: solve_transient, sample_nonlinear_reduced, sample_residual_reduced
  public :: sample_jacobian_basis, reduced_diffusion_setup, reduced_diffusion_boundary
  public :: newton_residual_snapshots

contains

  pure integer function interior_index(ig, jg, nx) result(k)
    integer, intent(in) :: ig, jg, nx
    integer :: nxi
    nxi = nx - 2
    k = (jg - 2) * nxi + (ig - 1)
  end function interior_index

  pure subroutine exact_uv(x, y, t, re, delta, u, v)
    real(c_double), intent(in) :: x, y, t, re, delta
    real(c_double), intent(out) :: u, v
    real(c_double) :: z, f
    z = re * (-4.0d0*x + 4.0d0*y - t - delta) / 32.0d0
    if (z > 700.0d0) then
      f = 0.0d0
    else if (z < -700.0d0) then
      f = 1.0d0
    else
      f = 1.0d0 / (1.0d0 + exp(z))
    end if
    u = 0.75d0 - 0.25d0*f
    v = 0.75d0 + 0.25d0*f
  end subroutine exact_uv

  pure real(c_double) function boundary_value(comp, ig, jg, nx, ny, t, re, delta) result(val)
    integer, intent(in) :: comp, ig, jg, nx, ny
    real(c_double), intent(in) :: t, re, delta
    real(c_double) :: x, y, u, v
    x = real(ig-1, c_double) / real(nx-1, c_double)
    y = real(jg-1, c_double) / real(ny-1, c_double)
    call exact_uv(x, y, t, re, delta, u, v)
    if (comp == 1) then
      val = u
    else
      val = v
    end if
  end function boundary_value

  pure real(c_double) function state_value(q, comp, ig, jg, nx, ny, t, re, delta) result(val)
    real(c_double), intent(in) :: q(*)
    integer, intent(in) :: comp, ig, jg, nx, ny
    real(c_double), intent(in) :: t, re, delta
    integer :: nint, k
    if (ig == 1 .or. ig == nx .or. jg == 1 .or. jg == ny) then
      val = boundary_value(comp, ig, jg, nx, ny, t, re, delta)
    else
      nint = (nx-2)*(ny-2)
      k = interior_index(ig, jg, nx)
      if (comp == 1) then
        val = q(k)
      else
        val = q(nint+k)
      end if
    end if
  end function state_value

  pure real(c_double) function perturb_value(w, comp, ig, jg, nx, ny) result(val)
    real(c_double), intent(in) :: w(*)
    integer, intent(in) :: comp, ig, jg, nx, ny
    integer :: nint, k
    if (ig == 1 .or. ig == nx .or. jg == 1 .or. jg == ny) then
      val = 0.0d0
    else
      nint = (nx-2)*(ny-2)
      k = interior_index(ig, jg, nx)
      if (comp == 1) then
        val = w(k)
      else
        val = w(nint+k)
      end if
    end if
  end function perturb_value

  subroutine exact_state(nx, ny, t, re, delta, q)
    integer, intent(in) :: nx, ny
    real(c_double), intent(in) :: t, re, delta
    real(c_double), intent(out) :: q(*)
    integer :: ig, jg, k, nint
    real(c_double) :: x, y, u, v
    nint = (nx-2)*(ny-2)
    do jg = 2, ny-1
      y = real(jg-1, c_double)/real(ny-1, c_double)
      do ig = 2, nx-1
        x = real(ig-1, c_double)/real(nx-1, c_double)
        k = interior_index(ig,jg,nx)
        call exact_uv(x,y,t,re,delta,u,v)
        q(k) = u
        q(nint+k) = v
      end do
    end do
  end subroutine exact_state

  subroutine local_terms(q, ig, jg, nx, ny, t, re, delta, &
                         u, v, ux, uy, vx, vy, lapu, lapv)
    real(c_double), intent(in) :: q(*)
    integer, intent(in) :: ig, jg, nx, ny
    real(c_double), intent(in) :: t, re, delta
    real(c_double), intent(out) :: u,v,ux,uy,vx,vy,lapu,lapv
    real(c_double) :: dx,dy,uc,vc,ulm,urp,udm,uup,vlm,vrp,vdm,vup
    dx = 1.0d0/real(nx-1,c_double)
    dy = 1.0d0/real(ny-1,c_double)
    uc = state_value(q,1,ig,jg,nx,ny,t,re,delta)
    vc = state_value(q,2,ig,jg,nx,ny,t,re,delta)
    ulm = state_value(q,1,ig-1,jg,nx,ny,t,re,delta)
    urp = state_value(q,1,ig+1,jg,nx,ny,t,re,delta)
    udm = state_value(q,1,ig,jg-1,nx,ny,t,re,delta)
    uup = state_value(q,1,ig,jg+1,nx,ny,t,re,delta)
    vlm = state_value(q,2,ig-1,jg,nx,ny,t,re,delta)
    vrp = state_value(q,2,ig+1,jg,nx,ny,t,re,delta)
    vdm = state_value(q,2,ig,jg-1,nx,ny,t,re,delta)
    vup = state_value(q,2,ig,jg+1,nx,ny,t,re,delta)
    u=uc; v=vc
    ux = (urp-ulm)/(2.0d0*dx)
    uy = (uup-udm)/(2.0d0*dy)
    vx = (vrp-vlm)/(2.0d0*dx)
    vy = (vup-vdm)/(2.0d0*dy)
    lapu = (urp-2.0d0*uc+ulm)/(dx*dx) + (uup-2.0d0*uc+udm)/(dy*dy)
    lapv = (vrp-2.0d0*vc+vlm)/(dx*dx) + (vup-2.0d0*vc+vdm)/(dy*dy)
  end subroutine local_terms

  subroutine rhs_full(nx, ny, t, re, delta, q, rhs)
    integer, intent(in) :: nx, ny
    real(c_double), intent(in) :: t,re,delta,q(*)
    real(c_double), intent(out) :: rhs(*)
    integer :: ig,jg,k,nint
    real(c_double) :: u,v,ux,uy,vx,vy,lapu,lapv,nu
    nint=(nx-2)*(ny-2); nu=1.0d0/re
    do jg=2,ny-1
      do ig=2,nx-1
        k=interior_index(ig,jg,nx)
        call local_terms(q,ig,jg,nx,ny,t,re,delta,u,v,ux,uy,vx,vy,lapu,lapv)
        rhs(k) = -(u*ux + v*uy) + nu*lapu
        rhs(nint+k) = -(u*vx + v*vy) + nu*lapv
      end do
    end do
  end subroutine rhs_full

  subroutine nonlinear_full(nx, ny, t, re, delta, q, nonlin)
    integer, intent(in) :: nx,ny
    real(c_double), intent(in) :: t,re,delta,q(*)
    real(c_double), intent(out) :: nonlin(*)
    integer :: ig,jg,k,nint
    real(c_double) :: u,v,ux,uy,vx,vy,lapu,lapv
    nint=(nx-2)*(ny-2)
    do jg=2,ny-1
      do ig=2,nx-1
        k=interior_index(ig,jg,nx)
        call local_terms(q,ig,jg,nx,ny,t,re,delta,u,v,ux,uy,vx,vy,lapu,lapv)
        nonlin(k) = -(u*ux + v*uy)
        nonlin(nint+k) = -(u*vx + v*vy)
      end do
    end do
  end subroutine nonlinear_full

  subroutine residual_full(nx,ny,dt,tnew,re,delta,qnew,qold,res)
    integer,intent(in)::nx,ny
    real(c_double),intent(in)::dt,tnew,re,delta,qnew(*),qold(*)
    real(c_double),intent(out)::res(*)
    integer::nstate,i
    real(c_double),allocatable::rhs(:)
    nstate=2*(nx-2)*(ny-2)
    allocate(rhs(nstate))
    call rhs_full(nx,ny,tnew,re,delta,qnew,rhs)
    do i=1,nstate
      res(i)=qnew(i)-qold(i)-dt*rhs(i)
    end do
    deallocate(rhs)
  end subroutine residual_full

  subroutine jacobian_vec(nx,ny,dt,tnew,re,delta,q,w,jw)
    integer,intent(in)::nx,ny
    real(c_double),intent(in)::dt,tnew,re,delta,q(*),w(*)
    real(c_double),intent(out)::jw(*)
    integer::ig,jg,k,nint
    real(c_double)::u,v,ux,uy,vx,vy,lapu,lapv,nu,dx,dy
    real(c_double)::wu,wv,wux,wuy,wvx,wvy,lapwu,lapwv
    real(c_double)::wl,wr,wd,wup,vl,vr,vd,vup
    nint=(nx-2)*(ny-2); nu=1.0d0/re
    dx=1.0d0/real(nx-1,c_double); dy=1.0d0/real(ny-1,c_double)
    do jg=2,ny-1
      do ig=2,nx-1
        k=interior_index(ig,jg,nx)
        call local_terms(q,ig,jg,nx,ny,tnew,re,delta,u,v,ux,uy,vx,vy,lapu,lapv)
        wu=perturb_value(w,1,ig,jg,nx,ny); wv=perturb_value(w,2,ig,jg,nx,ny)
        wl=perturb_value(w,1,ig-1,jg,nx,ny); wr=perturb_value(w,1,ig+1,jg,nx,ny)
        wd=perturb_value(w,1,ig,jg-1,nx,ny); wup=perturb_value(w,1,ig,jg+1,nx,ny)
        wux=(wr-wl)/(2.0d0*dx); wuy=(wup-wd)/(2.0d0*dy)
        lapwu=(wr-2.0d0*wu+wl)/(dx*dx)+(wup-2.0d0*wu+wd)/(dy*dy)
        vl=perturb_value(w,2,ig-1,jg,nx,ny); vr=perturb_value(w,2,ig+1,jg,nx,ny)
        vd=perturb_value(w,2,ig,jg-1,nx,ny); vup=perturb_value(w,2,ig,jg+1,nx,ny)
        wvx=(vr-vl)/(2.0d0*dx); wvy=(vup-vd)/(2.0d0*dy)
        lapwv=(vr-2.0d0*wv+vl)/(dx*dx)+(vup-2.0d0*wv+vd)/(dy*dy)
        jw(k)=wu-dt*(-(wu*ux+u*wux+wv*uy+v*wuy)+nu*lapwu)
        jw(nint+k)=wv-dt*(-(wu*vx+u*wvx+wv*vy+v*wvy)+nu*lapwv)
      end do
    end do
  end subroutine jacobian_vec

  subroutine apply_block_precond(nx,ny,dt,tnew,re,delta,q,r,z)
    integer,intent(in)::nx,ny
    real(c_double),intent(in)::dt,tnew,re,delta,q(*),r(*)
    real(c_double),intent(out)::z(*)
    integer::ig,jg,k,nint
    real(c_double)::u,v,ux,uy,vx,vy,lapu,lapv,nu,dx,dy,a,b,c,d,det
    nint=(nx-2)*(ny-2); nu=1.0d0/re
    dx=1.0d0/real(nx-1,c_double); dy=1.0d0/real(ny-1,c_double)
    do jg=2,ny-1
      do ig=2,nx-1
        k=interior_index(ig,jg,nx)
        call local_terms(q,ig,jg,nx,ny,tnew,re,delta,u,v,ux,uy,vx,vy,lapu,lapv)
        a=1.0d0+dt*(ux+2.0d0*nu*(1.0d0/(dx*dx)+1.0d0/(dy*dy)))
        b=dt*uy
        c=dt*vx
        d=1.0d0+dt*(vy+2.0d0*nu*(1.0d0/(dx*dx)+1.0d0/(dy*dy)))
        det=a*d-b*c
        if(abs(det)<1.0d-14) then
          z(k)=r(k)/a; z(nint+k)=r(nint+k)/d
        else
          z(k)=(d*r(k)-b*r(nint+k))/det
          z(nint+k)=(-c*r(k)+a*r(nint+k))/det
        end if
      end do
    end do
  end subroutine apply_block_precond

  pure real(c_double) function dotv(a,b,n) result(s)
    integer,intent(in)::n
    real(c_double),intent(in)::a(n),b(n)
    integer::i
    s=0.0d0
    do i=1,n; s=s+a(i)*b(i); end do
  end function dotv

  pure real(c_double) function norm2v(a,n) result(s)
    integer,intent(in)::n
    real(c_double),intent(in)::a(n)
    s=sqrt(max(dotv(a,a,n),0.0d0))
  end function norm2v

  subroutine bicgstab_solve(nx,ny,dt,tnew,re,delta,q,b,x,tol,maxit,info)
    integer,intent(in)::nx,ny,maxit
    real(c_double),intent(in)::dt,tnew,re,delta,q(*),b(*),tol
    real(c_double),intent(out)::x(*)
    integer,intent(out)::info
    integer::n,i,it
    real(c_double)::rho,rho_old,alpha,omega,beta,den,bnorm
    real(c_double),allocatable::r(:),r0(:),p(:),v(:),s(:),t(:),ph(:),sh(:),ax(:)
    n=2*(nx-2)*(ny-2)
    allocate(r(n),r0(n),p(n),v(n),s(n),t(n),ph(n),sh(n),ax(n))
    x(1:n)=0.0d0
    call jacobian_vec(nx,ny,dt,tnew,re,delta,q,x,ax)
    r(1:n)=b(1:n)-ax(1:n); r0=r; p=0.0d0; v=0.0d0
    rho_old=1.0d0; alpha=1.0d0; omega=1.0d0
    bnorm=max(norm2v(b,n),1.0d-30)
    if(norm2v(r,n)/bnorm<tol) then; info=0; deallocate(r,r0,p,v,s,t,ph,sh,ax); return; end if
    info=1
    do it=1,maxit
      rho=dotv(r0,r,n)
      if(abs(rho)<1.0d-30) exit
      if(it==1) then
        p=r
      else
        beta=(rho/rho_old)*(alpha/omega)
        p=r+beta*(p-omega*v)
      end if
      call apply_block_precond(nx,ny,dt,tnew,re,delta,q,p,ph)
      call jacobian_vec(nx,ny,dt,tnew,re,delta,q,ph,v)
      den=dotv(r0,v,n); if(abs(den)<1.0d-30) exit
      alpha=rho/den
      s=r-alpha*v
      if(norm2v(s,n)/bnorm<tol) then
        x(1:n)=x(1:n)+alpha*ph(1:n); info=0; exit
      end if
      call apply_block_precond(nx,ny,dt,tnew,re,delta,q,s,sh)
      call jacobian_vec(nx,ny,dt,tnew,re,delta,q,sh,t)
      den=dotv(t,t,n); if(abs(den)<1.0d-30) exit
      omega=dotv(t,s,n)/den
      x(1:n)=x(1:n)+alpha*ph(1:n)+omega*sh(1:n)
      r=s-omega*t
      if(norm2v(r,n)/bnorm<tol) then; info=0; exit; end if
      if(abs(omega)<1.0d-30) exit
      rho_old=rho
    end do
    deallocate(r,r0,p,v,s,t,ph,sh,ax)
  end subroutine bicgstab_solve

  subroutine newton_step(nx,ny,dt,tnew,re,delta,qold,qnew,newton_tol,newton_max,lin_tol,lin_max,status)
    integer,intent(in)::nx,ny,newton_max,lin_max
    real(c_double),intent(in)::dt,tnew,re,delta,qold(*),newton_tol,lin_tol
    real(c_double),intent(inout)::qnew(*)
    integer,intent(out)::status
    integer::n,it,linfo,ls
    real(c_double)::rn,rntrial,lambda
    real(c_double),allocatable::r(:),b(:),dq(:),qtrial(:),rtrial(:)
    n=2*(nx-2)*(ny-2)
    allocate(r(n),b(n),dq(n),qtrial(n),rtrial(n))
    status=1
    do it=1,newton_max
      call residual_full(nx,ny,dt,tnew,re,delta,qnew,qold,r)
      rn=norm2v(r,n)/sqrt(real(n,c_double))
      if(rn<newton_tol) then; status=0; exit; end if
      b=-r
      call bicgstab_solve(nx,ny,dt,tnew,re,delta,qnew,b,dq,lin_tol,lin_max,linfo)
      if(linfo/=0) then
        ! Still attempt a damped update; BiCGSTAB often produces a useful inexact Newton step.
      end if
      lambda=1.0d0
      do ls=1,10
        qtrial(1:n)=qnew(1:n)+lambda*dq(1:n)
        call residual_full(nx,ny,dt,tnew,re,delta,qtrial,qold,rtrial)
        rntrial=norm2v(rtrial,n)/sqrt(real(n,c_double))
        if(rntrial < rn) exit
        lambda=0.5d0*lambda
      end do
      qnew(1:n)=qtrial(1:n)
    end do
    if(status/=0) then
      call residual_full(nx,ny,dt,tnew,re,delta,qnew,qold,r)
      if(norm2v(r,n)/sqrt(real(n,c_double)) < 10.0d0*newton_tol) status=0
    end if
    deallocate(r,b,dq,qtrial,rtrial)
  end subroutine newton_step

  subroutine solve_transient(nx,ny,nsteps,dt,re,delta,stride,snaps,times,maxsnaps,nsnaps, &
                             newton_tol,newton_max,lin_tol,lin_max,status)
    integer,intent(in)::nx,ny,nsteps,stride,maxsnaps,newton_max,lin_max
    real(c_double),intent(in)::dt,re,delta,newton_tol,lin_tol
    real(c_double),intent(out)::snaps(*),times(*)
    integer,intent(out)::nsnaps,status
    integer::nstate,n,i,st,step_status
    real(c_double)::tnew
    real(c_double),allocatable::qold(:),qnew(:)
    nstate=2*(nx-2)*(ny-2)
    allocate(qold(nstate),qnew(nstate))
    call exact_state(nx,ny,0.0d0,re,delta,qold)
    nsnaps=1; times(1)=0.0d0
    do i=1,nstate; snaps(i)=qold(i); end do
    status=0
    do n=1,nsteps
      tnew=real(n,c_double)*dt
      qnew=qold
      call newton_step(nx,ny,dt,tnew,re,delta,qold,qnew,newton_tol,newton_max,lin_tol,lin_max,step_status)
      if(step_status/=0) then; status=n; exit; end if
      qold=qnew
      if(mod(n,stride)==0 .or. n==nsteps) then
        if(nsnaps>=maxsnaps) then; status=-2; exit; end if
        nsnaps=nsnaps+1; times(nsnaps)=tnew
        st=(nsnaps-1)*nstate
        do i=1,nstate; snaps(st+i)=qold(i); end do
      end if
    end do
    deallocate(qold,qnew)
  end subroutine solve_transient



  subroutine newton_residual_snapshots(nx,ny,dt,tnew,re,delta,qold,res_snaps,maxres,nres, &
                                       newton_tol,newton_max,lin_tol,lin_max,status)
    integer,intent(in)::nx,ny,maxres,newton_max,lin_max
    real(c_double),intent(in)::dt,tnew,re,delta,qold(*),newton_tol,lin_tol
    real(c_double),intent(out)::res_snaps(*)
    integer,intent(out)::nres,status
    integer::n,it,linfo,ls,off,i
    real(c_double)::rn,rntrial,lambda
    real(c_double),allocatable::r(:),b(:),dq(:),qnew(:),qtrial(:),rtrial(:)
    n=2*(nx-2)*(ny-2)
    allocate(r(n),b(n),dq(n),qnew(n),qtrial(n),rtrial(n))
    qnew(1:n)=qold(1:n); nres=0; status=1
    do it=1,newton_max
      call residual_full(nx,ny,dt,tnew,re,delta,qnew,qold,r)
      rn=norm2v(r,n)/sqrt(real(n,c_double))
      if(rn<newton_tol) then; status=0; exit; end if
      if(nres < maxres) then
        off=nres*n
        do i=1,n; res_snaps(off+i)=r(i); end do
        nres=nres+1
      end if
      b(1:n)=-r(1:n)
      call bicgstab_solve(nx,ny,dt,tnew,re,delta,qnew,b,dq,lin_tol,lin_max,linfo)
      lambda=1.0d0
      do ls=1,10
        qtrial(1:n)=qnew(1:n)+lambda*dq(1:n)
        call residual_full(nx,ny,dt,tnew,re,delta,qtrial,qold,rtrial)
        rntrial=norm2v(rtrial,n)/sqrt(real(n,c_double))
        if(rntrial < rn) exit
        lambda=0.5d0*lambda
      end do
      qnew(1:n)=qtrial(1:n)
    end do
    if(status/=0) then
      call residual_full(nx,ny,dt,tnew,re,delta,qnew,qold,r)
      if(norm2v(r,n)/sqrt(real(n,c_double)) < 10.0d0*newton_tol) status=0
    end if
    deallocate(r,b,dq,qnew,qtrial,rtrial)
  end subroutine newton_residual_snapshots

  pure real(c_double) function reduced_interior_value(qref,Phi,nstate,r,a,row) result(val)
    integer,intent(in)::nstate,r,row
    real(c_double),intent(in)::qref(*),Phi(*),a(*)
    integer::k
    val=qref(row)
    do k=1,r
      val=val+Phi(row+(k-1)*nstate)*a(k)
    end do
  end function reduced_interior_value

  pure real(c_double) function reduced_state_value(qref,Phi,nstate,r,a,comp,ig,jg,nx,ny,t,re,delta) result(val)
    integer,intent(in)::nstate,r,comp,ig,jg,nx,ny
    real(c_double),intent(in)::qref(*),Phi(*),a(*),t,re,delta
    integer::nint,row
    if(ig==1 .or. ig==nx .or. jg==1 .or. jg==ny) then
      val=boundary_value(comp,ig,jg,nx,ny,t,re,delta)
    else
      nint=(nx-2)*(ny-2); row=interior_index(ig,jg,nx)
      if(comp==2) row=nint+row
      val=reduced_interior_value(qref,Phi,nstate,r,a,row)
    end if
  end function reduced_state_value

  subroutine eq_to_location(eq0,nx,ny,comp,ig,jg,row)
    integer,intent(in)::eq0,nx,ny
    integer,intent(out)::comp,ig,jg,row
    integer::nint,k0,nxi
    nint=(nx-2)*(ny-2); nxi=nx-2
    if(eq0<nint) then; comp=1; k0=eq0; row=eq0+1
    else; comp=2; k0=eq0-nint; row=eq0+1; end if
    jg=k0/nxi+2; ig=mod(k0,nxi)+2
  end subroutine eq_to_location

  subroutine reduced_local_terms(qref,Phi,nstate,r,a,ig,jg,nx,ny,t,re,delta, &
                                 u,v,ux,uy,vx,vy,lapu,lapv)
    integer,intent(in)::nstate,r,ig,jg,nx,ny
    real(c_double),intent(in)::qref(*),Phi(*),a(*),t,re,delta
    real(c_double),intent(out)::u,v,ux,uy,vx,vy,lapu,lapv
    real(c_double)::dx,dy,ulm,urp,udm,uup,vlm,vrp,vdm,vup
    dx=1.0d0/real(nx-1,c_double); dy=1.0d0/real(ny-1,c_double)
    u=reduced_state_value(qref,Phi,nstate,r,a,1,ig,jg,nx,ny,t,re,delta)
    v=reduced_state_value(qref,Phi,nstate,r,a,2,ig,jg,nx,ny,t,re,delta)
    ulm=reduced_state_value(qref,Phi,nstate,r,a,1,ig-1,jg,nx,ny,t,re,delta)
    urp=reduced_state_value(qref,Phi,nstate,r,a,1,ig+1,jg,nx,ny,t,re,delta)
    udm=reduced_state_value(qref,Phi,nstate,r,a,1,ig,jg-1,nx,ny,t,re,delta)
    uup=reduced_state_value(qref,Phi,nstate,r,a,1,ig,jg+1,nx,ny,t,re,delta)
    vlm=reduced_state_value(qref,Phi,nstate,r,a,2,ig-1,jg,nx,ny,t,re,delta)
    vrp=reduced_state_value(qref,Phi,nstate,r,a,2,ig+1,jg,nx,ny,t,re,delta)
    vdm=reduced_state_value(qref,Phi,nstate,r,a,2,ig,jg-1,nx,ny,t,re,delta)
    vup=reduced_state_value(qref,Phi,nstate,r,a,2,ig,jg+1,nx,ny,t,re,delta)
    ux=(urp-ulm)/(2.0d0*dx); uy=(uup-udm)/(2.0d0*dy)
    vx=(vrp-vlm)/(2.0d0*dx); vy=(vup-vdm)/(2.0d0*dy)
    lapu=(urp-2.0d0*u+ulm)/(dx*dx)+(uup-2.0d0*u+udm)/(dy*dy)
    lapv=(vrp-2.0d0*v+vlm)/(dx*dx)+(vup-2.0d0*v+vdm)/(dy*dy)
  end subroutine reduced_local_terms

  subroutine sample_nonlinear_reduced(nx,ny,t,re,delta,qref,Phi,r,a,nsamp,eqids,out)
    integer,intent(in)::nx,ny,r,nsamp,eqids(*)
    real(c_double),intent(in)::t,re,delta,qref(*),Phi(*),a(*)
    real(c_double),intent(out)::out(*)
    integer::s,comp,ig,jg,row,nstate
    real(c_double)::u,v,ux,uy,vx,vy,lapu,lapv
    nstate=2*(nx-2)*(ny-2)
    do s=1,nsamp
      call eq_to_location(eqids(s),nx,ny,comp,ig,jg,row)
      call reduced_local_terms(qref,Phi,nstate,r,a,ig,jg,nx,ny,t,re,delta,u,v,ux,uy,vx,vy,lapu,lapv)
      if(comp==1) then; out(s)=-(u*ux+v*uy)
      else; out(s)=-(u*vx+v*vy); end if
    end do
  end subroutine sample_nonlinear_reduced

  subroutine sample_residual_reduced(nx,ny,dt,tnew,re,delta,qref,Phi,r,anew,aold,nsamp,eqids,out)
    integer,intent(in)::nx,ny,r,nsamp,eqids(*)
    real(c_double),intent(in)::dt,tnew,re,delta,qref(*),Phi(*),anew(*),aold(*)
    real(c_double),intent(out)::out(*)
    integer::s,comp,ig,jg,row,nstate
    real(c_double)::u,v,ux,uy,vx,vy,lapu,lapv,nu,qnewv,qoldv,rhs
    nstate=2*(nx-2)*(ny-2); nu=1.0d0/re
    do s=1,nsamp
      call eq_to_location(eqids(s),nx,ny,comp,ig,jg,row)
      call reduced_local_terms(qref,Phi,nstate,r,anew,ig,jg,nx,ny,tnew,re,delta,u,v,ux,uy,vx,vy,lapu,lapv)
      qnewv=reduced_interior_value(qref,Phi,nstate,r,anew,row)
      qoldv=reduced_interior_value(qref,Phi,nstate,r,aold,row)
      if(comp==1) then; rhs=-(u*ux+v*uy)+nu*lapu
      else; rhs=-(u*vx+v*vy)+nu*lapv; end if
      out(s)=qnewv-qoldv-dt*rhs
    end do
  end subroutine sample_residual_reduced

  pure real(c_double) function basis_value(Phi,nstate,r,k,comp,ig,jg,nx,ny) result(val)
    integer,intent(in)::nstate,r,k,comp,ig,jg,nx,ny
    real(c_double),intent(in)::Phi(*)
    integer::nint,row
    if(ig==1 .or. ig==nx .or. jg==1 .or. jg==ny) then; val=0.0d0; return; end if
    nint=(nx-2)*(ny-2); row=interior_index(ig,jg,nx)
    if(comp==2) row=nint+row
    val=Phi(row+(k-1)*nstate)
  end function basis_value

  subroutine sample_jacobian_basis(nx,ny,dt,tnew,re,delta,qref,Phi,r,a,nsamp,eqids,Jout)
    integer,intent(in)::nx,ny,r,nsamp,eqids(*)
    real(c_double),intent(in)::dt,tnew,re,delta,qref(*),Phi(*),a(*)
    real(c_double),intent(out)::Jout(*)
    integer::s,k,comp,ig,jg,row,nstate
    real(c_double)::u,v,ux,uy,vx,vy,lapu,lapv,nu,dx,dy
    real(c_double)::wu,wv,wl,wr,wd,wup,vl,vr,vd,vup,wux,wuy,wvx,wvy,lapwu,lapwv,drhs
    nstate=2*(nx-2)*(ny-2); nu=1.0d0/re
    dx=1.0d0/real(nx-1,c_double); dy=1.0d0/real(ny-1,c_double)
    do s=1,nsamp
      call eq_to_location(eqids(s),nx,ny,comp,ig,jg,row)
      call reduced_local_terms(qref,Phi,nstate,r,a,ig,jg,nx,ny,tnew,re,delta,u,v,ux,uy,vx,vy,lapu,lapv)
      do k=1,r
        wu=basis_value(Phi,nstate,r,k,1,ig,jg,nx,ny); wv=basis_value(Phi,nstate,r,k,2,ig,jg,nx,ny)
        wl=basis_value(Phi,nstate,r,k,1,ig-1,jg,nx,ny); wr=basis_value(Phi,nstate,r,k,1,ig+1,jg,nx,ny)
        wd=basis_value(Phi,nstate,r,k,1,ig,jg-1,nx,ny); wup=basis_value(Phi,nstate,r,k,1,ig,jg+1,nx,ny)
        wux=(wr-wl)/(2.0d0*dx); wuy=(wup-wd)/(2.0d0*dy)
        lapwu=(wr-2.0d0*wu+wl)/(dx*dx)+(wup-2.0d0*wu+wd)/(dy*dy)
        vl=basis_value(Phi,nstate,r,k,2,ig-1,jg,nx,ny); vr=basis_value(Phi,nstate,r,k,2,ig+1,jg,nx,ny)
        vd=basis_value(Phi,nstate,r,k,2,ig,jg-1,nx,ny); vup=basis_value(Phi,nstate,r,k,2,ig,jg+1,nx,ny)
        wvx=(vr-vl)/(2.0d0*dx); wvy=(vup-vd)/(2.0d0*dy)
        lapwv=(vr-2.0d0*wv+vl)/(dx*dx)+(vup-2.0d0*wv+vd)/(dy*dy)
        if(comp==1) then
          drhs=-(wu*ux+u*wux+wv*uy+v*wuy)+nu*lapwu
        else
          drhs=-(wu*vx+u*wvx+wv*vy+v*wvy)+nu*lapwv
        end if
        Jout(s+(k-1)*nsamp)=Phi(row+(k-1)*nstate)-dt*drhs
      end do
    end do
  end subroutine sample_jacobian_basis

  subroutine reduced_diffusion_setup(nx,ny,re,qref,Phi,r,Lr,cref)
    integer,intent(in)::nx,ny,r
    real(c_double),intent(in)::re,qref(*),Phi(*)
    real(c_double),intent(out)::Lr(*),cref(*)
    integer::nstate,nint,nxi,nyi,i,j,k,l,row,comp,ig,jg,rowL,rowR,rowD,rowU
    real(c_double)::dx,dy,nu,diag,val
    real(c_double),allocatable::Aq(:),AV(:,:)
    nxi=nx-2; nyi=ny-2; nint=nxi*nyi; nstate=2*nint
    dx=1.0d0/real(nx-1,c_double); dy=1.0d0/real(ny-1,c_double); nu=1.0d0/re
    allocate(Aq(nstate),AV(nstate,r)); Aq=0.0d0; AV=0.0d0
    diag=-2.0d0*nu*(1.0d0/(dx*dx)+1.0d0/(dy*dy))
    do comp=1,2
      do j=1,nyi
        jg=j+1
        do i=1,nxi
          ig=i+1; row=(j-1)*nxi+i; if(comp==2) row=nint+row
          Aq(row)=diag*qref(row)
          do k=1,r; AV(row,k)=diag*Phi(row+(k-1)*nstate); end do
          if(i>1) then
            rowL=row-1; Aq(row)=Aq(row)+nu/(dx*dx)*qref(rowL)
            do k=1,r; AV(row,k)=AV(row,k)+nu/(dx*dx)*Phi(rowL+(k-1)*nstate); end do
          end if
          if(i<nxi) then
            rowR=row+1; Aq(row)=Aq(row)+nu/(dx*dx)*qref(rowR)
            do k=1,r; AV(row,k)=AV(row,k)+nu/(dx*dx)*Phi(rowR+(k-1)*nstate); end do
          end if
          if(j>1) then
            rowD=row-nxi; Aq(row)=Aq(row)+nu/(dy*dy)*qref(rowD)
            do k=1,r; AV(row,k)=AV(row,k)+nu/(dy*dy)*Phi(rowD+(k-1)*nstate); end do
          end if
          if(j<nyi) then
            rowU=row+nxi; Aq(row)=Aq(row)+nu/(dy*dy)*qref(rowU)
            do k=1,r; AV(row,k)=AV(row,k)+nu/(dy*dy)*Phi(rowU+(k-1)*nstate); end do
          end if
        end do
      end do
    end do
    do k=1,r
      cref(k)=0.0d0
      do row=1,nstate; cref(k)=cref(k)+Phi(row+(k-1)*nstate)*Aq(row); end do
      do l=1,r
        val=0.0d0
        do row=1,nstate; val=val+Phi(row+(k-1)*nstate)*AV(row,l); end do
        Lr(k+(l-1)*r)=val
      end do
    end do
    deallocate(Aq,AV)
  end subroutine reduced_diffusion_setup

  subroutine reduced_diffusion_boundary(nx,ny,t,re,delta,Phi,r,br)
    integer,intent(in)::nx,ny,r
    real(c_double),intent(in)::t,re,delta,Phi(*)
    real(c_double),intent(out)::br(*)
    integer::nint,nstate,nxi,nyi,i,j,k,row,comp,ig,jg
    real(c_double)::dx,dy,nu,bval,coeff
    nxi=nx-2; nyi=ny-2; nint=nxi*nyi; nstate=2*nint
    dx=1.0d0/real(nx-1,c_double); dy=1.0d0/real(ny-1,c_double); nu=1.0d0/re
    do k=1,r; br(k)=0.0d0; end do
    do comp=1,2
      do j=1,nyi
        jg=j+1
        do i=1,nxi
          ig=i+1; row=(j-1)*nxi+i; if(comp==2) row=nint+row
          if(ig==2) then
            bval=boundary_value(comp,1,jg,nx,ny,t,re,delta); coeff=nu/(dx*dx)
            do k=1,r; br(k)=br(k)+Phi(row+(k-1)*nstate)*coeff*bval; end do
          end if
          if(ig==nx-1) then
            bval=boundary_value(comp,nx,jg,nx,ny,t,re,delta); coeff=nu/(dx*dx)
            do k=1,r; br(k)=br(k)+Phi(row+(k-1)*nstate)*coeff*bval; end do
          end if
          if(jg==2) then
            bval=boundary_value(comp,ig,1,nx,ny,t,re,delta); coeff=nu/(dy*dy)
            do k=1,r; br(k)=br(k)+Phi(row+(k-1)*nstate)*coeff*bval; end do
          end if
          if(jg==ny-1) then
            bval=boundary_value(comp,ig,ny,nx,ny,t,re,delta); coeff=nu/(dy*dy)
            do k=1,r; br(k)=br(k)+Phi(row+(k-1)*nstate)*coeff*bval; end do
          end if
        end do
      end do
    end do
  end subroutine reduced_diffusion_boundary

end module burgers_core
