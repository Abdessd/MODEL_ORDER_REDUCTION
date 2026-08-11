module periodic_burgers_core
  use iso_c_binding, only: c_double, c_int
  implicit none
  private
  public :: periodic_initial_state, periodic_rhs_full, periodic_nonlinear_full, periodic_residual_full
  public :: periodic_solve_transient, periodic_sample_nonlinear_reduced
  public :: periodic_sample_residual_reduced, periodic_sample_jacobian_basis
  public :: periodic_reduced_diffusion_setup, periodic_newton_residual_snapshots
contains

  pure integer function pidx(i,j,nx) result(k)
    integer,intent(in)::i,j,nx
    k=(j-1)*nx+i
  end function pidx

  pure integer function wrap(i,n) result(ii)
    integer,intent(in)::i,n
    ii=modulo(i-1,n)+1
  end function wrap

  subroutine periodic_initial_state(nx,ny,phase,q)
    integer,intent(in)::nx,ny
    real(c_double),intent(in)::phase
    real(c_double),intent(out)::q(*)
    integer::i,j,k,ncell
    real(c_double)::x,y,pi
    pi=acos(-1.0d0); ncell=nx*ny
    do j=1,ny
      y=2.0d0*pi*real(j-1,c_double)/real(ny,c_double)
      do i=1,nx
        x=2.0d0*pi*real(i-1,c_double)/real(nx,c_double)
        k=pidx(i,j,nx)
        q(k)=sin(x+phase)+0.50d0*sin(2.0d0*y-phase)+0.25d0*sin(x+y+0.5d0*phase)
        q(ncell+k)=-sin(y-phase)+0.50d0*sin(2.0d0*x+phase)-0.25d0*sin(x-y-phase)
      end do
    end do
  end subroutine periodic_initial_state

  pure real(c_double) function qval(q,comp,i,j,nx,ny) result(v)
    real(c_double),intent(in)::q(*)
    integer,intent(in)::comp,i,j,nx,ny
    integer::ii,jj,row,ncell
    ii=wrap(i,nx); jj=wrap(j,ny); ncell=nx*ny
    row=pidx(ii,jj,nx); if(comp==2) row=ncell+row
    v=q(row)
  end function qval

  pure real(c_double) function wval(w,comp,i,j,nx,ny) result(v)
    real(c_double),intent(in)::w(*)
    integer,intent(in)::comp,i,j,nx,ny
    integer::ii,jj,row,ncell
    ii=wrap(i,nx); jj=wrap(j,ny); ncell=nx*ny
    row=pidx(ii,jj,nx); if(comp==2) row=ncell+row
    v=w(row)
  end function wval

  subroutine local_terms(q,i,j,nx,ny,u,v,ux,uy,vx,vy,lapu,lapv)
    real(c_double),intent(in)::q(*)
    integer,intent(in)::i,j,nx,ny
    real(c_double),intent(out)::u,v,ux,uy,vx,vy,lapu,lapv
    real(c_double)::dx,dy,pi,ul,ur,ud,uu,vl,vr,vd,vu
    pi=acos(-1.0d0); dx=2.0d0*pi/real(nx,c_double); dy=2.0d0*pi/real(ny,c_double)
    u=qval(q,1,i,j,nx,ny); v=qval(q,2,i,j,nx,ny)
    ul=qval(q,1,i-1,j,nx,ny); ur=qval(q,1,i+1,j,nx,ny)
    ud=qval(q,1,i,j-1,nx,ny); uu=qval(q,1,i,j+1,nx,ny)
    vl=qval(q,2,i-1,j,nx,ny); vr=qval(q,2,i+1,j,nx,ny)
    vd=qval(q,2,i,j-1,nx,ny); vu=qval(q,2,i,j+1,nx,ny)
    ux=(ur-ul)/(2.0d0*dx); uy=(uu-ud)/(2.0d0*dy)
    vx=(vr-vl)/(2.0d0*dx); vy=(vu-vd)/(2.0d0*dy)
    lapu=(ur-2.0d0*u+ul)/(dx*dx)+(uu-2.0d0*u+ud)/(dy*dy)
    lapv=(vr-2.0d0*v+vl)/(dx*dx)+(vu-2.0d0*v+vd)/(dy*dy)
  end subroutine local_terms

  subroutine periodic_rhs_full(nx,ny,nu,q,rhs)
    integer,intent(in)::nx,ny
    real(c_double),intent(in)::nu,q(*)
    real(c_double),intent(out)::rhs(*)
    integer::i,j,k,ncell
    real(c_double)::u,v,ux,uy,vx,vy,lapu,lapv
    ncell=nx*ny
    do j=1,ny
      do i=1,nx
        k=pidx(i,j,nx)
        call local_terms(q,i,j,nx,ny,u,v,ux,uy,vx,vy,lapu,lapv)
        rhs(k)=-(u*ux+v*uy)+nu*lapu
        rhs(ncell+k)=-(u*vx+v*vy)+nu*lapv
      end do
    end do
  end subroutine periodic_rhs_full

  subroutine periodic_nonlinear_full(nx,ny,q,nl)
    integer,intent(in)::nx,ny
    real(c_double),intent(in)::q(*)
    real(c_double),intent(out)::nl(*)
    integer::i,j,k,ncell
    real(c_double)::u,v,ux,uy,vx,vy,lapu,lapv
    ncell=nx*ny
    do j=1,ny
      do i=1,nx
        k=pidx(i,j,nx)
        call local_terms(q,i,j,nx,ny,u,v,ux,uy,vx,vy,lapu,lapv)
        nl(k)=-(u*ux+v*uy)
        nl(ncell+k)=-(u*vx+v*vy)
      end do
    end do
  end subroutine periodic_nonlinear_full

  subroutine periodic_residual_full(nx,ny,dt,nu,qnew,qold,res)
    integer,intent(in)::nx,ny
    real(c_double),intent(in)::dt,nu,qnew(*),qold(*)
    real(c_double),intent(out)::res(*)
    integer::nstate,i
    real(c_double),allocatable::rhs(:)
    nstate=2*nx*ny; allocate(rhs(nstate))
    call periodic_rhs_full(nx,ny,nu,qnew,rhs)
    do i=1,nstate
      res(i)=qnew(i)-qold(i)-dt*rhs(i)
    end do
    deallocate(rhs)
  end subroutine periodic_residual_full

  subroutine jacobian_vec(nx,ny,dt,nu,q,w,jw)
    integer,intent(in)::nx,ny
    real(c_double),intent(in)::dt,nu,q(*),w(*)
    real(c_double),intent(out)::jw(*)
    integer::i,j,k,ncell
    real(c_double)::u,v,ux,uy,vx,vy,lapu,lapv,pi,dx,dy
    real(c_double)::wu,wv,wl,wr,wd,wup,vl,vr,vd,vup,wux,wuy,wvx,wvy,lapwu,lapwv
    pi=acos(-1.0d0); dx=2.0d0*pi/real(nx,c_double); dy=2.0d0*pi/real(ny,c_double); ncell=nx*ny
    do j=1,ny
      do i=1,nx
        k=pidx(i,j,nx)
        call local_terms(q,i,j,nx,ny,u,v,ux,uy,vx,vy,lapu,lapv)
        wu=wval(w,1,i,j,nx,ny); wv=wval(w,2,i,j,nx,ny)
        wl=wval(w,1,i-1,j,nx,ny); wr=wval(w,1,i+1,j,nx,ny)
        wd=wval(w,1,i,j-1,nx,ny); wup=wval(w,1,i,j+1,nx,ny)
        wux=(wr-wl)/(2.0d0*dx); wuy=(wup-wd)/(2.0d0*dy)
        lapwu=(wr-2.0d0*wu+wl)/(dx*dx)+(wup-2.0d0*wu+wd)/(dy*dy)
        vl=wval(w,2,i-1,j,nx,ny); vr=wval(w,2,i+1,j,nx,ny)
        vd=wval(w,2,i,j-1,nx,ny); vup=wval(w,2,i,j+1,nx,ny)
        wvx=(vr-vl)/(2.0d0*dx); wvy=(vup-vd)/(2.0d0*dy)
        lapwv=(vr-2.0d0*wv+vl)/(dx*dx)+(vup-2.0d0*wv+vd)/(dy*dy)
        jw(k)=wu-dt*(-(wu*ux+u*wux+wv*uy+v*wuy)+nu*lapwu)
        jw(ncell+k)=wv-dt*(-(wu*vx+u*wvx+wv*vy+v*wvy)+nu*lapwv)
      end do
    end do
  end subroutine jacobian_vec

  pure real(c_double) function dotv(a,b,n) result(s)
    integer,intent(in)::n
    real(c_double),intent(in)::a(n),b(n)
    integer::i
    s=0.0d0; do i=1,n; s=s+a(i)*b(i); end do
  end function dotv

  pure real(c_double) function norm2v(a,n) result(s)
    integer,intent(in)::n
    real(c_double),intent(in)::a(n)
    s=sqrt(max(dotv(a,a,n),0.0d0))
  end function norm2v

  subroutine apply_block_precond(nx,ny,dt,nu,q,r,z)
    integer,intent(in)::nx,ny
    real(c_double),intent(in)::dt,nu,q(*),r(*)
    real(c_double),intent(out)::z(*)
    integer::i,j,k,ncell
    real(c_double)::u,v,ux,uy,vx,vy,lapu,lapv,pi,dx,dy,a,b,c,d,det
    pi=acos(-1.0d0); dx=2.0d0*pi/real(nx,c_double); dy=2.0d0*pi/real(ny,c_double); ncell=nx*ny
    do j=1,ny
      do i=1,nx
        k=pidx(i,j,nx)
        call local_terms(q,i,j,nx,ny,u,v,ux,uy,vx,vy,lapu,lapv)
        a=1.0d0+dt*(ux+2.0d0*nu*(1.0d0/(dx*dx)+1.0d0/(dy*dy)))
        b=dt*uy; c=dt*vx
        d=1.0d0+dt*(vy+2.0d0*nu*(1.0d0/(dx*dx)+1.0d0/(dy*dy)))
        det=a*d-b*c
        if(abs(det)<1.0d-14) then
          z(k)=r(k)/a; z(ncell+k)=r(ncell+k)/d
        else
          z(k)=(d*r(k)-b*r(ncell+k))/det
          z(ncell+k)=(-c*r(k)+a*r(ncell+k))/det
        end if
      end do
    end do
  end subroutine apply_block_precond

  subroutine bicgstab_solve(nx,ny,dt,nu,q,b,x,tol,maxit,info)
    integer,intent(in)::nx,ny,maxit
    real(c_double),intent(in)::dt,nu,q(*),b(*),tol
    real(c_double),intent(out)::x(*)
    integer,intent(out)::info
    integer::n,it
    real(c_double)::rho,rho_old,alpha,omega,beta,den,bnorm
    real(c_double),allocatable::r(:),r0(:),p(:),v(:),s(:),t(:),ph(:),sh(:),ax(:)
    n=2*nx*ny; allocate(r(n),r0(n),p(n),v(n),s(n),t(n),ph(n),sh(n),ax(n))
    x(1:n)=0.0d0; call jacobian_vec(nx,ny,dt,nu,q,x,ax)
    r=b(1:n)-ax; r0=r; p=0.0d0; v=0.0d0
    rho_old=1.0d0; alpha=1.0d0; omega=1.0d0
    bnorm=max(norm2v(b,n),1.0d-30); info=1
    if(norm2v(r,n)/bnorm<tol) then; info=0; deallocate(r,r0,p,v,s,t,ph,sh,ax); return; end if
    do it=1,maxit
      rho=dotv(r0,r,n); if(abs(rho)<1.0d-30) exit
      if(it==1) then; p=r
      else; beta=(rho/rho_old)*(alpha/omega); p=r+beta*(p-omega*v); end if
      call apply_block_precond(nx,ny,dt,nu,q,p,ph)
      call jacobian_vec(nx,ny,dt,nu,q,ph,v)
      den=dotv(r0,v,n); if(abs(den)<1.0d-30) exit
      alpha=rho/den; s=r-alpha*v
      if(norm2v(s,n)/bnorm<tol) then; x(1:n)=x(1:n)+alpha*ph; info=0; exit; end if
      call apply_block_precond(nx,ny,dt,nu,q,s,sh)
      call jacobian_vec(nx,ny,dt,nu,q,sh,t)
      den=dotv(t,t,n); if(abs(den)<1.0d-30) exit
      omega=dotv(t,s,n)/den; x(1:n)=x(1:n)+alpha*ph+omega*sh
      r=s-omega*t
      if(norm2v(r,n)/bnorm<tol) then; info=0; exit; end if
      if(abs(omega)<1.0d-30) exit
      rho_old=rho
    end do
    deallocate(r,r0,p,v,s,t,ph,sh,ax)
  end subroutine bicgstab_solve

  subroutine newton_step(nx,ny,dt,nu,qold,qnew,newton_tol,newton_max,lin_tol,lin_max,status)
    integer,intent(in)::nx,ny,newton_max,lin_max
    real(c_double),intent(in)::dt,nu,qold(*),newton_tol,lin_tol
    real(c_double),intent(inout)::qnew(*)
    integer,intent(out)::status
    integer::n,it,linfo,ls
    real(c_double)::rn,rntrial,lambda
    real(c_double),allocatable::r(:),b(:),dq(:),qtrial(:),rtrial(:)
    n=2*nx*ny; allocate(r(n),b(n),dq(n),qtrial(n),rtrial(n)); status=1
    do it=1,newton_max
      call periodic_residual_full(nx,ny,dt,nu,qnew,qold,r)
      rn=norm2v(r,n)/sqrt(real(n,c_double)); if(rn<newton_tol) then; status=0; exit; end if
      b=-r; call bicgstab_solve(nx,ny,dt,nu,qnew,b,dq,lin_tol,lin_max,linfo)
      lambda=1.0d0
      do ls=1,12
        qtrial(1:n)=qnew(1:n)+lambda*dq(1:n)
        call periodic_residual_full(nx,ny,dt,nu,qtrial,qold,rtrial)
        rntrial=norm2v(rtrial,n)/sqrt(real(n,c_double)); if(rntrial<rn) exit
        lambda=0.5d0*lambda
      end do
      qnew(1:n)=qtrial(1:n)
    end do
    if(status/=0) then
      call periodic_residual_full(nx,ny,dt,nu,qnew,qold,r)
      if(norm2v(r,n)/sqrt(real(n,c_double))<10.0d0*newton_tol) status=0
    end if
    deallocate(r,b,dq,qtrial,rtrial)
  end subroutine newton_step

  subroutine periodic_solve_transient(nx,ny,nsteps,dt,nu,phase,stride,snaps,times,maxsnaps,nsnaps, &
                                      newton_tol,newton_max,lin_tol,lin_max,status)
    integer,intent(in)::nx,ny,nsteps,stride,maxsnaps,newton_max,lin_max
    real(c_double),intent(in)::dt,nu,phase,newton_tol,lin_tol
    real(c_double),intent(out)::snaps(*),times(*)
    integer,intent(out)::nsnaps,status
    integer::nstate,n,i,off,step_status
    real(c_double),allocatable::qold(:),qnew(:)
    nstate=2*nx*ny; allocate(qold(nstate),qnew(nstate)); call periodic_initial_state(nx,ny,phase,qold)
    nsnaps=1; times(1)=0.0d0; snaps(1:nstate)=qold; status=0
    do n=1,nsteps
      qnew=qold; call newton_step(nx,ny,dt,nu,qold,qnew,newton_tol,newton_max,lin_tol,lin_max,step_status)
      if(step_status/=0) then; status=n; exit; end if
      qold=qnew
      if(mod(n,stride)==0 .or. n==nsteps) then
        if(nsnaps>=maxsnaps) then; status=-2; exit; end if
        nsnaps=nsnaps+1; times(nsnaps)=real(n,c_double)*dt; off=(nsnaps-1)*nstate
        do i=1,nstate; snaps(off+i)=qold(i); end do
      end if
    end do
    deallocate(qold,qnew)
  end subroutine periodic_solve_transient

  subroutine periodic_newton_residual_snapshots(nx,ny,dt,nu,qold,res_snaps,maxres,nres, &
                                                newton_tol,newton_max,lin_tol,lin_max,status)
    integer,intent(in)::nx,ny,maxres,newton_max,lin_max
    real(c_double),intent(in)::dt,nu,qold(*),newton_tol,lin_tol
    real(c_double),intent(out)::res_snaps(*)
    integer,intent(out)::nres,status
    integer::n,it,linfo,ls,off,i
    real(c_double)::rn,rntrial,lambda
    real(c_double),allocatable::r(:),b(:),dq(:),qnew(:),qtrial(:),rtrial(:)
    n=2*nx*ny; allocate(r(n),b(n),dq(n),qnew(n),qtrial(n),rtrial(n)); qnew(1:n)=qold(1:n); nres=0; status=1
    do it=1,newton_max
      call periodic_residual_full(nx,ny,dt,nu,qnew,qold,r)
      rn=norm2v(r,n)/sqrt(real(n,c_double)); if(rn<newton_tol) then; status=0; exit; end if
      if(nres<maxres) then; off=nres*n; do i=1,n; res_snaps(off+i)=r(i); end do; nres=nres+1; end if
      b=-r; call bicgstab_solve(nx,ny,dt,nu,qnew,b,dq,lin_tol,lin_max,linfo)
      lambda=1.0d0
      do ls=1,12
        qtrial(1:n)=qnew(1:n)+lambda*dq(1:n)
        call periodic_residual_full(nx,ny,dt,nu,qtrial,qold,rtrial)
        rntrial=norm2v(rtrial,n)/sqrt(real(n,c_double)); if(rntrial<rn) exit
        lambda=0.5d0*lambda
      end do
      qnew=qtrial
    end do
    if(status/=0) then; call periodic_residual_full(nx,ny,dt,nu,qnew,qold,r); if(norm2v(r,n)/sqrt(real(n,c_double))<10.0d0*newton_tol) status=0; end if
    deallocate(r,b,dq,qnew,qtrial,rtrial)
  end subroutine periodic_newton_residual_snapshots

  pure real(c_double) function reduced_value(qref,Phi,nstate,r,a,row) result(v)
    integer,intent(in)::nstate,r,row
    real(c_double),intent(in)::qref(*),Phi(*),a(*)
    integer::k
    v=qref(row); do k=1,r; v=v+Phi(row+(k-1)*nstate)*a(k); end do
  end function reduced_value

  pure real(c_double) function reduced_grid_value(qref,Phi,nstate,r,a,comp,i,j,nx,ny) result(v)
    integer,intent(in)::nstate,r,comp,i,j,nx,ny
    real(c_double),intent(in)::qref(*),Phi(*),a(*)
    integer::ii,jj,row,ncell
    ii=wrap(i,nx); jj=wrap(j,ny); ncell=nx*ny; row=pidx(ii,jj,nx); if(comp==2) row=ncell+row
    v=reduced_value(qref,Phi,nstate,r,a,row)
  end function reduced_grid_value

  subroutine eq_to_loc(eq0,nx,ny,comp,i,j,row)
    integer,intent(in)::eq0,nx,ny
    integer,intent(out)::comp,i,j,row
    integer::ncell,k0
    ncell=nx*ny
    if(eq0<ncell) then; comp=1; k0=eq0; row=eq0+1
    else; comp=2; k0=eq0-ncell; row=eq0+1; end if
    j=k0/nx+1; i=mod(k0,nx)+1
  end subroutine eq_to_loc

  subroutine reduced_local_terms(qref,Phi,nstate,r,a,i,j,nx,ny,u,v,ux,uy,vx,vy,lapu,lapv)
    integer,intent(in)::nstate,r,i,j,nx,ny
    real(c_double),intent(in)::qref(*),Phi(*),a(*)
    real(c_double),intent(out)::u,v,ux,uy,vx,vy,lapu,lapv
    real(c_double)::pi,dx,dy,ul,ur,ud,uu,vl,vr,vd,vu
    pi=acos(-1.0d0); dx=2.0d0*pi/real(nx,c_double); dy=2.0d0*pi/real(ny,c_double)
    u=reduced_grid_value(qref,Phi,nstate,r,a,1,i,j,nx,ny); v=reduced_grid_value(qref,Phi,nstate,r,a,2,i,j,nx,ny)
    ul=reduced_grid_value(qref,Phi,nstate,r,a,1,i-1,j,nx,ny); ur=reduced_grid_value(qref,Phi,nstate,r,a,1,i+1,j,nx,ny)
    ud=reduced_grid_value(qref,Phi,nstate,r,a,1,i,j-1,nx,ny); uu=reduced_grid_value(qref,Phi,nstate,r,a,1,i,j+1,nx,ny)
    vl=reduced_grid_value(qref,Phi,nstate,r,a,2,i-1,j,nx,ny); vr=reduced_grid_value(qref,Phi,nstate,r,a,2,i+1,j,nx,ny)
    vd=reduced_grid_value(qref,Phi,nstate,r,a,2,i,j-1,nx,ny); vu=reduced_grid_value(qref,Phi,nstate,r,a,2,i,j+1,nx,ny)
    ux=(ur-ul)/(2.0d0*dx); uy=(uu-ud)/(2.0d0*dy); vx=(vr-vl)/(2.0d0*dx); vy=(vu-vd)/(2.0d0*dy)
    lapu=(ur-2.0d0*u+ul)/(dx*dx)+(uu-2.0d0*u+ud)/(dy*dy)
    lapv=(vr-2.0d0*v+vl)/(dx*dx)+(vu-2.0d0*v+vd)/(dy*dy)
  end subroutine reduced_local_terms

  subroutine periodic_sample_nonlinear_reduced(nx,ny,qref,Phi,r,a,nsamp,eqids,out)
    integer,intent(in)::nx,ny,r,nsamp,eqids(*)
    real(c_double),intent(in)::qref(*),Phi(*),a(*)
    real(c_double),intent(out)::out(*)
    integer::s,comp,i,j,row,nstate
    real(c_double)::u,v,ux,uy,vx,vy,lapu,lapv
    nstate=2*nx*ny
    do s=1,nsamp
      call eq_to_loc(eqids(s),nx,ny,comp,i,j,row)
      call reduced_local_terms(qref,Phi,nstate,r,a,i,j,nx,ny,u,v,ux,uy,vx,vy,lapu,lapv)
      if(comp==1) then; out(s)=-(u*ux+v*uy); else; out(s)=-(u*vx+v*vy); end if
    end do
  end subroutine periodic_sample_nonlinear_reduced

  subroutine periodic_sample_residual_reduced(nx,ny,dt,nu,qref,Phi,r,anew,aold,nsamp,eqids,out)
    integer,intent(in)::nx,ny,r,nsamp,eqids(*)
    real(c_double),intent(in)::dt,nu,qref(*),Phi(*),anew(*),aold(*)
    real(c_double),intent(out)::out(*)
    integer::s,comp,i,j,row,nstate
    real(c_double)::u,v,ux,uy,vx,vy,lapu,lapv,qnewv,qoldv,rhs
    nstate=2*nx*ny
    do s=1,nsamp
      call eq_to_loc(eqids(s),nx,ny,comp,i,j,row)
      call reduced_local_terms(qref,Phi,nstate,r,anew,i,j,nx,ny,u,v,ux,uy,vx,vy,lapu,lapv)
      qnewv=reduced_value(qref,Phi,nstate,r,anew,row); qoldv=reduced_value(qref,Phi,nstate,r,aold,row)
      if(comp==1) then; rhs=-(u*ux+v*uy)+nu*lapu; else; rhs=-(u*vx+v*vy)+nu*lapv; end if
      out(s)=qnewv-qoldv-dt*rhs
    end do
  end subroutine periodic_sample_residual_reduced

  pure real(c_double) function basis_grid_value(Phi,nstate,r,k,comp,i,j,nx,ny) result(v)
    integer,intent(in)::nstate,r,k,comp,i,j,nx,ny
    real(c_double),intent(in)::Phi(*)
    integer::ii,jj,row,ncell
    ii=wrap(i,nx); jj=wrap(j,ny); ncell=nx*ny; row=pidx(ii,jj,nx); if(comp==2) row=ncell+row
    v=Phi(row+(k-1)*nstate)
  end function basis_grid_value

  subroutine periodic_sample_jacobian_basis(nx,ny,dt,nu,qref,Phi,r,a,nsamp,eqids,Jout)
    integer,intent(in)::nx,ny,r,nsamp,eqids(*)
    real(c_double),intent(in)::dt,nu,qref(*),Phi(*),a(*)
    real(c_double),intent(out)::Jout(*)
    integer::s,k,comp,i,j,row,nstate
    real(c_double)::u,v,ux,uy,vx,vy,lapu,lapv,pi,dx,dy,wu,wv,wl,wr,wd,wup,vl,vr,vd,vup,wux,wuy,wvx,wvy,lapwu,lapwv,drhs
    pi=acos(-1.0d0); dx=2.0d0*pi/real(nx,c_double); dy=2.0d0*pi/real(ny,c_double); nstate=2*nx*ny
    do s=1,nsamp
      call eq_to_loc(eqids(s),nx,ny,comp,i,j,row)
      call reduced_local_terms(qref,Phi,nstate,r,a,i,j,nx,ny,u,v,ux,uy,vx,vy,lapu,lapv)
      do k=1,r
        wu=basis_grid_value(Phi,nstate,r,k,1,i,j,nx,ny); wv=basis_grid_value(Phi,nstate,r,k,2,i,j,nx,ny)
        wl=basis_grid_value(Phi,nstate,r,k,1,i-1,j,nx,ny); wr=basis_grid_value(Phi,nstate,r,k,1,i+1,j,nx,ny)
        wd=basis_grid_value(Phi,nstate,r,k,1,i,j-1,nx,ny); wup=basis_grid_value(Phi,nstate,r,k,1,i,j+1,nx,ny)
        wux=(wr-wl)/(2.0d0*dx); wuy=(wup-wd)/(2.0d0*dy); lapwu=(wr-2.0d0*wu+wl)/(dx*dx)+(wup-2.0d0*wu+wd)/(dy*dy)
        vl=basis_grid_value(Phi,nstate,r,k,2,i-1,j,nx,ny); vr=basis_grid_value(Phi,nstate,r,k,2,i+1,j,nx,ny)
        vd=basis_grid_value(Phi,nstate,r,k,2,i,j-1,nx,ny); vup=basis_grid_value(Phi,nstate,r,k,2,i,j+1,nx,ny)
        wvx=(vr-vl)/(2.0d0*dx); wvy=(vup-vd)/(2.0d0*dy); lapwv=(vr-2.0d0*wv+vl)/(dx*dx)+(vup-2.0d0*wv+vd)/(dy*dy)
        if(comp==1) then; drhs=-(wu*ux+u*wux+wv*uy+v*wuy)+nu*lapwu
        else; drhs=-(wu*vx+u*wvx+wv*vy+v*wvy)+nu*lapwv; end if
        Jout(s+(k-1)*nsamp)=Phi(row+(k-1)*nstate)-dt*drhs
      end do
    end do
  end subroutine periodic_sample_jacobian_basis

  subroutine periodic_reduced_diffusion_setup(nx,ny,nu,qref,Phi,r,Lr,cref)
    integer,intent(in)::nx,ny,r
    real(c_double),intent(in)::nu,qref(*),Phi(*)
    real(c_double),intent(out)::Lr(*),cref(*)
    integer::nstate,ncell,row,comp,i,j,k,l,rl,rr,rd,ru
    real(c_double)::pi,dx,dy,diag,val
    real(c_double),allocatable::Aq(:),AV(:,:)
    ncell=nx*ny; nstate=2*ncell; pi=acos(-1.0d0); dx=2.0d0*pi/real(nx,c_double); dy=2.0d0*pi/real(ny,c_double)
    allocate(Aq(nstate),AV(nstate,r)); Aq=0.0d0; AV=0.0d0; diag=-2.0d0*nu*(1.0d0/(dx*dx)+1.0d0/(dy*dy))
    do comp=1,2
      do j=1,ny
        do i=1,nx
          row=pidx(i,j,nx); if(comp==2) row=ncell+row
          rl=pidx(wrap(i-1,nx),j,nx); rr=pidx(wrap(i+1,nx),j,nx); rd=pidx(i,wrap(j-1,ny),nx); ru=pidx(i,wrap(j+1,ny),nx)
          if(comp==2) then; rl=ncell+rl; rr=ncell+rr; rd=ncell+rd; ru=ncell+ru; end if
          Aq(row)=diag*qref(row)+nu/(dx*dx)*(qref(rl)+qref(rr))+nu/(dy*dy)*(qref(rd)+qref(ru))
          do k=1,r
            AV(row,k)=diag*Phi(row+(k-1)*nstate)+nu/(dx*dx)*(Phi(rl+(k-1)*nstate)+Phi(rr+(k-1)*nstate))+ &
                      nu/(dy*dy)*(Phi(rd+(k-1)*nstate)+Phi(ru+(k-1)*nstate))
          end do
        end do
      end do
    end do
    do k=1,r
      cref(k)=0.0d0; do row=1,nstate; cref(k)=cref(k)+Phi(row+(k-1)*nstate)*Aq(row); end do
      do l=1,r
        val=0.0d0; do row=1,nstate; val=val+Phi(row+(k-1)*nstate)*AV(row,l); end do
        Lr(k+(l-1)*r)=val
      end do
    end do
    deallocate(Aq,AV)
  end subroutine periodic_reduced_diffusion_setup

end module periodic_burgers_core
