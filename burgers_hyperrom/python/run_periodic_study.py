"""
Periodic-boundary-condition benchmark script (low-viscosity stress test).

This script runs a comprehensive ROM study for the periodic 2D Burgers
equation on [0, 2pi]^2 with nu approx 0.01.  The small viscosity combined
with periodic BC creates a challenging case for model reduction because the
flow develops sharp gradients and the solution is sensitive to parameter
variations (phase shifts of the initial condition).

Pipeline (6 phases):
  1. Generate FOM training data at multiple initial-condition phases.
  2. FOM validation: discrete residual, temporal/spatial convergence refs.
  3. POD + rank sweep (r = 3..16): projection, Galerkin, LSPG errors.
  4. Chosen-rank (r=6): Galerkin and LSPG ROM simulations.
  5. Hyper-reduction offline training + budget sweep (8..48 eqs/cells).
  6. Save JSON summary + 26 diagnostic plots.

26 plots generated -> results_periodic/*.png
"""

from __future__ import annotations
from pathlib import Path
import json, time
import numpy as np
import matplotlib.pyplot as plt

from .bindings import PeriodicBurgersFortran
from .periodic_rom import PeriodicROMData, PeriodicROMSolvers
from .periodic_training import nonlinear_snapshots, train_ecsw, residual_snapshots
from .rom import deim_indices, gnat_sample_indices
from .plotting_utils import figure, _pick_color, _pick_marker, COLORS, WIDE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_periodic"
OUT.mkdir(exist_ok=True)


def rel(A, B):
    """Frobenius-norm relative error: ||A - B|| / ||B||."""
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))

def energy(Q, nc):
    """Mean kinetic energy: 0.5*<u^2 + v^2> at each time step."""
    return 0.5 * np.mean(Q[:nc]**2 + Q[nc:]**2, axis=0)

def grad_rms(Q, nx, ny):
    """RMS of velocity gradients (steepening diagnostic).

    Computes central finite-difference approximations of du/dx, du/dy,
    dv/dx, dv/dy using np.roll with periodic wrap-around.
    """
    n = nx * ny
    dx, dy = 2 * np.pi / nx, 2 * np.pi / ny
    out = []
    for k in range(Q.shape[1]):
        u = Q[:n, k].reshape(ny, nx)
        v = Q[n:, k].reshape(ny, nx)
        # Central differences with periodic BC via np.roll.
        ux = (np.roll(u, -1, 1) - np.roll(u, 1, 1)) / (2 * dx)
        uy = (np.roll(u, -1, 0) - np.roll(u, 1, 0)) / (2 * dy)
        vx = (np.roll(v, -1, 1) - np.roll(v, 1, 1)) / (2 * dx)
        vy = (np.roll(v, -1, 0) - np.roll(v, 1, 0)) / (2 * dy)
        out.append(np.sqrt(np.mean(ux**2 + uy**2 + vx**2 + vy**2)))
    return np.asarray(out)

def err_t(Q, Qf):
    """Instantaneous relative error at each time step."""
    return np.linalg.norm(Q - Qf, axis=0) / np.maximum(np.linalg.norm(Qf, axis=0), 1e-14)

def proj(qref, Phi, Q):
    """L2 projection of a trajectory onto the affine subspace qref + span(Phi)."""
    return qref[:, None] + Phi @ (Phi.T @ (Q - qref[:, None]))

def resid_rms(bf, Q, dt, nu, nx, ny):
    """RMS of the backward-Euler residual at each time step."""
    v = np.zeros(Q.shape[1])
    for k in range(1, Q.shape[1]):
        v[k] = np.linalg.norm(bf.residual(nx, ny, dt, nu, Q[:, k], Q[:, k - 1])) / np.sqrt(Q.shape[0])
    return v

def phys_cells(eqids, nc):
    """Map equation indices (0..2*nc-1) to physical cell indices (0..nc-1).

    For the periodic case, v-component eq-indices are offset by nc.
    Using mod nc handles both u and v.
    """
    return np.unique(np.asarray(eqids, int) % nc)

def sample_mesh(cells, nx, ny):
    """Extend cell indices to include neighbours (stencil connectivity).

    Computes the union of a set of cells and their 4 nearest neighbours
    (up/down/left/right, periodic wrap-around).  This estimates the mesh
    footprint needed for FD evaluations at the sampled points.
    """
    cc = set()
    for c in np.asarray(cells, int):
        j, i = c // nx, c % nx  # (row, col)
        for ii, jj in [(i, j), ((i - 1) % nx, j), ((i + 1) % nx, j),
                        (i, (j - 1) % ny), (i, (j + 1) % ny)]:
            cc.add(jj * nx + ii)
    return np.array(sorted(cc), int)


def run():
    """Main periodic study pipeline.

    Returns:
        dict with all configuration, validation, and benchmark data
        (also saved to results_periodic/study_results.json).
    """
    bf = PeriodicBurgersFortran()
    nx, ny = 24, 24
    ncell = nx * ny
    nstate = 2 * ncell
    dt, nu = 0.005, 0.01
    train_phases = [-0.12, 0., 0.12]   # training initial-condition phases
    test_phase = 0.18                    # held-out test phase
    nsteps, r = 120, 6

    # =====================================================================
    # Phase 1 — FOM data generation (training + test trajectories)
    # =====================================================================
    traj, params = [], []
    t0 = time.perf_counter()
    for ph in train_phases:
        Q, t = bf.solve(nx, ny, nsteps, dt, nu, ph)
        traj.append(Q); params.append((nu, ph))
    train_fom_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    Qf, t = bf.solve(nx, ny, nsteps, dt, nu, test_phase)
    test_fom_time = time.perf_counter() - t0

    # =====================================================================
    # Phase 2 — FOM validation: discrete residual and convergence references
    # =====================================================================
    fom_res = resid_rms(bf, Qf, dt, nu, nx, ny)
    max_fom_res = float(np.max(fom_res[1:]))

    # Temporal convergence: compare coarse (dt=0.005, 100 steps) vs. fine.
    Qco, _ = bf.solve(nx, ny, 100, .005, nu, test_phase)
    Qfi, _ = bf.solve(nx, ny, 200, .0025, nu, test_phase, stride=2)
    time_ref_traj = rel(Qco, Qfi)
    time_ref_final = rel(Qco[:, -1], Qfi[:, -1])

    # Spatial convergence: 24x24 vs. 48x48 (subsampled to 24x24).
    Q24, _ = bf.solve(24, 24, 200, .0025, nu, test_phase, stride=2)
    Q48, _ = bf.solve(48, 48, 200, .0025, nu, test_phase, stride=2)
    # Subsample the 48x48 result onto the 24x24 grid (every other point).
    idx = np.array([j * 48 + i for j in range(0, 48, 2) for i in range(0, 48, 2)])
    Q48s = np.vstack([Q48[idx], Q48[48 * 48 + idx]])
    space_ref_traj = rel(Q24, Q48s)
    space_ref_final = rel(Q24[:, -1], Q48s[:, -1])

    # =====================================================================
    # Phase 3 — POD of state snapshots + rank sweep
    # =====================================================================
    S = np.concatenate(traj, axis=1)
    qref = S.mean(1)
    U, s, _ = np.linalg.svd(S - qref[:, None], full_matrices=False)
    energy_capture = np.cumsum(s * s) / np.sum(s * s)

    # Sweep over POD ranks: projection error, Galerkin error, LSPG error.
    ranks = [3, 4, 5, 6, 7, 8, 10, 12, 16]
    rank_rows = []
    for rr in ranks:
        Ph = U[:, :rr]
        Qp_rr = proj(qref, Ph, Qf)
        ep = rel(Qp_rr, Qf)
        sd = PeriodicROMSolvers(bf, PeriodicROMData(nx, ny, dt, qref, Ph))
        try:
            Ag_rr, tg = sd.galerkin(nu, test_phase, nsteps)
            eg = rel(sd.reconstruct(Ag_rr), Qf)
        except Exception:
            tg, eg = np.nan, np.inf
        try:
            Al_rr, tl, itl = sd.lspg(nu, test_phase, nsteps)
            el = rel(sd.reconstruct(Al_rr), Qf)
        except Exception:
            tl, el, itl = np.nan, np.inf, 0
        rank_rows.append({"r": rr, "projection": ep, "galerkin": eg, "lspg": el,
                          "gal_time": tg, "lspg_time": tl, "lspg_iterations": itl,
                          "energy_capture": float(energy_capture[rr - 1])})

    # =====================================================================
    # Phase 4 — Chosen-rank (r=6): run Galerkin and LSPG ROMs
    # =====================================================================
    Phi = U[:, :r]
    data = PeriodicROMData(nx, ny, dt, qref, Phi)
    sol = PeriodicROMSolvers(bf, data)
    Qp = proj(qref, Phi, Qf)
    Ag, tg = sol.galerkin(nu, test_phase, nsteps); Qg = sol.reconstruct(Ag)
    Al, tl, lits = sol.lspg(nu, test_phase, nsteps); Ql = sol.reconstruct(Al)

    # =====================================================================
    # Phase 5 — Hyper-reduction offline training + budget sweep
    # =====================================================================
    # Nonlinear snapshots -> DEIM + ECSW bases.
    Ns = nonlinear_snapshots(bf, nx, ny, traj, stride=2)
    Un, sn, _ = np.linalg.svd(Ns, full_matrices=False)
    # Residual snapshots from Newton iterations -> GNAT basis.
    Rs = residual_snapshots(bf, nx, ny, dt, traj, params, stride=5)
    Ur, sr, _ = np.linalg.svd(Rs, full_matrices=False)
    rR = 12; PhiR = Ur[:, :rR]
    budgets = [8, 12, 16, 24, 32, 48]  # sample budgets for each method
    hrows = []; stored = {}
    for m_b in budgets:
        # --- DEIM ---
        p = deim_indices(Un[:, :m_b])
        try:
            A, tt = sol.deim(nu, test_phase, nsteps, Un, p); Q = sol.reconstruct(A)
            mesh = sample_mesh(phys_cells(p, ncell), nx, ny)
            hrows.append({"method": "DEIM", "budget": m_b, "actual_samples": len(p),
                          "sample_cells": len(phys_cells(p, ncell)),
                          "sample_mesh_cells": len(mesh), "error": rel(Q, Qf), "time": tt})
            if m_b == 12: stored["DEIM"] = (Q, p, mesh)
        except Exception as ex:
            hrows.append({"method": "DEIM", "budget": m_b, "error": None, "failure": str(ex)})
        # --- ECSW ---
        cells_e, w_e, trel = train_ecsw(Phi, Ns, ncell, m_b, tol=1e-8)
        mesh_e = sample_mesh(cells_e, nx, ny)
        try:
            A, tt = sol.ecsw(nu, test_phase, nsteps, cells_e, w_e); Q = sol.reconstruct(A)
            hrows.append({"method": "ECSW", "budget": m_b, "actual_samples": len(cells_e),
                          "sample_cells": len(cells_e), "sample_mesh_cells": len(mesh_e),
                          "error": rel(Q, Qf), "time": tt, "training_error": float(trel)})
            if m_b == 32: stored["ECSW"] = (Q, cells_e, mesh_e, w_e)
        except Exception as ex:
            hrows.append({"method": "ECSW", "budget": m_b, "error": None, "failure": str(ex)})
        # --- GNAT ---
        if m_b >= rR:
            ids_g = gnat_sample_indices(PhiR, m_b)
            mesh_g = sample_mesh(phys_cells(ids_g, ncell), nx, ny)
            try:
                A, tt, it = sol.gnat(nu, test_phase, nsteps, PhiR, ids_g); Q = sol.reconstruct(A)
                hrows.append({"method": "GNAT", "budget": m_b, "actual_samples": len(ids_g),
                              "sample_cells": len(phys_cells(ids_g, ncell)),
                              "sample_mesh_cells": len(mesh_g),
                              "error": rel(Q, Qf), "time": tt, "iterations": it})
                if m_b == 12: stored["GNAT"] = (Q, ids_g, mesh_g)
            except Exception as ex:
                hrows.append({"method": "GNAT", "budget": m_b, "error": None, "failure": str(ex)})

    # Collect representative trajectories for diagnostic plots.
    reps = {"Projection": Qp, "Galerkin": Qg, "LSPG": Ql,
            "DEIM": stored["DEIM"][0], "ECSW": stored["ECSW"][0],
            "GNAT": stored["GNAT"][0]}
    et = {k: err_t(v, Qf) for k, v in reps.items()}
    ke = {"FOM": energy(Qf, ncell),
          **{k: energy(v, ncell) for k, v in reps.items() if k != "Projection"}}
    gr = {"FOM": grad_rms(Qf, nx, ny),
          **{k: grad_rms(v, nx, ny) for k, v in reps.items() if k != "Projection"}}
    rrm = {"FOM": fom_res,
           **{k: resid_rms(bf, v, dt, nu, nx, ny) for k, v in reps.items() if k != "Projection"}}

    # =====================================================================
    #  PLOT 1  —  POD spectrum
    # =====================================================================
    with figure(OUT / "01_pod_spectrum.png", WIDE) as (fig, ax):
        k = np.arange(1, min(len(s), 50) + 1)
        ax.semilogy(k, s[:len(k)] / s[0], "o-", c=COLORS["POD-G"], ms=3.5,
                    label=r"$\sigma_i\,/\,\sigma_1$")
        ax.set(xlabel="POD mode", ylabel=r"$\sigma_i\,/\,\sigma_1$",
               title="POD spectrum (Periodic)", ylim=(1e-15, 2))
        ax.legend(loc="lower left")
        ax2 = ax.twinx()
        ax2.plot(k, energy_capture[:len(k)] * 100, "s--", c=COLORS["GNAT"], ms=2.5,
                 label="Cumul. energy (%)")
        ax2.set_ylabel("Cumulative energy (%)", color=COLORS["GNAT"])
        ax2.set_ylim(0, 105); ax2.tick_params(axis="y", colors=COLORS["GNAT"])
        ax2.legend(loc="center right")

    # =====================================================================
    #  PLOT 2  —  Rank sensitivity
    # =====================================================================
    with figure(OUT / "02_rank_error.png", WIDE) as (fig, ax):
        for nm in ["Projection", "Galerkin", "LSPG"]:
            vals = [x[nm.lower()] for x in rank_rows]
            ax.semilogy(ranks, vals, "o-", c=_pick_color(nm), marker=_pick_marker(nm),
                        ms=5, label=nm)
        ax.set(xlabel="POD rank r", ylabel="Relative trajectory error",
               title="Rank sensitivity (Periodic)")
        ax.legend()

    # =====================================================================
    #  PLOT 3  —  Error growth over time
    # =====================================================================
    with figure(OUT / "03_error_growth.png", WIDE) as (fig, ax):
        for nm, err in et.items():
            mark = max(1, len(err) // 20)
            ax.semilogy(t, err, c=_pick_color(nm), marker=_pick_marker(nm),
                        ms=3, markevery=mark, label=nm)
        ax.set(xlabel="Time", ylabel=r"$\|q-q_{\rm FOM}\|/\|q_{\rm FOM}\|$",
               title="Error growth (Periodic stress case)")
        ax.legend(ncol=2, fontsize=7, loc="upper left")

    # =====================================================================
    #  PLOT 4  —  Energy diagnostic
    # =====================================================================
    with figure(OUT / "04_energy.png", WIDE) as (fig, ax):
        for nm, en in ke.items():
            ax.plot(t, en, c=_pick_color(nm), label=nm)
        ax.set(xlabel="Time", ylabel=r"$\frac12\langle u^2+v^2\rangle$",
               title="Kinetic energy")
        ax.legend(ncol=2, fontsize=7)

    # =====================================================================
    #  PLOT 5  —  Gradient RMS
    # =====================================================================
    with figure(OUT / "05_gradient_rms.png", WIDE) as (fig, ax):
        for nm, gv in gr.items():
            ax.plot(t, gv, c=_pick_color(nm), label=nm)
        ax.set(xlabel="Time", ylabel="RMS gradient norm",
               title=r"Gradient steepening diagnostic ($|\nabla u|,|\nabla v|$)")
        ax.legend(ncol=2, fontsize=7)

    # =====================================================================
    #  PLOT 6  —  Residual RMS
    # =====================================================================
    with figure(OUT / "06_residual_rms.png", WIDE) as (fig, ax):
        for nm, rv in rrm.items():
            mark = max(1, len(rv) // 20)
            ax.semilogy(t, rv, c=_pick_color(nm), marker=_pick_marker(nm),
                        ms=2.8, markevery=mark, label=nm, alpha=0.85, lw=1.1)
        ax.set(xlabel="Time", ylabel="Backward-Euler residual RMS",
               title="Discrete residual diagnostic")
        ax.legend(ncol=2, fontsize=6.5, loc="upper left")

    # =====================================================================
    #  PLOTS 7–9  —  Error vs samples / sample-mesh / time
    # =====================================================================
    for metric, fname, xlbl, logx in [
        ("actual_samples", "07_error_vs_samples.png", "Sampled eqs/cells", False),
        ("sample_mesh_cells", "08_error_vs_samplemesh.png", "Sample-mesh cells", False),
        ("time", "09_error_vs_time.png", "Online wall time [s]", True),
    ]:
        with figure(OUT / fname, WIDE) as (fig, ax):
            for meth in ["DEIM", "ECSW", "GNAT"]:
                rows = sorted(
                    [z for z in hrows if z["method"] == meth and z.get("error") is not None],
                    key=lambda z: z.get(metric, 0))
                if rows:
                    xs = [z[metric] for z in rows]
                    ys = [z["error"] for z in rows]
                    ax.semilogy(xs, ys, "o-", c=_pick_color(meth), marker=_pick_marker(meth),
                                ms=5, label=meth)
            if logx:
                ax.set_xscale("log")
            ax.set(xlabel=xlbl, ylabel="Relative trajectory error",
                   title=fname.replace(".png", "").replace("_", " ").title())
            ax.legend()

    # =====================================================================
    #  PLOT 10  —  Sample maps
    # =====================================================================
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=250)
    xc = lambda c, n: np.mod(c, n) * 2 * np.pi / n
    yc = lambda c, n: (c // n) * 2 * np.pi / n
    sets_m = [("DEIM (12 eqs)", phys_cells(stored["DEIM"][1], ncell)),
              ("ECSW (32 cells)", stored["ECSW"][1]),
              ("GNAT (12 eqs)", phys_cells(stored["GNAT"][1], ncell))]
    for ax, (nm, cs) in zip(axes, sets_m):
        ax.scatter(xc(cs, nx), yc(cs, nx), s=20, c=_pick_color(nm.split()[0]),
                   alpha=0.7, edgecolors="k", linewidth=0.3)
        ax.set(xlim=(0, 2 * np.pi), ylim=(0, 2 * np.pi), xlabel="x", ylabel="y", title=nm)
        ax.set_aspect("equal")
    fig.suptitle("Hyper-reduction sample locations (periodic)", fontweight="bold", fontsize=13)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "10_sample_maps.png", dpi=250)
    plt.close(fig)

    # =====================================================================
    #  PLOT 11  —  Final u fields (2×3 grid)
    # =====================================================================
    upanels = [(Qf[:ncell, -1], "FOM u"), (Qp[:ncell, -1], "Projection u"),
               (Qg[:ncell, -1], "Galerkin u"), (Ql[:ncell, -1], "LSPG u"),
               (stored["DEIM"][0][:ncell, -1], "DEIM u"),
               (stored["ECSW"][0][:ncell, -1], "ECSW u")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), dpi=250)
    vmi = min(f.min() for f, _ in upanels)
    vma = max(f.max() for f, _ in upanels)
    for ax, (fld, nm) in zip(axes.flat, upanels):
        im = ax.imshow(fld.reshape(ny, nx), origin="lower", extent=[0, 2 * np.pi, 0, 2 * np.pi],
                       aspect="equal", cmap="viridis", vmin=vmi, vmax=vma)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.set(title=nm, xlabel="x", ylabel="y")
    fig.suptitle("Final u-velocity (Periodic)", fontweight="bold", fontsize=13)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "11_final_u_fields.png", dpi=250)
    plt.close(fig)

    # =====================================================================
    #  PLOT 12  —  Final u errors (2×3 grid, 5 panels used)
    # =====================================================================
    epanels = [(Qp[:ncell, -1] - Qf[:ncell, -1], "Projection err"),
               (Qg[:ncell, -1] - Qf[:ncell, -1], "Galerkin err"),
               (Ql[:ncell, -1] - Qf[:ncell, -1], "LSPG err"),
               (stored["DEIM"][0][:ncell, -1] - Qf[:ncell, -1], "DEIM err"),
               (stored["ECSW"][0][:ncell, -1] - Qf[:ncell, -1], "ECSW err"),
               (stored["GNAT"][0][:ncell, -1] - Qf[:ncell, -1], "GNAT err")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), dpi=250)
    evma = max(abs(f.min()) for f, _ in epanels)
    evma = max(evma, max(f.max() for f, _ in epanels))
    for ax, (fld, nm) in zip(axes.flat, epanels):
        im = ax.imshow(fld.reshape(ny, nx), origin="lower", extent=[0, 2 * np.pi, 0, 2 * np.pi],
                       aspect="equal", cmap="RdBu_r", vmin=-evma, vmax=evma)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.set(title=nm, xlabel="x", ylabel="y")
    fig.suptitle("Final u-velocity error (Periodic)", fontweight="bold", fontsize=13)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "12_final_u_errors.png", dpi=250)
    plt.close(fig)

    # =====================================================================
    #  PLOT 13  —  Final v fields
    # =====================================================================
    vpanels = [(Qf[ncell:, -1], "FOM v"), (Qg[ncell:, -1], "Galerkin v"),
               (Ql[ncell:, -1], "LSPG v"), (stored["DEIM"][0][ncell:, -1], "DEIM v"),
               (stored["ECSW"][0][ncell:, -1], "ECSW v"),
               (stored["GNAT"][0][ncell:, -1], "GNAT v")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), dpi=250)
    vvmi = min(f.min() for f, _ in vpanels)
    vvma = max(f.max() for f, _ in vpanels)
    for ax, (fld, nm) in zip(axes.flat, vpanels):
        im = ax.imshow(fld.reshape(ny, nx), origin="lower", extent=[0, 2 * np.pi, 0, 2 * np.pi],
                       aspect="equal", cmap="plasma", vmin=vvmi, vmax=vvma)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.set(title=nm, xlabel="x", ylabel="y")
    fig.suptitle("Final v-velocity (Periodic)", fontweight="bold", fontsize=13)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "13_final_v_fields.png", dpi=250)
    plt.close(fig)

    # =====================================================================
    #  PLOT 14  —  Budget grouped bar chart
    # =====================================================================
    hbudget = sorted(set(z["budget"] for z in hrows if z.get("error") is not None))
    with figure(OUT / "14_budget_bars.png", (max(7, len(hbudget) * 1.1), 4.8)) as (fig, ax):
        bw = 0.22
        x = np.arange(len(hbudget))
        for i, meth in enumerate(["DEIM", "ECSW", "GNAT"]):
            vals = []
            for b in hbudget:
                matches = [z for z in hrows if z["method"] == meth and z["budget"] == b]
                vals.append(matches[0]["error"] if matches else np.nan)
            valid = [(xv, v) for xv, v in zip(x, vals) if not np.isnan(v)]
            if valid:
                vx, vy = zip(*valid)
                ax.semilogy(vx + (i - 1) * bw, vy, marker=_pick_marker(meth),
                            c=_pick_color(meth), ms=8, lw=1.8, label=meth)
        ax.set_xticks(x)
        ax.set_xticklabels([str(b) for b in hbudget])
        ax.set(xlabel="Budget", ylabel="Relative error", title="Hyper-reduction budget sweep")
        ax.legend()

    # =====================================================================
    #  PLOT 15  —  Pareto: speedup vs error
    # =====================================================================
    with figure(OUT / "15_pareto.png", (7, 5)) as (fig, ax):
        pareto = {"Galerkin": (test_fom_time / tg, rel(Qg, Qf)),
                  "LSPG": (test_fom_time / tl, rel(Ql, Qf))}
        for meth in ["DEIM", "ECSW", "GNAT"]:
            rows = [z for z in hrows if z["method"] == meth and z.get("error") is not None]
            if rows:
                best = min(rows, key=lambda z: z["time"])
                pareto[meth] = (test_fom_time / best["time"], best["error"])
        for nm, (sp, er) in pareto.items():
            ax.scatter(sp, er, c=_pick_color(nm), s=90, marker=_pick_marker(nm),
                       edgecolors="k", linewidth=0.4, zorder=5)
            ax.annotate(nm, (sp, er), textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.set(xscale="log", yscale="log")
        ax.set(xlabel="Speedup over FOM", ylabel="Relative trajectory error",
               title="Accuracy vs. speed (Periodic)")
        ax.axhline(rel(Qp, Qf), color="#999", ls="--", lw=0.8, label="Projection floor")
        ax.legend()

    # =====================================================================
    #  PLOT 16  —  Error decomposition bar chart
    # =====================================================================
    with figure(OUT / "16_error_components.png", (7, 4)) as (fig, ax):
        labels = ["Projection\n(lower bound)", "Galerkin\n(POD dynamics)",
                  "LSPG\n(full residual)", "DEIM\n(hyper-reduced)",
                  "ECSW\n(hyper-reduced)", "GNAT\n(hyper-reduced)"]
        vals = [rel(Qp, Qf), rel(Qg, Qf), rel(Ql, Qf),
                rel(stored["DEIM"][0], Qf), rel(stored["ECSW"][0], Qf),
                rel(stored["GNAT"][0], Qf)]
        colors = [_pick_color(l.split("\n")[0]) for l in labels]
        bars = ax.bar(range(len(labels)), vals, color=colors, edgecolor="w",
                      linewidth=0.5, width=0.5)
        ax.set_yscale("log")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=6.5)
        ax.set(ylabel="Relative trajectory error",
               title="Error: projection → dynamics → hyper-reduction")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.4,
                    f"{v:.2e}", ha="center", fontsize=7)

    # =====================================================================
    #  PLOT 17  —  Rank vs. energy + projection error (dual purpose)
    # =====================================================================
    with figure(OUT / "17_rank_energy_error.png", WIDE) as (fig, ax):
        ax.plot(ranks, [x["projection"] for x in rank_rows],
                "o-", c=COLORS["Projection"], ms=5, label="Projection error")
        ax.set_yscale("log")
        ax.set(xlabel="POD rank r", ylabel="Projection error",
               title="Projection error vs. energy capture")
        ax2 = ax.twinx()
        ax2.plot(ranks, energy_capture[:len(ranks)] * 100, "s--",
                 c=COLORS["GNAT"], ms=4, label="Energy capture (%)")
        ax2.set_ylabel("Cumulative energy (%)", color=COLORS["GNAT"])
        ax2.set_ylim(0, 105)
        ax2.tick_params(axis="y", colors=COLORS["GNAT"])
        lines1, labs1 = ax.get_legend_handles_labels()
        lines2, labs2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labs1 + labs2, loc="center right")

    # =====================================================================
    #  PLOT 18  —  Nonlinear vs. residual spectral decay
    # =====================================================================
    with figure(OUT / "18_spectra_comparison.png", WIDE) as (fig, ax):
        nmodes = min(40, len(sn), len(sr))
        ax.semilogy(np.arange(1, nmodes + 1), sn[:nmodes] / sn[0],
                    "o-", c=COLORS["DEIM"], ms=3, label="Nonlinear snapshots")
        ax.semilogy(np.arange(1, nmodes + 1), sr[:nmodes] / sr[0],
                    "s-", c=COLORS["GNAT"], ms=3, label="Residual snapshots")
        ax.set(xlabel="Mode index", ylabel=r"$\sigma_i\,/\,\sigma_1$",
               title="Spectral decay: nonlinear vs. residual")
        ax.legend()

    # =====================================================================
    #  PLOT 19  —  POD basis mode fields (first 6 modes, u + v)
    # =====================================================================
    n_modes_show = min(6, r)
    fig, axes = plt.subplots(n_modes_show, 2, figsize=(7, 1.6 * n_modes_show), dpi=250)
    if n_modes_show == 1:
        axes = axes[np.newaxis, :]
    for k in range(n_modes_show):
        for comp, (cslice, clbl) in enumerate([(slice(0, ncell), "u"),
                                                (slice(ncell, nstate), "v")]):
            fld = Phi[cslice, k]
            vma = max(abs(fld.min()), abs(fld.max()))
            im = axes[k, comp].imshow(fld.reshape(ny, nx), origin="lower",
                                       extent=[0, 2 * np.pi, 0, 2 * np.pi], aspect="equal",
                                       cmap="RdBu_r", vmin=-vma, vmax=vma)
            fig.colorbar(im, ax=axes[k, comp], fraction=0.046, pad=0.02)
            axes[k, comp].set(title=f"POD mode {k+1}  {clbl}", xlabel="x", ylabel="y")
    fig.suptitle("POD basis modes (periodic)", fontweight="bold", fontsize=13)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "19_pod_mode_fields.png", dpi=250)
    plt.close(fig)

    # =====================================================================
    #  PLOT 20  —  DEIM interpolation error on test nonlinear snapshot
    # =====================================================================
    test_nl = bf.nonlinear(nx, ny, Qf[:, nsteps // 2])
    m_sweep = list(range(2, min(25, Un.shape[1] + 1), 2))
    deim_interp_errs = []
    from .rom import deim_indices as _deim
    for mm in m_sweep:
        Um = Un[:, :mm]
        pp = _deim(Um)
        c_ = np.linalg.solve(Um[pp, :], test_nl[pp])
        approx = Um @ c_
        deim_interp_errs.append(float(np.linalg.norm(test_nl - approx) / np.linalg.norm(test_nl)))
    with figure(OUT / "20_deim_interpolation_error.png", WIDE) as (fig, ax):
        ax.semilogy(m_sweep, deim_interp_errs, "o-", c=COLORS["DEIM"], ms=5)
        ax.set(xlabel="Number of DEIM modes m",
               ylabel=r"$\|N-U_m(P^TU_m)^{-1}N_s\|/\|N\|$",
               title="DEIM interpolation error on held-out nonlinear snapshot (Periodic)")
        ax.axhline(1e-15, color="#ccc", ls=":", lw=0.5)

    # =====================================================================
    #  PLOT 21  —  ECSW weight map + histogram
    # =====================================================================
    fig = plt.figure(figsize=(12, 4.5), dpi=250)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.6], wspace=0.25)
    ax_map = fig.add_subplot(gs[0, 0])
    ax_hist = fig.add_subplot(gs[0, 1])
    cells_32, w_32 = stored["ECSW"][1], stored["ECSW"][3]
    wmap = np.zeros(ncell)
    wmap[cells_32] = w_32
    wmap_img = wmap.reshape(ny, nx)
    im = ax_map.imshow(wmap_img, origin="lower",
                        extent=[0, 2 * np.pi, 0, 2 * np.pi], aspect="equal",
                        cmap="YlOrRd", vmin=0, vmax=np.max(w_32) if len(w_32) > 0 else 1)
    fig.colorbar(im, ax=ax_map, fraction=0.046, pad=0.02)
    ax_map.set(title=f"ECSW weights ({len(cells_32)} cells)", xlabel="x", ylabel="y")
    nonzero = w_32[w_32 > 1e-12]
    ax_hist.hist(nonzero, bins=25, color=COLORS["ECSW"], edgecolor="white", linewidth=0.4)
    ax_hist.set(xlabel="Weight value", ylabel="Count", title="Weight distribution")
    ax_hist.axvline(np.median(nonzero), color="k", ls="--", lw=0.8,
                    label=f"Median={np.median(nonzero):.2e}")
    ax_hist.legend(fontsize=7)
    fig.suptitle("ECSW cell weights (Periodic)", fontweight="bold", fontsize=13)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "21_ecsw_weights.png", dpi=250)
    plt.close(fig)

    # =====================================================================
    #  PLOT 22  —  GNAT residual basis quality (gappy-POD reconstruction)
    # =====================================================================
    test_res = bf.residual(nx, ny, dt, nu, Qf[:, nsteps // 2], Qf[:, nsteps // 2 - 1])
    m_gnat_min = rR
    m_gnat_max = min(48, nstate, PhiR.shape[0])
    m_gnat_sweep = list(range(m_gnat_min, m_gnat_max + 1, max(1, (m_gnat_max - m_gnat_min) // 5)))
    gnat_quality = []
    for mm in m_gnat_sweep:
        rows_s = gnat_sample_indices(PhiR, mm)
        if len(rows_s) >= PhiR.shape[1]:
            Pmat = PhiR[rows_s, :]
            y = test_res[rows_s]
            coeffs = np.linalg.lstsq(Pmat, y, rcond=None)[0]
            recon = PhiR @ coeffs
            gnat_quality.append(float(np.linalg.norm(test_res - recon) / np.linalg.norm(test_res)))
    if gnat_quality:
        with figure(OUT / "22_gnat_residual_quality.png", WIDE) as (fig, ax):
            ax.semilogy(m_gnat_sweep[:len(gnat_quality)], gnat_quality,
                        "o-", c=COLORS["GNAT"], ms=5)
            ax.set(xlabel="Number of sample equations m",
                   ylabel=r"$\|R-\Phi_R\Phi_R^\dagger R_s\|/\|R\|$",
                   title="Gappy-POD residual reconstruction error (Periodic)")
            ax.axhline(1e-15, color="#ccc", ls=":", lw=0.5)

    # =====================================================================
    #  PLOT 23  —  u vs v error separated
    # =====================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=250)
    for ci, (cslice, clbl) in enumerate([(slice(0, ncell), "u-error"),
                                          (slice(ncell, nstate), "v-error")]):
        ax = axes[ci]
        for nm in reps:
            err_comp = np.linalg.norm(
                reps[nm][cslice] - Qf[cslice], axis=0) / np.maximum(
                np.linalg.norm(Qf[cslice], axis=0), 1e-14)
            mark = max(1, len(err_comp) // 20)
            ax.semilogy(t, err_comp, c=_pick_color(nm), marker=_pick_marker(nm),
                        ms=2.8, markevery=mark, label=nm)
        ax.set(xlabel="Time", ylabel=clbl, title=f"{clbl} over time")
    axes[0].legend(fontsize=6.5, ncol=3, loc="upper left")
    fig.suptitle("u / v error separated (Periodic)", fontweight="bold", fontsize=13)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "23_uv_error_separated.png", dpi=250)
    plt.close(fig)

    # =====================================================================
    #  PLOT 24  —  Phase portrait: a1(t) vs a2(t)
    # =====================================================================
    A_fom = Phi.T @ (Qf - qref[:, None])
    with figure(OUT / "24_phase_portrait.png", (7, 5.5)) as (fig, ax):
        ax.plot(A_fom[0, :], A_fom[1, :], "-", c=COLORS["FOM"], label="FOM", lw=2, zorder=1)
        ax.scatter(A_fom[0, 0], A_fom[1, 0], c=COLORS["FOM"], s=60, marker="o", zorder=5)
        ax.scatter(A_fom[0, -1], A_fom[1, -1], c=COLORS["FOM"], s=80, marker="D", zorder=5)
        for nm in ["Galerkin", "LSPG", "DEIM", "ECSW", "GNAT"]:
            if nm in reps:
                a_rom = Phi.T @ (reps[nm] - qref[:, None])
                ax.plot(a_rom[0, :], a_rom[1, :], "--", c=_pick_color(nm), label=nm,
                        lw=1.3, alpha=0.85)
                ax.scatter(a_rom[0, -1], a_rom[1, -1], c=_pick_color(nm), s=65, marker="D")
        ax.set(xlabel=r"$a_1$", ylabel=r"$a_2$",
               title=f"Phase portrait (rank {r} POD coordinates, Periodic)")
        ax.legend(fontsize=6.5, ncol=2)
        ax.annotate("start", (A_fom[0, 0], A_fom[1, 0]), textcoords="offset points",
                    xytext=(8, 8), fontsize=7, color=COLORS["FOM"])
        ax.annotate("end", (A_fom[0, -1], A_fom[1, -1]), textcoords="offset points",
                    xytext=(8, -12), fontsize=7, color=COLORS["FOM"])

    # =====================================================================
    #  PLOT 25  —  GN / LSPG step convergence: iterations per time step
    # =====================================================================
    with figure(OUT / "25_gn_step_convergence.png", WIDE) as (fig, ax):
        if lits and isinstance(lits, int):
            ax.text(0.5, 0.5, f"LSPG total GN iterations: {lits} over {nsteps} steps",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set(title="GN convergence (LSPG)")
        else:
            ax.text(0.5, 0.5, "No per-step GN iteration data available",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set(title="GN convergence")

    # =====================================================================
    #  PLOT 26  —  Training snapshot coverage (PCA colored by parameter)
    # =====================================================================
    Sm = S - S.mean(1, keepdims=True)
    Upca, Spca_svd, _ = np.linalg.svd(Sm, full_matrices=False)
    pca_coords = (Upca[:, :3] * Spca_svd[:3]).T  # (3, n_snapshots)
    with figure(OUT / "26_training_coverage.png", (7, 5.5)) as (fig, ax):
        ph_vals = []
        for ph in train_phases:
            for _ in range(S.shape[1] // len(train_phases)):
                ph_vals.append(ph)
        ph_vals = np.asarray(ph_vals[:pca_coords.shape[1]])
        sc = ax.scatter(pca_coords[0], pca_coords[1], c=ph_vals, cmap="coolwarm",
                        s=12, alpha=0.7, edgecolors="none")
        ax.set(xlabel="PC 1", ylabel="PC 2",
               title="Training snapshot PCA (colored by phase)")
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        cbar.set_label("Phase", fontsize=8)
        qfm = Qf - S.mean(1, keepdims=False)
        test_pc = (Upca[:, :3].T @ qfm).T
        ax.scatter(test_pc[:, 0], test_pc[:, 1], c=COLORS["GNAT"],
                   s=60, marker="D", edgecolors="k", linewidth=0.5,
                   label=f"Test phase={test_phase:.2f}")
        ax.legend(fontsize=7)

    # =====================================================================
    # Phase 6 — Save results: NPZ and JSON
    # =====================================================================
    np.savez_compressed(OUT / "periodic_diagnostics.npz",
                        times=t, Qf=Qf, Qproj=Qp, Qgal=Qg, Qlspg=Ql,
                        Qdeim=stored["DEIM"][0], Qecsw=stored["ECSW"][0],
                        Qgnat=stored["GNAT"][0], qref=qref, Phi=Phi, singular_values=s)

    payload = {
        "configuration": {"nx": nx, "ny": ny, "dt": dt, "T": nsteps * dt, "nu": nu,
                          "train_phases": train_phases, "test_phase": test_phase,
                          "r": r, "rR": rR},
        "fom_validation": {"max_discrete_residual_rms": max_fom_res,
                           "time_ref_traj": time_ref_traj, "time_ref_final": time_ref_final,
                           "space_ref_traj": space_ref_traj, "space_ref_final": space_ref_final,
                           "test_fom_time": test_fom_time, "train_fom_time": train_fom_time},
        "rank_sweep": rank_rows,
        "chosen_rank": {"proj_err": rel(Qp, Qf), "gal_err": rel(Qg, Qf),
                        "lspg_err": rel(Ql, Qf),
                        "gal_amp": rel(Qg, Qf) / rel(Qp, Qf),
                        "lspg_amp": rel(Ql, Qf) / rel(Qp, Qf),
                        "gal_time": tg, "lspg_time": tl, "lspg_its": lits,
                        "energy_capture": float(energy_capture[r - 1])},
        "hyper_reduction": hrows,
        "spectra": {"nl_first20": (sn[:20] / sn[0]).tolist(),
                    "res_first20": (sr[:20] / sr[0]).tolist()},
    }
    (OUT / "study_results.json").write_text(json.dumps(payload, indent=2))
    for k, v in payload["chosen_rank"].items():
        print(f"   {k}: {v}")
    print("\nDone.  26 plots → results_periodic/")
    return payload


if __name__ == "__main__":
    run()
