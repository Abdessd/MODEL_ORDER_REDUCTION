"""
Dirichlet-boundary-condition benchmark script (traveling-front Burgers problem).

This script runs the full demonstration pipeline:

  ============== Phase 1: Validation ===========================================
    1. Operator consistency checks — verify the Fortran sampling wrappers and
       precomputed diffusion operators are numerically correct.
    2. FOM convergence — spatial grid-convergence study against the analytical
       exact solution.

  ============== Phase 2: Offline training =====================================
    3. Generate FOM snapshots for multiple Reynolds numbers (training set).
    4. POD (SVD of centred snapshots) → Φ, qref, energy spectrum.
    5. Nonlinear snapshots → DEIM and ECSW bases.
    6. DEIM index selection, ECSW cell/weight selection.
    7. Residual snapshots from Newton iterations → GNAT basis + sampling mask.

  ============== Phase 3: Online testing =======================================
    8. Run the FOM at a test Reynolds number (held-out).
    9. Run all four ROM solvers:
         - POD-Galerkin (no hyper-reduction)
         - DEIM (interpolation-based)
         - ECSW  (quadrature-based)
         - GNAT  (least-squares Petrov-Galerkin with gappy-POD)
    10. Compute projection floor (the best-case reconstruction error).

  ============== Phase 4: Reporting ============================================
    11. Save JSON summary to results/validation_results.json.
    12. Generate 20 diagnostic plots → results/*.png.
    13. Save compressed NPZ of key fields → results/benchmark_fields.npz.

Figures produced (20 total):
  01_pod_spectrum.png         — singular-value decay + cumulative energy
  02_speedup.png              — speedup bar chart (horizontal)
  03_error_bars.png           — trajectory error bar chart (log scale)
  04_pareto.png               — speedup vs. error scatter (Pareto frontier)
  05_error_growth.png         — instantaneous error ‖q-q_FOM‖ over time
  06_energy.png               — kinetic energy vs. time
  07_residual.png             — backward-Euler residual RMS over time
  08_fom_convergence.png      — FOM spatial convergence
  09_final_fields.png         — u-velocity at final time (6-panel)
  10_final_errors.png         — u-velocity error at final time (5-panel)
  11_sample_maps.png          — DEIM/ECSW/GNAT sample-point maps (3-panel)
  12_v_fields.png             — v-velocity at final time (6-panel)
  13_error_composition.png    — projection → dynamics → hyper-reduction error
  14_pod_mode_fields.png      — first 6 POD modes (u and v components)
  15_deim_interpolation_error.png — DEIM interpolation error vs. m
  16_ecsw_weights.png         — ECSW weight map + histogram
  17_gnat_residual_quality.png — gappy-POD reconstruction error vs. m
  18_uv_error_separated.png   — u-error and v-error vs. time (2-panel)
  19_phase_portrait.png       — (a1, a2) reduced-coordinate trajectory
  20_large_dt_robustness.png  — error vs. Δt (1×, 2×, 4× time-step)
"""

from __future__ import annotations
from pathlib import Path
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, ScalarFormatter

from .bindings import BurgersFortran
from .training import (collect_fom_training, train_pod, collect_nonlinear_snapshots,
                       train_deim, train_ecsw, collect_residual_snapshots, train_gnat)
from .rom import ReducedModelData, ROMSolvers, relative_trajectory_error
from .validation import operator_consistency_checks, fom_convergence
from .plotting_utils import figure, _pick_color, _pick_marker, COLORS, WIDE, SQ

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

NPZ = OUT / "benchmark_fields.npz"


def _err_vs_time(Qrom, Qfom):
    """Instantaneous relative error at each time step.

    Returns (n_snapshots,) array of ‖q_rom(t) - q_fom(t)‖ / ‖q_fom(t)‖.
    """
    return np.linalg.norm(Qrom - Qfom, axis=0) / np.maximum(np.linalg.norm(Qfom, axis=0), 1e-14)


def _kinetic(Q, nint):
    """Mean kinetic energy at each time step: ½〈u² + v²〉.

    Q is (nstate, n_snapshots) with layout [u_1…u_{nint}, v_1…v_{nint}].
    """
    return 0.5 * np.mean(Q[:nint] ** 2 + Q[nint:] ** 2, axis=0)


def _resid_rms(bf, Q, dt, re, delta, nx, ny):
    """Root-mean-square of the backward-Euler residual at each time step.

    Evaluates R(q^n, q^{n-1}) for the reconstructed trajectory and returns
    ‖R‖ / sqrt(nstate) for each step.
    """
    v = np.zeros(Q.shape[1])
    for k in range(1, Q.shape[1]):
        r = bf.residual(nx, ny, dt, k * dt, re, delta, Q[:, k], Q[:, k - 1])
        v[k] = np.linalg.norm(r) / np.sqrt(r.size)
    return v


def _phys_cells(eqids, nint):
    """Convert equation indices (0..2*nint-1) to physical cell indices (0..nint-1).

    Equation indices for the v component are offset by nint, so mapping them
    back to physical cells requires subtracting nint when the index ≥ nint.
    """
    return np.unique(np.where(np.asarray(eqids, int) >= nint,
                               np.asarray(eqids, int) - nint,
                               np.asarray(eqids, int)))


def main():
    """
    Main demonstration pipeline for the Dirichlet Burgers benchmark.

    Steps:
      1. Validate operator consistency (Python-Fortran interface correctness).
      2. Study FOM spatial convergence.
      3. Offline training: POD, DEIM, ECSW, GNAT bases and sampling patterns.
      4. Online testing: FOM at test Re, then all four ROM solvers.
      5. Produce JSON summary and 20 diagnostic plots.
    """
    bf = BurgersFortran()

    # =========================================================================
    # Phase 1 — Operator consistency checks
    # =========================================================================
    print("1) Operator consistency checks")
    checks = operator_consistency_checks(bf)
    for k, v in checks.items():
        print(f"   {k}: {v:.3e}")

    # =========================================================================
    # Phase 2 — FOM convergence study
    # =========================================================================
    print("\n2) FOM convergence")
    conv = fom_convergence(bf)
    for nx_c, dt_c, ns, e in conv:
        print(f"   nx={nx_c:2d} dt={dt_c:.3e} nsteps={ns:4d} rel_error={e:.3e}")

    # === Configuration ===
    nx, ny = 33, 33
    dt, nsteps = 1e-3, 120
    delta = 0.0
    train_re = [100., 300., 600., 1000.]   # training Reynolds numbers
    test_re = 500.                           # held-out test Reynolds number
    r = 12                                   # POD basis size
    m_deim, ecsw_cells, rR, m_gnat = 20, 45, 16, 28  # hyper-reduction budgets
    nint = (nx - 2) * (ny - 2)

    # =========================================================================
    # Phase 3 — Offline training
    # =========================================================================
    print("\n3) Training")
    t0 = time.perf_counter()
    traj, times, S = collect_fom_training(bf, nx, ny, dt, nsteps, train_re, delta, 1)
    train_time = time.perf_counter() - t0
    print(f"   {S.shape[1]} snapshots in {train_time:.2f}s")

    # POD of state snapshots.
    qref, Phi, s, ener = train_pod(S, r)
    print(f"   POD r={r}  energy={ener[r-1]:.6f}")

    # Nonlinear snapshots → DEIM + ECSW offline phase.
    Nsnap = collect_nonlinear_snapshots(bf, nx, ny, traj, times, train_re, delta, 3)
    Unl, sn, p = train_deim(Nsnap, m_deim)

    cells, w, ecsw_train_rel = train_ecsw(Phi, Nsnap, nint, ecsw_cells, 1e-8)
    print(f"   ECSW cells={len(cells)}  train_res={ecsw_train_rel:.3e}")

    # Residual snapshots from Newton iterations → GNAT offline phase.
    Rsnap = collect_residual_snapshots(bf, nx, ny, dt, traj, times, train_re, delta, 3)
    PhiR, sr, gids = train_gnat(Rsnap, rR, m_gnat)

    # =========================================================================
    # Phase 4 — Online testing (FOM at test Re)
    # =========================================================================
    print("\n4) Test FOM Re=500")
    t0 = time.perf_counter()
    Qf, t = bf.solve(nx, ny, nsteps, dt, test_re, delta, 1)
    fom_time = time.perf_counter() - t0
    print(f"   FOM time: {fom_time:.3f}s")

    data = ReducedModelData(nx, ny, dt, delta, qref, Phi)
    slv = ROMSolvers(bf, data)
    results = {}
    Qs = {"FOM": Qf}

    # --- Run all ROM solvers ---
    for meth, fn in [("POD-G", lambda: slv.galerkin(test_re, nsteps)),
                     ("DEIM", lambda: slv.deim(test_re, nsteps, Unl, p)),
                     ("ECSW", lambda: slv.ecsw(test_re, nsteps, cells, w)),
                     ("GNAT", lambda: slv.gnat(test_re, nsteps, PhiR, gids))]:
        print(f"   {meth} ...")
        A, tm = fn() if meth != "GNAT" else slv.gnat(test_re, nsteps, PhiR, gids)[:2]
        Q = slv.reconstruct(A)
        results[meth] = {"error": relative_trajectory_error(Q, Qf), "time": tm}
        Qs[meth] = Q

    # --- Print results table ---
    for nm, d in results.items():
        d["speedup"] = fom_time / d["time"]
        print(f"   {nm:8s}  err={d['error']:.3e}  time={d['time']:.3f}s  speedup={d['speedup']:.1f}x")

    # Projection floor: best-case reconstruction from the POD basis.
    Qproj = qref[:, None] + Phi @ (Phi.T @ (Qf - qref[:, None]))
    projerr = relative_trajectory_error(Qproj, Qf)
    Qs["Projection"] = Qproj
    print(f"   Projection floor: {projerr:.3e}")

    # =========================================================================
    # Save JSON summary
    # =========================================================================
    payload = {
        "checks": checks,
        "convergence": [{"nx": a, "dt": b, "nsteps": c, "error": d} for a, b, c, d in conv],
        "benchmark": {"nx": nx, "ny": ny, "dt": dt, "nsteps": nsteps, "r": r,
                      "train_re": train_re, "test_re": test_re,
                      "m_deim": m_deim, "ecsw_cells": len(cells), "rR": rR, "m_gnat": len(gids),
                      "projection_error": projerr, "fom_time": fom_time, "methods": results},
    }
    (OUT / "validation_results.json").write_text(json.dumps(payload, indent=2))

    # =========================================================================
    #  PLOT 1  —  POD spectrum  +  cumulative energy
    # =========================================================================
    with figure(OUT / "01_pod_spectrum.png", WIDE) as (fig, ax):
        k = np.arange(1, min(len(s), 60) + 1)
        ax.semilogy(k, s[:len(k)] / s[0], "o-", c=COLORS["POD-G"], ms=3.5,
                    label=r"$\sigma_i\,/\,\sigma_1$")
        ax.set(xlabel="POD mode index", ylabel=r"$\sigma_i\,/\,\sigma_1$",
               title="POD singular-value decay")
        ax.set_ylim(1e-15, 2)
        ax.legend(loc="lower left")
        # Twin axis: cumulative energy percentage.
        ax2 = ax.twinx()
        ax2.plot(k, ener[:len(k)] * 100, "s--", c=COLORS["GNAT"], ms=2.8,
                 label="Cumulative energy (%)")
        ax2.set_ylabel("Cumulative energy (%)", color=COLORS["GNAT"])
        ax2.set_ylim(0, 105)
        ax2.tick_params(axis="y", colors=COLORS["GNAT"])
        ax2.legend(loc="center right")

    # =========================================================================
    #  PLOT 2  —  Speedup bar chart (horizontal, sorted)
    # =========================================================================
    with figure(OUT / "02_speedup.png", (7, 3.2)) as (fig, ax):
        names = list(results)
        su = [results[n]["speedup"] for n in names]
        idx = np.argsort(su)
        names_s = [names[i] for i in idx]
        su_s = [su[i] for i in idx]
        colors = [_pick_color(n) for n in names_s]
        bars = ax.barh(names_s, su_s, color=colors, edgecolor="w", linewidth=0.5, height=0.55)
        for bar, v in zip(bars, su_s):
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{v:.1f}x", va="center", fontsize=8)
        ax.set(xlabel="Speedup (FOM time / ROM time)", title="Online speedup vs. FOM")

    # =========================================================================
    #  PLOT 3  —  Error bar chart (log scale, sorted)
    # =========================================================================
    with figure(OUT / "03_error_bars.png", (7, 3.5)) as (fig, ax):
        names = list(results)
        errs = [results[n]["error"] for n in names]
        idx = np.argsort(errs)
        names_s = [names[i] for i in idx]
        errs_s = [errs[i] for i in idx]
        colors = [_pick_color(n) for n in names_s]
        bars = ax.bar(names_s, errs_s, color=colors, edgecolor="w", linewidth=0.5, width=0.5)
        ax.set_yscale("log")
        ax.set(ylabel="Relative trajectory error", title="Trajectory error by method")
        for bar, v in zip(bars, errs_s):
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.25,
                    f"{v:.2e}", ha="center", fontsize=7.5)
        ax.axhline(projerr, color="#888", ls="--", lw=1, alpha=0.7, label=f"Projection floor ({projerr:.2e})")
        ax.legend()

    # =========================================================================
    #  PLOT 4  —  Speedup vs error (Pareto frontier)
    # =========================================================================
    with figure(OUT / "04_pareto.png", (7, 5)) as (fig, ax):
        for nm in results:
            sp = results[nm]["speedup"]
            er = results[nm]["error"]
            ax.scatter(sp, er, c=_pick_color(nm), s=80, marker=_pick_marker(nm),
                       edgecolors="k", linewidth=0.4, zorder=5)
            ax.annotate(nm, (sp, er), textcoords="offset points", xytext=(6, 6), fontsize=8)
        ax.set(xscale="log", yscale="log")
        ax.set(xlabel="Speedup over FOM", ylabel="Relative trajectory error",
               title="Accuracy vs. speed (Dirichlet benchmark)")
        ax.axhline(projerr, color="#999", ls="--", lw=0.8, label=f"Projection floor")
        ax.legend()

    # =========================================================================
    #  PLOT 5  —  Error growth over time (instantaneous relative error)
    # =========================================================================
    with figure(OUT / "05_error_growth.png", WIDE) as (fig, ax):
        for nm in ["Projection", "POD-G", "DEIM", "ECSW", "GNAT"]:
            if nm in Qs:
                err = _err_vs_time(Qs[nm], Qf)
                mark = max(1, len(err) // 20)  # only mark every ~5% of points
                ax.semilogy(t, err, c=_pick_color(nm), marker=_pick_marker(nm),
                            ms=3.2, markevery=mark, label=nm)
        ax.set(xlabel="Time", ylabel=r"$\|q-q_{\rm FOM}\|/\|q_{\rm FOM}\|$",
               title="Instantaneous error growth (Dirichlet)")
        ax.legend(loc="upper left")

    # =========================================================================
    #  PLOT 6  —  Kinetic energy vs time
    # =========================================================================
    with figure(OUT / "06_energy.png", WIDE) as (fig, ax):
        for nm in ["FOM", "POD-G", "DEIM", "ECSW", "GNAT"]:
            if nm in Qs:
                ax.plot(t, _kinetic(Qs[nm], nint), c=_pick_color(nm), label=nm)
        ax.set(xlabel="Time", ylabel=r"$\frac12\langle u^2+v^2\rangle$",
               title="Kinetic energy diagnostic")
        ax.legend()

    # =========================================================================
    #  PLOT 7  —  Residual RMS over time
    # =========================================================================
    with figure(OUT / "07_residual.png", WIDE) as (fig, ax):
        for nm in ["FOM", "POD-G", "DEIM", "ECSW", "GNAT", "Projection"]:
            if nm in Qs:
                rms = _resid_rms(bf, Qs[nm], dt, test_re, delta, nx, ny)
                mark = max(1, len(rms) // 20)
                ax.semilogy(t, rms, c=_pick_color(nm), marker=_pick_marker(nm),
                            ms=2.5, markevery=mark, label=nm, alpha=0.85, lw=1.2)
        ax.set(xlabel="Time", ylabel="Backward-Euler residual RMS",
               title="Discrete residual diagnostic")
        ax.legend(loc="lower right", ncol=2, fontsize=7)

    # =========================================================================
    #  PLOT 8  —  FOM spatial convergence (log-log)
    # =========================================================================
    if conv:
        with figure(OUT / "08_fom_convergence.png", WIDE) as (fig, ax):
            gx = [c[0] for c in conv]
            ge = [c[3] for c in conv]
            ax.loglog(gx, ge, "o-", c=COLORS["POD-G"], ms=5)
            ax.set(xlabel="Grid size nx", ylabel="Relative error vs. exact",
                   title="FOM spatial convergence (traveling front)")
            for xx, ee in zip(gx, ge):
                ax.annotate(f"{ee:.1e}", (xx, ee), textcoords="offset points",
                            xytext=(5, -10), fontsize=7)

    # =========================================================================
    #  PLOT 9  —  u-velocity field at final time (6 panels: FOM+Projection+4 ROMs)
    # =========================================================================
    panels = [(Qf[:nint, -1], "FOM"), (Qproj[:nint, -1], "Projection"),
              (Qs["POD-G"][:nint, -1], "POD-Galerkin"), (Qs["DEIM"][:nint, -1], "DEIM"),
              (Qs["ECSW"][:nint, -1], "ECSW"), (Qs["GNAT"][:nint, -1], "GNAT")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), dpi=250)
    vmi = min(f.min() for f, _ in panels)
    vma = max(f.max() for f, _ in panels)
    for ax, (fld, nm) in zip(axes.flat, panels):
        im = ax.imshow(fld.reshape(ny - 2, nx - 2), origin="lower", extent=[0, 1, 0, 1],
                       aspect="equal", cmap="viridis", vmin=vmi, vmax=vma)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.set(title=nm, xlabel="x", ylabel="y")
    fig.suptitle("Final u-velocity field", fontweight="bold", fontsize=13)
    fig.tight_layout(pad=0.3)
    (OUT / "09_final_fields.png").parent.mkdir(exist_ok=True)
    fig.savefig(OUT / "09_final_fields.png", dpi=250)
    plt.close(fig)

    # =========================================================================
    #  PLOT 10  —  u-velocity error at final time (5 panels, symmetric colourmap)
    # =========================================================================
    err_panels = [((Qs[nm][:nint, -1] - Qf[:nint, -1]), f"{nm} error")
                  for nm in ["Projection", "POD-G", "DEIM", "ECSW", "GNAT"]]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), dpi=250)
    evma = max(abs(e.min()) for e, _ in err_panels)
    evma = max(evma, max(e.max() for e, _ in err_panels))
    for ax, (fld, nm) in zip(axes.flat, err_panels):
        im = ax.imshow(fld.reshape(ny - 2, nx - 2), origin="lower", extent=[0, 1, 0, 1],
                       aspect="equal", cmap="RdBu_r", vmin=-evma, vmax=evma)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.set(title=nm, xlabel="x", ylabel="y")
    axes.flat[-1].axis("off")  # hide unused 6th subplot
    fig.suptitle("Final u-velocity error (ROM – FOM)", fontweight="bold", fontsize=13)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "10_final_errors.png", dpi=250)
    plt.close(fig)

    # =========================================================================
    #  PLOT 11  —  Sample maps (DEIM / ECSW / GNAT) showing which cells are selected
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=250)
    # Convert linear cell indices to (x, y) in [0,1] unit square.
    xc = lambda c: np.mod(c, nx - 2) / (nx - 3)
    yc = lambda c: (c // (nx - 2)) / (ny - 3)
    sets = [("DEIM\n20 eqs", _phys_cells(p, nint)),
            ("ECSW\n45 cells", cells),
            ("GNAT\n28 eqs", _phys_cells(gids, nint))]
    for ax, (nm, cs) in zip(axes, sets):
        ax.scatter(xc(cs), yc(cs), s=18, c=_pick_color(nm.split("\n")[0]), alpha=0.7,
                   edgecolors="k", linewidth=0.3)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="x", ylabel="y", title=nm)
        ax.set_aspect("equal")
    fig.suptitle("Hyper-reduction sample points", fontweight="bold", fontsize=13)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "11_sample_maps.png", dpi=250)
    plt.close(fig)

    # =========================================================================
    #  PLOT 12  —  v-velocity field at final time
    # =========================================================================
    vpanels = [(Qf[nint:, -1], "FOM v"), (Qs["POD-G"][nint:, -1], "POD-G v"),
               (Qs["DEIM"][nint:, -1], "DEIM v"), (Qs["ECSW"][nint:, -1], "ECSW v"),
               (Qs["GNAT"][nint:, -1], "GNAT v")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), dpi=250)
    vvmi = min(f.min() for f, _ in vpanels)
    vvma = max(f.max() for f, _ in vpanels)
    for ax, (fld, nm) in zip(axes.flat, vpanels):
        im = ax.imshow(fld.reshape(ny - 2, nx - 2), origin="lower", extent=[0, 1, 0, 1],
                       aspect="equal", cmap="plasma", vmin=vvmi, vmax=vvma)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.set(title=nm, xlabel="x", ylabel="y")
    axes.flat[-1].axis("off")
    fig.suptitle("Final v-velocity field", fontweight="bold", fontsize=13)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "12_v_fields.png", dpi=250)
    plt.close(fig)

    # =========================================================================
    #  PLOT 13  —  Error decomposition bar chart
    #                  projection → POD dynamics → hyper-reduction methods
    # =========================================================================
    with figure(OUT / "13_error_composition.png", (7, 4)) as (fig, ax):
        cats = ["Projection\n(lower bound)", "POD-Galerkin\n(POD dynamics)"]
        vals = [projerr, results["POD-G"]["error"]]
        for nm in ["DEIM", "ECSW", "GNAT"]:
            cats.append(f"{nm}\n(hyper-reduced)")
            vals.append(results[nm]["error"])
        colors = [_pick_color(c.split("\n")[0]) for c in cats]
        bars = ax.bar(range(len(cats)), vals, color=colors, edgecolor="w", linewidth=0.5, width=0.5)
        ax.set_yscale("log")
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(cats, fontsize=7.5)
        ax.set(ylabel="Relative trajectory error",
               title="Error decomposition: projection → dynamics → hyper-reduction")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.5,
                    f"{v:.2e}", ha="center", fontsize=7.5)

    # =========================================================================
    #  PLOT 14  —  POD basis mode fields (first 6 modes, u + v components)
    # =========================================================================
    n_modes_show = min(6, r)
    fig, axes = plt.subplots(n_modes_show, 2, figsize=(7, 1.6 * n_modes_show), dpi=250)
    if n_modes_show == 1:
        axes = axes[np.newaxis, :]
    for k in range(n_modes_show):
        for comp, (c, lbl) in enumerate([(slice(0, nint), "u"), (slice(nint, 2 * nint), "v")]):
            fld = Phi[c, k]
            vma = max(abs(fld.min()), abs(fld.max()))
            im = axes[k, comp].imshow(fld.reshape(ny - 2, nx - 2), origin="lower",
                                       extent=[0, 1, 0, 1], aspect="equal",
                                       cmap="RdBu_r", vmin=-vma, vmax=vma)
            fig.colorbar(im, ax=axes[k, comp], fraction=0.046, pad=0.02)
            axes[k, comp].set(title=f"POD mode {k+1}  {lbl}", xlabel="x", ylabel="y")
    fig.suptitle("POD basis modes (first 6)", fontweight="bold", fontsize=13)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "14_pod_mode_fields.png", dpi=250)
    plt.close(fig)

    # =========================================================================
    #  PLOT 15  —  DEIM interpolation error vs. number of modes m
    # =========================================================================
    test_nl = bf.nonlinear(nx, ny, t[nsteps // 2], test_re, delta, Qf[:, nsteps // 2])
    m_sweep = list(range(2, min(m_deim + 1, Unl.shape[1] + 1), 2))
    deim_interp_errs = []
    from .rom import deim_indices as _deim
    for mm in m_sweep:
        Um = Unl[:, :mm]
        pp = _deim(Um)
        # Coefficients that interpolate the test nonlinear snapshot at DEIM points.
        c_ = np.linalg.solve(Um[pp, :], test_nl[pp])
        approx = Um @ c_
        deim_interp_errs.append(float(np.linalg.norm(test_nl - approx) / np.linalg.norm(test_nl)))
    with figure(OUT / "15_deim_interpolation_error.png", WIDE) as (fig, ax):
        ax.semilogy(m_sweep, deim_interp_errs, "o-", c=COLORS["DEIM"], ms=5)
        ax.set(xlabel="Number of DEIM modes m", ylabel=r"$\|N-U_m(P^TU_m)^{-1}N_s\|/\|N\|$",
               title="DEIM interpolation error on held-out nonlinear snapshot")
        ax.axhline(1e-15, color="#ccc", ls=":", lw=0.5)

    # =========================================================================
    #  PLOT 16  —  ECSW weight spatial map + histogram
    # =========================================================================
    fig = plt.figure(figsize=(12, 4.5), dpi=250)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.6], wspace=0.25)
    ax_map = fig.add_subplot(gs[0, 0])
    ax_hist = fig.add_subplot(gs[0, 1])
    wmap = np.zeros(nint)
    wmap[cells] = w
    wmap_img = wmap.reshape(ny - 2, nx - 2)
    im = ax_map.imshow(wmap_img, origin="lower", extent=[0, 1, 0, 1], aspect="equal",
                        cmap="YlOrRd", vmin=0, vmax=np.max(w) if len(w) > 0 else 1)
    fig.colorbar(im, ax=ax_map, fraction=0.046, pad=0.02)
    ax_map.set(title=f"ECSW weights ({len(cells)} cells)", xlabel="x", ylabel="y")
    if len(w) > 0:
        nonzero = w[w > 1e-12]
        ax_hist.hist(nonzero, bins=25, color=COLORS["ECSW"], edgecolor="white", linewidth=0.4)
        ax_hist.set(xlabel="Weight value", ylabel="Count", title="Weight distribution")
        ax_hist.axvline(np.median(nonzero), color="k", ls="--", lw=0.8,
                        label=f"Median={np.median(nonzero):.2e}")
        ax_hist.legend(fontsize=7)
    else:
        ax_hist.text(0.5, 0.5, "No cells selected", ha="center", va="center")
        ax_hist.set(title="Weight distribution")
    fig.suptitle("ECSW cell weights (Dirichlet)", fontweight="bold", fontsize=13)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "16_ecsw_weights.png", dpi=250)
    plt.close(fig)

    # =========================================================================
    #  PLOT 17  —  GNAT residual basis quality (gappy-POD reconstruction error)
    # =========================================================================
    test_res = bf.residual(nx, ny, dt, t[nsteps // 2], test_re, delta,
                           Qf[:, nsteps // 2], Qf[:, nsteps // 2 - 1])
    m_gnat_sweep = list(range(rR, min(m_gnat + 1, PhiR.shape[0] + 1), max(1, (m_gnat - rR) // 4)))
    gnat_quality = []
    for mm in m_gnat_sweep:
        rows_s = gnat_sample_indices(PhiR[:, :min(mm, PhiR.shape[1])], mm)
        if hasattr(rows_s, '__iter__'):
            Pmat = PhiR[rows_s, :]
            y = test_res[rows_s]
            coeffs = np.linalg.lstsq(Pmat, y, rcond=None)[0]
            recon = PhiR @ coeffs
            gnat_quality.append(float(np.linalg.norm(test_res - recon) / np.linalg.norm(test_res)))
    if gnat_quality:
        with figure(OUT / "17_gnat_residual_quality.png", WIDE) as (fig, ax):
            ax.semilogy(m_gnat_sweep, gnat_quality, "o-", c=COLORS["GNAT"], ms=5)
            ax.set(xlabel="Number of sample equations m",
                   ylabel=r"$\|R-\Phi_R\Phi_R^\dagger R_s\|/\|R\|$",
                   title="Gappy-POD residual reconstruction error")
            ax.axhline(1e-15, color="#ccc", ls=":", lw=0.5)

    # =========================================================================
    #  PLOT 18  —  u vs v instantaneous error over time (two subplots)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=250)
    for ci, (cslice, clbl) in enumerate([(slice(0, nint), "u-error"),
                                          (slice(nint, 2 * nint), "v-error")]):
        ax = axes[ci]
        for nm in ["Projection", "POD-G", "DEIM", "ECSW", "GNAT"]:
            if nm in Qs:
                err_comp = np.linalg.norm(
                    Qs[nm][cslice] - Qf[cslice], axis=0) / np.maximum(
                    np.linalg.norm(Qf[cslice], axis=0), 1e-14)
                mark = max(1, len(err_comp) // 20)
                ax.semilogy(t, err_comp, c=_pick_color(nm), marker=_pick_marker(nm),
                            ms=2.8, markevery=mark, label=nm)
        ax.set(xlabel="Time", ylabel=clbl, title=f"{clbl} over time")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("u / v error separated", fontweight="bold", fontsize=13)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "18_uv_error_separated.png", dpi=250)
    plt.close(fig)

    # =========================================================================
    #  PLOT 19  —  Phase portrait: a_1(t) vs a_2(t) in reduced coordinates
    # =========================================================================
    A_fom = Phi.T @ (Qf - qref[:, None])
    with figure(OUT / "19_phase_portrait.png", (7, 5.5)) as (fig, ax):
        ax.plot(A_fom[0, :], A_fom[1, :], "-", c=COLORS["FOM"], label="FOM", lw=2, zorder=1)
        ax.scatter(A_fom[0, 0], A_fom[1, 0], c=COLORS["FOM"], s=60, marker="o", zorder=5)
        ax.scatter(A_fom[0, -1], A_fom[1, -1], c=COLORS["FOM"], s=80, marker="D", zorder=5)
        for nm in ["POD-G", "DEIM", "ECSW", "GNAT"]:
            if nm in Qs:
                a_rom = Phi.T @ (Qs[nm] - qref[:, None])
                ax.plot(a_rom[0, :], a_rom[1, :], "--", c=_pick_color(nm), label=nm,
                        lw=1.3, alpha=0.85)
                ax.scatter(a_rom[0, -1], a_rom[1, -1], c=_pick_color(nm), s=65, marker="D")
        ax.set(xlabel=r"$a_1$", ylabel=r"$a_2$",
               title=f"Phase portrait (rank {r} POD coordinates)")
        ax.legend(fontsize=7)
        ax.annotate("start", (A_fom[0, 0], A_fom[1, 0]), textcoords="offset points",
                    xytext=(8, 8), fontsize=7, color=COLORS["FOM"])
        ax.annotate("end", (A_fom[0, -1], A_fom[1, -1]), textcoords="offset points",
                    xytext=(8, -12), fontsize=7, color=COLORS["FOM"])

    # =========================================================================
    #  PLOT 20  —  Large-Δt robustness (re-run ROMs at 2×, 4× time step)
    # =========================================================================
    dt_factors = [1, 2, 4]
    dt_errors = {nm: [] for nm in ["POD-G", "DEIM", "ECSW", "GNAT"]}
    dt_times  = {nm: [] for nm in ["POD-G", "DEIM", "ECSW", "GNAT"]}
    for factor in dt_factors:
        dt_c = dt * factor
        nsteps_c = max(nsteps // factor, 2)
        Qf_c, _ = bf.solve(nx, ny, nsteps_c, dt_c, test_re, delta, nsteps_c)
        data_c = ReducedModelData(nx, ny, dt_c, delta, qref, Phi)
        slv_c = ROMSolvers(bf, data_c)
        A_g, tm_g = slv_c.galerkin(test_re, nsteps_c)
        dt_errors["POD-G"].append(relative_trajectory_error(slv_c.reconstruct(A_g), Qf_c))
        dt_times["POD-G"].append(tm_g)
        A_d, tm_d = slv_c.deim(test_re, nsteps_c, Unl, p)
        dt_errors["DEIM"].append(relative_trajectory_error(slv_c.reconstruct(A_d), Qf_c))
        dt_times["DEIM"].append(tm_d)
        A_e, tm_e = slv_c.ecsw(test_re, nsteps_c, cells, w)
        dt_errors["ECSW"].append(relative_trajectory_error(slv_c.reconstruct(A_e), Qf_c))
        dt_times["ECSW"].append(tm_e)
        A_gn, tm_gn = slv_c.gnat(test_re, nsteps_c, PhiR, gids)[:2]
        dt_errors["GNAT"].append(relative_trajectory_error(slv_c.reconstruct(A_gn), Qf_c))
        dt_times["GNAT"].append(tm_gn)
    with figure(OUT / "20_large_dt_robustness.png", (7, 5.5)) as (fig, ax):
        for nm in dt_errors:
            ax.semilogy([dt * f for f in dt_factors], dt_errors[nm],
                        "o-", c=_pick_color(nm), marker=_pick_marker(nm), ms=6, label=nm)
        ax.set(xlabel=r"Time step $\Delta t$", ylabel="Relative trajectory error",
               title="Large-dt robustness (Dirichlet benchmark)")
        ax.set_xscale("log")
        ax.legend()

    # =========================================================================
    # Save compressed NPZ of key fields for post-hoc analysis
    # =========================================================================
    np.savez_compressed(NPZ, times=t, Qfom=Qf, Qproj=Qproj, Qpod=Qs["POD-G"],
                        Qdeim=Qs["DEIM"], Qecsw=Qs["ECSW"], Qgnat=Qs["GNAT"],
                        qref=qref, Phi=Phi, deim_ids=p, ecsw_cells=cells,
                        ecsw_weights=w, gnat_ids=gids)

    print("\nDone.  20 plots → results/")
    return payload


if __name__ == "__main__":
    main()
