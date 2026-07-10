#!/usr/bin/env python3
"""
Runnable example: run the MOC simulation with default Config/Geometry,
print a brief summary, and save the MESH.m-equivalent 2x2 summary plot.

Usage:
    python main.py [--out FILE] [--verbose] [--fix-point7-bug]
                    [--with-geometry] [--geometry-out FILE]
                    [--friction {none,quasi_steady,brunone}]
                    [--heat {none,isothermal,newtonian}]
                    [--animate FIELD] [--animate-out FILE]
                    [--animate-summary] [--animate-stride N] [--animate-fps N]
"""
from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt

from moc.config import Config
from moc.geometry import default_geometry
from moc.mesh import simulate
from moc.plotting import (
    plot_summary, plot_geometry, animate_field, animate_summary, save_animation,
)
from moc.xt_diagram import plot_xt_field, plot_xt_with_chars, animate_xt


def main():
    parser = argparse.ArgumentParser(description="Run the MOC duct simulation.")
    parser.add_argument("--out", default="moc_summary.png",
                         help="output image path for the summary plot (default: moc_summary.png)")
    parser.add_argument("--verbose", action="store_true",
                         help="print TimeStep=j progress like the original MATLAB script")
    parser.add_argument("--fix-point7-bug", action="store_true",
                         help="plot 7 distinct probe points in the P(t) panel instead of "
                              "reproducing MESH.m's repeated-point plotting bug")
    parser.add_argument("--with-geometry", action="store_true",
                         help="add a duct-geometry preview panel to the summary plot")
    parser.add_argument("--geometry-out", default=None,
                         help="also save a standalone geometry-profile plot to this path "
                              "(skips running the simulation, e.g. to sanity-check a custom "
                              "Geometry before a full run)")
    # ── Physics models ────────────────────────────────────────────────────────
    parser.add_argument("--friction", choices=["none", "quasi_steady", "brunone"],
                         default="none",
                         help="wall friction model: 'none' (default, original adiabatic model), "
                              "'quasi_steady' (Darcy-Weisbach + Churchill 1977), "
                              "'brunone' (quasi-steady + Brunone-Vitkovský unsteady correction)")
    parser.add_argument("--heat", choices=["none", "isothermal", "newtonian"],
                         default="none",
                         help="wall heat transfer: 'none' (default, adiabatic), "
                              "'isothermal' (T pinned to T_ambient, best for buried low-ΔT networks), "
                              "'newtonian' (lumped U_wall coefficient, see Config.U_wall)")
    parser.add_argument("--pipe-roughness", type=float, default=5e-5,
                         help="absolute pipe roughness ε [m] for friction models (default: 5e-5, "
                              "commercial steel)")
    parser.add_argument("--t-ambient", type=float, default=283.0,
                         help="ambient/soil temperature [K] for heat models (default: 283 K = 10°C)")
    # ── Animation ─────────────────────────────────────────────────────────────
    parser.add_argument("--animate", choices=["P", "U", "R", "T"], default=None,
                         help="also save an animation of one field's wave propagating "
                              "along X over time (in addition to the static summary plot)")
    parser.add_argument("--animate-summary", action="store_true",
                         help="also save a combined P/U/R animation (like --animate but all "
                              "three fields stacked together); overrides --animate")
    parser.add_argument("--animate-out", default=None,
                         help="output path for the animation; extension picks the writer "
                              "('.mp4' needs ffmpeg on PATH, '.gif' needs only Pillow). "
                              "Default: moc_wave.mp4")
    parser.add_argument("--animate-stride", type=int, default=2,
                         help="use every Nth time-step as an animation frame (default: 2). "
                              "Higher = faster to render, choppier playback.")
    parser.add_argument("--animate-fps", type=int, default=20,
                         help="animation playback speed in frames/sec (default: 20)")
    # ── x-t diagram ───────────────────────────────────────────────────────────
    parser.add_argument("--xt", default=None,
                         help="save a static x-t space-time heatmap to this path "
                              "(shows the full P/U/ρ/T field over the complete run in one image)")
    parser.add_argument("--xt-animate", default=None,
                         help="save an animated x-t diagram to this path (.mp4 or .gif) — "
                              "builds the x-t plane progressively with characteristic lines")
    parser.add_argument("--xt-field", choices=["P", "U", "R", "T"], default="P",
                         help="field to plot in x-t diagram (default: P)")
    parser.add_argument("--xt-chars", action="store_true",
                         help="overlay approximate C⁺ and C⁻ characteristic lines on the x-t diagram")
    args = parser.parse_args()

    cfg = Config(
        friction_model=args.friction,
        heat_model=args.heat,
        pipe_roughness=args.pipe_roughness,
        T_ambient=args.t_ambient,
    )
    geom = default_geometry()

    if args.geometry_out:
        fig, ax = plt.subplots(figsize=(10, 3))
        plot_geometry(geom, cfg, ax=ax)
        fig.tight_layout()
        fig.savefig(args.geometry_out, dpi=150)
        print(f"Saved geometry profile to {args.geometry_out}")
        return

    print(f"Running simulation: n={int(round(cfg.L / cfg.dX + 1))}, "
          f"m={int(round(cfg.Tcomp / cfg.dt + 1))}, dt={cfg.dt}s, Tcomp={cfg.Tcomp}s")
    print(f"  friction={cfg.friction_model}  heat={cfg.heat_model}")
    t0 = time.perf_counter()
    result = simulate(cfg, geom, verbose=args.verbose)
    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.2f}s.")

    n2 = result.n + 2
    Pmax = result.Pdat[1:n2 + 1, 1:result.m + 1].max()
    Pmin = result.Pdat[1:n2 + 1, 1:result.m + 1].min()
    Tmax = result.Tdat[1:n2 + 1, 1:result.m + 1].max()
    Tmin = result.Tdat[1:n2 + 1, 1:result.m + 1].min()
    print(f"Pressure range over the run: [{Pmin:.1f}, {Pmax:.1f}] Pa "
          f"(atmospheric Pa={cfg.Pa:.1f} Pa)")
    print(f"Temperature range over the run: [{Tmin:.1f}, {Tmax:.1f}] K "
          f"(atmospheric Ta={cfg.Ta:.1f} K)")
    print(f"Combustion state at end of run: {result.cstate}")

    fig, _ = plot_summary(result, cfg, geom if args.with_geometry else None,
                           fix_point7_bug=args.fix_point7_bug,
                           include_geometry=args.with_geometry)
    fig.savefig(args.out, dpi=150)
    print(f"Saved summary plot to {args.out}")

    if args.animate or args.animate_summary:
        anim_out = args.animate_out or "moc_wave.mp4"
        t0 = time.perf_counter()
        if args.animate_summary:
            _, anim = animate_summary(result, cfg, frame_stride=args.animate_stride,
                                       fps=args.animate_fps)
        else:
            anim = animate_field(result, cfg, field=args.animate,
                                  frame_stride=args.animate_stride, fps=args.animate_fps)
        save_animation(anim, anim_out, fps=args.animate_fps)
        print(f"Saved animation to {anim_out} ({time.perf_counter() - t0:.1f}s to render)")

    if args.xt:
        t0 = time.perf_counter()
        if args.xt_chars:
            fig, ax = plt.subplots(figsize=(9, 6))
            plot_xt_with_chars(result, cfg, field=args.xt_field, ax=ax)
        else:
            fig, ax = plt.subplots(figsize=(9, 6))
            plot_xt_field(result, cfg, field=args.xt_field, ax=ax)
        fig.tight_layout()
        fig.savefig(args.xt, dpi=150)
        print(f"Saved x-t diagram to {args.xt} ({time.perf_counter() - t0:.1f}s)")

    if args.xt_animate:
        t0 = time.perf_counter()
        anim = animate_xt(result, cfg, field=args.xt_field,
                           show_characteristics=args.xt_chars,
                           frame_stride=args.animate_stride,
                           fps=args.animate_fps)
        save_animation(anim, args.xt_animate, fps=args.animate_fps)
        print(f"Saved x-t animation to {args.xt_animate} "
              f"({time.perf_counter() - t0:.1f}s to render)")


if __name__ == "__main__":
    main()

