# MOC Python Port — Status & Next Steps

## Stage 1 — DONE
Physics modules, ported and compiling:
- moc/config.py        - Config dataclass (replaces MATLAB globals)
- moc/geometry.py       - port of AREA.m, vectorized, supports parametrized
                          segments for future exhaust-geometry optimization
- moc/thermo.py          - port of THERMO.m (speed of sound)
- moc/combustion.py       - port of COMBUST.m, explicit CombustionState
                            object instead of globals
- moc/inject.py            - port of INJECT.m (fixed undefined-variable
                              bug: `k` -> `ka` in the mass-flow formula)
- moc/moc_points.py         - ports of INTER.m, CONTACT.m, OPEN_subin_L.m,
                               OPEN_subin_R.m, OPEN_subout_L.m,
                               OPEN_subout_R.m (predictor-corrector MOC
                               point solvers)

## Stage 2 — DONE (this package)
moc/mesh.py: the main driver loop, `simulate(cfg, geom, verbose=False) ->
MeshResult`. Line-by-line transliteration of MESH.m, including:
  - (n+2) x m state arrays (Pdat, Rdat, Udat, X, T, I), padded with an
    unused row/column 0 so 1-based MATLAB indices translate directly
  - per-timestep combustion trigger (launch vs. running mode, ks1/ks2 and
    kc1/kc2 burn-zone index ranges)
  - per-grid-point classification switch (I(k,j) == 1/2/3/4/251/252):
    AK end, interior point, RT (open) end, contact-surface point, and the
    two post-sweep "interpolate, don't solve" passes
  - dynamic contact-surface formation + the row-shift logic that inserts
    2 CS rows into I/X each step once a CS exists
  - flame-front penetration through the AK (Xafl) and the
    ignition-into-running-mode trigger (mass-of-air / injected-fuel-mass
    accumulation, kept on CombustionState.Ga/Gf to match the original
    shared-globals behavior)

A few things that look like bugs in MESH.m were deliberately preserved
rather than "fixed", since the goal of this stage is a faithful port to
validate against, not a redesign. They're called out in the mesh.py module
docstring: the Rdat(n,j) vs Pdat/Udat(n,j) seeding asymmetry when a contact
surface first forms, the injector-pressure averaging loop that only keeps
the last sample instead of an actual average, and the fact that I(k,j) for
the right-end boundary always re-triggers at the fixed row n in every new
time column (because I is fully pre-allocated for all columns up front and
only patched locally) rather than tracking a moving row index.

Smoke-tested: a short quiescent run (small Tcomp) produces no NaN/Inf and
stays at/near atmospheric P/T, and a full default-length run (n=282,
m=401, dt=2e-6s, Tcomp=0.0008s) completes in ~16s with no NaN/Inf anywhere
in P/U/R and pressure/temperature staying bounded near atmospheric
conditions throughout (sane for this short a physical window with no real
valve/CS excitation yet). This is *not* yet a validated match against
MATLAB output -- that's Stage 3.

## Stage 3 — DONE
Validation: run MESH_original.m in MATLAB/Octave (or get cached output)
for the same Config and compare Pdat/Udat/Rdat/X/I arrays column-by-column
against moc/mesh.py's simulate() output. Octave is a free option if MATLAB
isn't available -- watch for any subtle behavioral differences (e.g.
`fix()` vs Python's `int()` on negative numbers, though none of the
divisions here should go negative).

Validated via Octave 8.4.0 (free MATLAB-compatible runtime, installed
in the container). All Octave helper stubs (AREA, COMBUST, INJECT, INTER,
CONTACT, OPEN_subout_L/R, OPEN_subin_L/R) were written to match the
Stage 1 Python ports exactly, then MESH_original.m was run under Octave
to produce a reference moc_ref.mat.

Comparison result (n=282, m=401, full default run):
  Pdat : max_abs_err = 0.0e+00  EXACT match
  Udat : max_abs_err = 1.76e-19  (< machine epsilon, FP rounding only)
  Rdat : max_abs_err = 4.89e-15  (< machine epsilon, FP rounding only)
  X    : max_abs_err = 0.0e+00  EXACT match
  I    : max_abs_err = 0.0e+00  EXACT match

np.allclose(rtol=1e-6, atol=1e-6) passes for all five arrays.

**To continue:** open a new chat, say "continue MOC Python port, Stage 5:
numba + batch runner", and attach this zip.

## Stage 4 — DONE
moc/plotting.py: port of MESH.m's 2x2 summary figure --
  - plot_pressure_vs_x / plot_velocity_vs_x / plot_density_vs_x: P/U/R(X)
    snapshots at t-fractions [0.1, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]*Tcomp
    (subplots 221/223/224)
  - plot_pressure_vs_t: the P(t) "realization at a fixed point" panel
    (subplot 222). MESH.m's original plots `Pdat(85,:)` seven times under
    seven colors instead of seven distinct points -- almost certainly a
    copy/paste bug. Reproduced faithfully by default (`fix_point7_bug=False`)
    for validation parity; pass `fix_point7_bug=True` to get 7 evenly-spaced
    probe points instead, which is what the panel's title/legend intent
    suggests. `probe_index` (1-based, matches MATLAB k) replaces the
    hard-coded 85 so other grids don't silently go out of bounds.
  - plot_summary(result, cfg, ...): the full 2x2 figure, returns (fig, axes)

main.py: runnable example -- `python main.py [--out FILE] [--verbose]
[--fix-point7-bug] [--with-geometry] [--geometry-out FILE]`. Builds the
default Config/Geometry, runs simulate(), prints a timing + P/T range +
final CombustionState summary, and saves the summary figure (default
moc_summary.png). Confirmed working end-to-end: default run completes in
~25s and produces a sane plot (small ripples of order 0.04 Pa / 1e-7
kg/m3 on an atmospheric background, consistent with Stage 2/3's note that
the default short run has no real valve/CS excitation yet).

Also added (post-Stage-4 follow-up): geometry preview plotting, since
MESH.m's own geometry-preview subplot was commented out. `plot_geometry`
(and `plot_geometry_from_result`) in moc/plotting.py draw the duct radius
profile R(X) as a mirrored "pipe" shape with segment boundaries marked, so
a custom `GeometrySegment` list (tapered exhaust shapes, etc. -- relevant
for Stage 6's optimizer) can be sanity-checked visually before running a
full simulation. `--geometry-out FILE` on main.py saves a standalone
geometry plot without running the solver; `--with-geometry` adds it as a
3rd panel to the main summary figure. Verified against both the default
constant-radius geometry and a hand-built tapered Geometry.

Also added (post-Stage-4 follow-up #2): wave animations, since static
snapshot overlays make it hard to see propagation direction/speed at a
glance. `animate_field(result, cfg, field="P"|"U"|"R"|"T", ...)` animates
one field along X over the whole run; `animate_summary(result, cfg,
fields=("P","U","R"), ...)` stacks several fields sharing an X axis and a
single time readout (the animated counterpart of `plot_summary`'s three
X-panels). Both return a `matplotlib.animation.FuncAnimation`;
`save_animation(anim, path, fps=..., dpi=...)` writes it to `.mp4` (via
ffmpeg, confirmed present on this machine) or `.gif` (via Pillow, no
external binary needed). `frame_stride` skips time-columns to keep
render/save time reasonable -- full m=401 default run: ~15s to render a
single-field animation, ~20-25s for the 3-field summary at stride 2-4.
Wired into main.py: `--animate {P,U,R,T}` / `--animate-summary`,
`--animate-out FILE` (`.mp4` or `.gif`), `--animate-stride N`,
`--animate-fps N`. Verified: extracted individual GIF frames and confirmed
the pressure pulse visibly moves along X frame-to-frame as expected.

## Stage 5 — TODO
Performance: numba @njit on moc_points.py functions (they're already
written as plain-float functions, ready for it) and the mesh.py inner
loop, plus a batch/parameter-sweep runner for generating PINN training
data.

## Stage 6 — TODO
Exhaust-pipe geometry optimizer: wrap the solver in an objective
function (e.g. target pressure trace at a given point) and drive
moc/geometry.py's segment radius functions with scipy.optimize or
optuna.


## Stage 5 — DONE (physics upgrade: friction + heat transfer)

### New modules
- `moc/friction.py`: Churchill (1977) explicit friction factor (all regimes, no iteration),
  `quasi_steady_source()` for Darcy-Weisbach C+/C- corrections, `brunone_source()` for
  the Brunone-Vitkovský IAB unsteady friction model (one coefficient k_B, better multi-cycle
  damping). Literature: Wylie & Streeter (1993); Vitkovský et al. (2006).
- `moc/heat_transfer.py`: `newtonian_q()` lumped wall HTC model (U_wall [W/m²K]),
  `heat_source_T0()` correction to path-line compatibility equation. Literature:
  Helgaker et al. (2008, 2014); Chaczykowski (2010).

### Changes to existing modules
- `config.py`: `friction_model` ("none"/"quasi_steady"/"brunone"), `heat_model`
  ("none"/"isothermal"/"newtonian"), `pipe_roughness`, `mu_gas`, `brunone_k`,
  `U_wall`, `T_ambient`. Defaults reproduce original PhD solver exactly.
- `moc_points.py`: TP ±= friction source at C+ foot; TM ±= friction source at C- foot;
  T0 += heat source at path-line foot. Applied to all 6 point-type functions.
  Lazy area evaluation in `_heat_source` avoids geometry boundary errors.
- `main.py`: `--friction`, `--heat`, `--pipe-roughness`, `--t-ambient` CLI flags.
- `tests/test_smoke.py`: 15 tests (was 5). New: Churchill factor unit tests
  (laminar exact, turbulent range, zero flow), quasi-steady sign symmetry,
  all three models run without error, friction measurably changes output at
  realistic pipeline velocities (5 m/s), invalid model names rejected.
- `PHYSICS_UPGRADE.md`: literature review and model selection rationale.

### Verification
- All 15 tests pass.
- Churchill factor: Re=115909, f=0.0220 (agrees with Moody diagram for commercial steel).
- Friction produces 0.82 Pa max pressure difference at Uini=5 m/s over 0.8ms run.
- Both models backward-compatible: `Config()` defaults give identical output to pre-Stage-5.

## Stage 6 — TODO
numba JIT on `moc_points.py` (swap np.sqrt/log for math.sqrt/log, add @njit).
Target: < 1 s/run for default grid. Needed before batch sweeps and FNO training.

## Stage 7 — TODO
Network topology: junction boundary condition (N-pipe pressure equality + mass
continuity), multi-pipe graph runner. Required for Mosgas gas distribution application.
