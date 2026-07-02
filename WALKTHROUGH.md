# MOC Duct Solver — Architecture & Workflow Walkthrough

This document explains what this codebase actually *does*, how the pieces
fit together, and how to extend it. It's written for two audiences at
once: you (re-orienting yourself after the Python port) and anyone you
hand the repo to later (a collaborator, a LinkedIn reader who clones it,
or future-you in six months).

---

## 1. What problem is this solving?

The solver models **1D unsteady compressible flow in a duct with varying
cross-section**, coupled to a simplified **combustion-chamber model**
(fuel injection + Arrhenius-type heat release) and an **aerodynamic
valve** at one end. Physically, this is the class of problem behind
things like: pulsejet / free-piston engine exhaust tuning, two-stroke
expansion-chamber design, or any resonance-driven exhaust/intake duct
where wave reflections (not just steady flow) determine performance.

The governing equations are the **1D unsteady Euler equations** for a
duct of varying area A(x):

- Continuity, momentum, energy — the standard compressible-flow triplet,
  written in **characteristic form**: two acoustic characteristics
  (C+, C-, carrying pressure/velocity information at speed u±a) plus one
  path line (advecting entropy/density at speed u).

Instead of a finite-volume/finite-difference discretization on a fixed
grid, the code uses the **Method of Characteristics (MOC)**: at every new
time level, each grid point's state is found by tracing the C+, C-, and
path-line characteristics *backward* to the previous time level, where
they land between two known grid points, and interpolating. This is why
`moc_points.py` is full of small iterative "locate where this
characteristic came from, then solve 3 equations for the new point"
routines rather than a single global matrix solve — MOC is inherently a
point-by-point, physically-exact-for-1D-inviscid-flow method, which is
exactly why it's so much cheaper than a full 2D/3D CFD run: no mesh to
converge, no numerical diffusion to tune, and it captures shock/wave
reflections essentially exactly for the 1D case.

**That's the "light weight pre-CFD" value proposition in one sentence:**
MOC gives you the *wave dynamics* (pressure pulses, reflections, timing)
of a duct design in seconds, so you can screen 50 geometries before
committing to one for a multi-hour 3D CFD run.

---

## 2. The physical system, piece by piece

```
   [AK: aerodynamic         [duct: varying area A(x),         [RT: open end,
    valve, k=1]              possible contact surface]          k=n+2]
        |                          |                                |
        |<---------------------- L = 0.843 m ------------------------>|
        |
        +-- combustion chamber (volume Vk) sits "before" the AK,
            connected via the injector + flame-front-through-AK model
```

- **AK end (left, k=1):** an "aerodynamic valve" — not a mechanical
  flap, but a fluidic one-way-ish behavior driven purely by local flow
  direction (`zav` flag: 0 = outflow from the duct into the chamber
  region, 1 = intake). When flow reverses at this boundary, that's the
  trigger for fuel injection and eventually flame-front propagation into
  the chamber (`inject.py`, the `zafl`/`Xafl` bookkeeping in `mesh.py`).
- **RT end (right, k=n+2):** an open end to atmosphere. Same idea, flag
  `z`: 0 = outflow to atmosphere, 1 = inflow from atmosphere. When
  inflow starts here, a **contact surface (CS)** is created — the
  interface between "duct gas" and "atmosphere gas that got sucked back
  in," which has a density discontinuity but continuous pressure/velocity.
  This is why there's a whole `contact()` solver and why `mesh.py` has
  to dynamically insert new grid rows to track the CS as it moves.
- **Combustion chamber (volume `Vk`):** not spatially resolved — it's a
  lumped 0D model. `combustion.py` tracks a fuel-burn-fraction ODE
  (`combust()`) which is really a simplified Arrhenius/Vibe-type burn
  rate law, gated by a two-phase state machine: **launch** (`St=0`, an
  assumed initial charge to get combustion started) then **running mode**
  (`St=1`, charge composition set by tracked injected fuel mass `Gf` and
  entrained air mass `Ga`).
- **Injector (`inject.py`):** compressible orifice flow (subcritical /
  choked, branching on pressure ratio vs. the critical ratio `_SIG`)
  through `_N_HOLES` holes, feeding `Gf`.
- **Geometry (`geometry.py`):** the duct's cross-sectional area profile
  A(x), used everywhere the characteristic equations need `∂(ln A)/∂x`
  (area-change terms in `TP`/`TM` inside `inter()`/`contact()`/the open-
  boundary solvers) — this is what actually couples "duct shape" to
  "wave behavior," and it's the natural knob for design exploration.

---

## 3. MATLAB → Python file map

| Original .m file(s)                              | Python module           | Role |
|---------------------------------------------------|--------------------------|------|
| (global block at top of MESH.m)                    | `config.py`              | All physical constants + numerical tolerances, one `Config` dataclass |
| `AREA.m`                                            | `geometry.py`             | Duct radius/area profile, now a list of `GeometrySegment`s instead of if/elseif |
| `THERMO.m`                                           | `thermo.py`               | Speed of sound `a = sqrt(ka*P/R)` |
| `COMBUST.m`                                           | `combustion.py`           | 0D fuel-burn-rate ODE + launch/running state machine |
| `INJECT.m`                                             | `inject.py`               | Injector mass-flow-rate model (**one bug fixed**, see §6) |
| `INTER.m`                                                | `moc_points.py: inter()`         | Interior-point MOC solve (3 characteristics → 3 unknowns) |
| `CONTACT.m`                                               | `moc_points.py: contact()`       | Contact-surface point solve (4 unknowns: both sides of the density jump) |
| `OPEN_subin_L.m` / `_R.m`                                   | `moc_points.py: open_subin_l/r()`  | Open-boundary, subsonic **inflow** from atmosphere |
| `OPEN_subout_L.m` / `_R.m`                                   | `moc_points.py: open_subout_l/r()` | Open-boundary, subsonic **outflow** to atmosphere |
| `MESH.m` (everything else — the driver loop)                   | `mesh.py: simulate()`             | Grid setup, main time loop, boundary-regime switching, CS row insertion, flame-front tracking |
| (commented-out plotting code at the end of MESH.m)                | `plotting.py`                     | Static snapshot plots — **and new**: geometry preview + animations (no MATLAB equivalent) |
| —                                                                    | `main.py`                          | CLI entry point tying it all together |

---

## 3.1 Project layout

```
moc_project/
├── main.py                  # CLI entry point (run sim, save plots/animations)
├── MESH_original.m          # reference: the original MATLAB driver (kept for diffing)
├── WALKTHROUGH.md           # this document
├── NEXT_STEPS.md            # stage-by-stage build log + roadmap (numba, PINN, ...)
│
└── moc/                     # the package — all solver logic lives here
    ├── __init__.py
    ├── config.py             # Config dataclass: physical constants + numerical tolerances
    ├── geometry.py            # Geometry / GeometrySegment: duct radius/area profile A(x)
    ├── thermo.py               # sound_speed(): a = sqrt(ka*P/R)
    ├── combustion.py            # CombustionState + combust(): 0D fuel-burn ODE, launch/running FSM
    ├── inject.py                 # inject(): injector orifice mass-flow-rate model
    ├── moc_points.py               # inter/contact/open_subin_*/open_subout_*: the point-by-point
    │                                #   characteristic solvers (the numerical core, one per boundary/
    │                                #   interior case — see §4.2 for the I-array dispatch)
    ├── mesh.py                     # simulate(): grid setup + main time-stepping driver loop
    └── plotting.py                  # plot_summary/plot_geometry/animate_field/... (static + animated)
```

**Reading order if this is your first pass through the code:** `config.py`
→ `geometry.py` (small, self-contained) → `thermo.py`/`combustion.py`/
`inject.py` (small physics pieces) → `moc_points.py` (the actual MOC math,
dense but each function is independent) → `mesh.py` (ties everything
together — read this last, once the pieces it calls are familiar) →
`plotting.py`/`main.py` (consumers, not solver logic).

---

## 4. Data model: how state is represented

This is the part most worth understanding before you touch anything,
because it's the part carried over most literally (deliberately) from
MATLAB.

### 4.1 The grid arrays

Every field (`Pdat`, `Rdat`, `Udat`, `Tdat`, `X`, `I`) is a 2D array
shaped `(n+3, m+1)`:

- **Row index `k`** = spatial grid point, 1..n+2 valid (0 and n+2+ are
  padding/scratch space used by the contact-surface row-insertion logic).
- **Column index `j`** = time step, 1..m valid (0 is unused padding).
- **Row/column 0 are intentionally wasted** so that `array[k, j]` in
  Python matches MATLAB's 1-based `array(k,j)` *exactly*, with no
  off-by-one translation anywhere in the algorithm. This was a deliberate
  choice for the port (see `mesh.py`'s module docstring) — it trades a
  small amount of wasted memory for the ability to diff the Python
  behavior against the original MATLAB line-by-line during validation.

### 4.2 The `I` (point classification) array

`I[k, j]` tells the solver *what kind of point* `(k,j)` is, which
determines which solver function handles it:

| `I` value | Meaning |
|---|---|
| 1 | AK boundary point (k=1) |
| 2 | Interior point (generic MOC `inter()` solve) |
| 3 | RT boundary point (k=n+2, or the current tail of the duct before a CS forms) |
| 4 | Contact-surface point (left and right side both get I=4) |
| 251 / 252 | "couldn't solve directly this step, needs post-sweep linear interpolation" (see §6) |
| 0 | Scratch / padding, ignored |

This is effectively a **per-point state machine encoded as data**, which
is very MATLAB-idiomatic (mutate a big pre-allocated array in place) but
reads unusually if you're expecting an object-oriented "each point is an
object with a type" design. It was kept as-is for the port rather than
refactored into e.g. an enum + dispatch table, again for line-by-line
validation against the original.

### 4.3 Global flags → explicit state

The handful of scalars that persisted across MATLAB's implicit workspace
(`St`, `Trs`, `Trr`, `zcom`, `Ga`, `Gf`, `x`) are now bundled into a single
`CombustionState` dataclass (`combustion.py`) that's created once per
`simulate()` call and passed around explicitly. Everything else
(`z`, `zav`, `w`, `Xafl`, `zq`, `zafl`, `jinj`, `jind`, `Xc1`, `Xc2`,
`CSLk/CSLj/CSRk/CSRj`) are local variables inside `simulate()`'s closure —
there is **no module-level mutable state** anywhere in this package,
which is what makes it safe to call `simulate()` many times in a loop
(e.g. for a parameter sweep) without cross-contamination between runs.
This matters a lot for goal #2 below (data generation for a PINN, or a
batch/optimization driver) — the MATLAB original would have needed a
`clear all` between runs to be safe; the Python port doesn't.

---

## 5. The main loop, at a glance

```
simulate(cfg, geom):
    n, m = grid sizing from cfg.L/cfg.dX and cfg.Tcomp/cfg.dt
    allocate Pdat, Rdat, Udat, Tdat, X, I   (all (n+3, m+1))
    seed column j=1 with uniform initial conditions (Pini, Rini, Uini)
    seed I: k=1 -> AK(1), k=2..n-1 -> interior(2), k=n -> RT(3)

    for j in 2..m:                          # time-stepping
        update combustion state for this step (launch vs running-mode
            heat release; determines dQq, the heat-addition term the
            interior solver needs in its k-range)

        for k in 1..n+2:                    # spatial sweep at fixed j
            branch on I[k, j]:
              AK(1)      -> open_subout_l / open_subin_l, with regime
                             switch (zav) on flow-direction reversal
              interior(2) -> inter(), with contact-surface-adjacency
                             checks that may defer the point to a
                             post-sweep interpolation instead (251/252)
              RT(3)       -> open_subout_r / open_subin_r, with regime
                             switch (z) on flow-direction reversal;
                             reversal here is also what SPAWNS a new
                             contact surface (I=4 points at k=n, n+1)
              CS(4)       -> handled separately below, not in this loop

        post-sweep: resolve any 251/252 points via plane linear
            interpolation between their now-known neighbors

        if a contact surface exists:
            advance it one step via contact(), and if it hasn't yet
            exited the duct, INSERT two new grid rows at its new
            position (shifting everything to its right down by 2 rows)
            -- this is why the arrays are over-allocated to (n+3, ...):
            there's headroom for this insertion

        track flame-front penetration through the AK into the chamber
            (Xafl), and once it's penetrated far enough and the local
            mean velocity has dropped below Uf, trigger the combustion
            chamber's air/fuel mass bookkeeping and flip into
            "running mode" combustion (cstate.zcom = 1)

    post-process: Tdat = Pdat / (Rg * Rdat)  (ideal gas law, only after
        the loop -- MATLAB never needed T during the solve itself)

    return MeshResult(...)
```

The single most important thing to internalize: **this is a sequential,
stateful sweep — not a vectorizable stencil update.** Every point's
solution depends on (a) already-computed neighbors at the *same* time
level (for CS-adjacency checks) and (b) dynamic, data-dependent
classification (which regime a boundary is in, whether a CS exists yet,
whether a point needs deferred interpolation). This is exactly why
`moc_points.py`'s docstring flags these functions as "intentionally not
vectorized" — and exactly why Stage 5 (numba `@njit` on the point solvers,
not on the outer loop) is the right next performance move, not a numpy
rewrite of the sweep itself.

---

## 6. What was *not* changed (and why)

Three deliberate design choices to be aware of before you "fix" anything:

1. **Known-odd behaviors preserved for validation parity.** `mesh.py`'s
   docstring lists three: the asymmetric seeding of `Rdat(n,j)` vs.
   `Pdat`/`Udat(n,j)` when a CS first forms; the injector-pressure
   averaging loop that only keeps the *last* value of a sum that's never
   accumulated; and I-array re-seeding after a CS exists. These read like
   bugs, and might *be* bugs, but they were reproduced exactly so the
   Python output could be validated bit-for-bit against MATLAB runs
   before anyone decides whether to fix them. **If you're using this for
   real engineering decisions, this list is where I'd start a review.**
2. **One bug was fixed:** `inject.py`'s mass-flow formula used an
   undefined MATLAB variable `k` (which would silently resolve to
   whatever `k` happened to be in the caller's workspace — almost
   certainly the *grid-point loop variable* from `mesh.py`, since that's
   the only `k` in scope at the time `INJECT.m` was called). It's now
   correctly `ka` (adiabatic index), matching every other use in that
   formula. This is flagged loudly in the module docstring.
   **This is the one place port behavior will differ numerically from
   old MATLAB runs — worth knowing if you ever compare against old results.**
3. **Two things checked but found already fixed** in the `.m` files you
   provided: the area-change term needing `a²` not `a` in `TP`/`TM`, and
   a stray `*1000` on `dt` that was reportedly an issue at some point
   (per project notes) — both already correct in the source, so no
   change was needed.

---

## 7. Plotting & visualization (`plotting.py`)

Two families of output, both operating on a `MeshResult` + `Config`:

- **Static** (`plot_summary`, `plot_pressure_vs_x/t`, `plot_velocity_vs_x`,
  `plot_density_vs_x`, `plot_geometry`): direct ports of MESH.m's
  commented/active plotting code — snapshots at several time fractions
  overlaid on one axes. Faithfully reproduces one likely bug (`§ P(t)
  panel plots the same point 7 times) with an opt-in fix flag.
- **Animated** (`animate_field`, `animate_summary`, `save_animation`):
  new, no MATLAB equivalent. Turns the snapshot-overlay idea into an
  actual `t`-indexed animation, which is dramatically clearer for seeing
  wave propagation direction/speed/reflection than eyeballing 7 overlaid
  curves. Exports to `.mp4` (ffmpeg) or `.gif` (Pillow).
- **Geometry preview** (`plot_geometry`): lets you sanity-check a custom
  duct shape *before* running a full simulation — increasingly important
  once you start parametrizing geometry for design exploration (§9).

---

## 8. Running it

```bash
# Default run + static summary plot
python main.py --out summary.png

# Add a geometry preview panel
python main.py --with-geometry --out summary.png

# Standalone geometry check (no simulation run, fast)
python main.py --geometry-out geometry.png

# Animated pressure wave
python main.py --animate P --animate-out wave.mp4 --animate-stride 2

# Animated P/U/R together
python main.py --animate-summary --animate-out wave.gif --animate-stride 4
```

Programmatically:

```python
from moc.config import Config
from moc.geometry import default_geometry
from moc.mesh import simulate

cfg = Config()                 # or Config(dX=..., dt=..., L=..., ...)
geom = default_geometry()      # or a custom Geometry(segments=[...])
result = simulate(cfg, geom)   # -> MeshResult (Pdat, Udat, Rdat, Tdat, X, T, I, ...)
```

**Important current limitation:** `cfg.Tcomp = 0.0008` s (0.8 ms) is a
very short simulated window — the default run shows essentially no wave
activity worth mentioning (pressure ripples of ~0.04 Pa on a 101325 Pa
background). This looks like it was set for fast iteration/testing during
the port, not as a physically meaningful run length. **Before drawing any
engineering conclusions or using this for a LinkedIn demo, you'll want to
run it for several combustion/wave cycles** — expect this to also expose
whether the intentionally-preserved odd behaviors from §6 actually matter
at longer run lengths (they may not have been exercised yet).

---

## 9. Extending it: the parametrized-geometry hook

`geometry.py` was specifically written so that duct shape is a clean
input, not something to hand-edit in the solver:

```python
from moc.geometry import Geometry, GeometrySegment, linear_taper, _const

geom = Geometry([
    GeometrySegment(0.00, 0.110, _const(0.0255)),
    GeometrySegment(0.110, 0.180, linear_taper(0.110, 0.180, 0.0255, 0.040)),
    GeometrySegment(0.180, 0.843, _const(0.040)),
])
result = simulate(Config(), geom)
```

This is the natural entry point for:
- **A design-space sweep** (vary segment lengths/radii, run `simulate()`
  for each, collect summary metrics like peak pressure or wave arrival
  timing) — this *is* the "fast pre-CFD screening" tool your PhD work was
  aiming at, and it already works today, just slowly (see §10).
- **Training-data generation for a surrogate model** (§11) — same idea,
  but you keep the full `Pdat/Udat/Rdat` field arrays, not just summary
  stats, and generate hundreds/thousands of runs across randomized
  geometry + operating-condition parameters.

---

## 10. Performance reality check

Current runtime: **~15-25 seconds per run** for the *default* config
(n=282 grid points, m=401 time steps, 0.8ms simulated) — pure Python,
no JIT, sequential point-by-point solve with nested iteration
(`ITL`=15, `ITC`=20 max inner iterations per point). That's roughly
**100k+ point-solves per second-of-runtime**, each doing a 3x3 or 4x4
linear solve plus trig/log/sqrt calls, in interpreted Python. It works,
but it will not scale to:
- Longer physical run times (multiple engine cycles) needed for
  meaningful engineering results,
- A batch sweep of more than a handful of geometries,
- An interactive tool where a user drags a geometry slider and expects
  sub-second feedback.

**This is a solved problem, not an open question** — `moc_points.py`
was explicitly written as plain-Python-float functions specifically so
each one can get a `@numba.njit` decorator with minimal rewriting
(swap `np.log`/`np.sqrt` for `math.log`/`math.sqrt` inside those
functions, since numba doesn't like numpy scalar ufuncs in scalar
contexts). That's Stage 5 on the roadmap (see `NEXT_STEPS.md`) and
should get you 20-100x, which would make interactive/batch use genuinely
practical. **Do this before either LinkedIn goal or the MVP goal**, not
after — it changes what demos and products are even possible to show.

---

## 11. Validation status

Right now, "correctness" rests entirely on **faithfulness to the
original MATLAB**, not on independent physical validation (comparison to
experimental data, an analytical solution, or a commercial CFD/1D-gas-
dynamics tool). That's a reasonable place to be for a code-port project,
but it's worth being explicit about the gap before using outputs to make
engineering claims publicly:

- No automated tests exist yet comparing this Python output numerically
  against saved MATLAB output for a fixed input.
- No comparison against a known analytical case (e.g., a simple shock
  tube, or resonance frequency of an open-open or open-closed pipe with
  no combustion) exists yet either, which would be a good, cheap
  sanity check independent of the MATLAB comparison.
- No comparison against your original PhD experimental data (if you
  still have it) has been done in this port.

None of this blocks either of your two goals immediately, but it changes
how confidently you can phrase claims (see §12).

---

## 12. Evaluating your two goals

### Goal A — LinkedIn post to establish yourself as a PINN specialist

**Reality check:** there is currently **no neural network anywhere in
this codebase.** MOC is a classical numerical method — elegant, and a
genuinely nice story ("I built this in my PhD 20 years ago, here's the
modern port"), but on its own it doesn't demonstrate PINN expertise any
more than posting a finite-difference heat-equation solver would. If the
post's *claim* is "I'm a PINN specialist" and the *content* is a MOC
solver with no ML in it, a technical audience will notice the gap
immediately — that's a credibility risk, not just a missed opportunity.

**What would make the claim true, and it's genuinely close:** you
already have the two hardest ingredients for a compelling PINN post:
1. A **physically exact, fast ground-truth generator** (MOC) —far better
   than the noisy/sparse data PINN tutorials usually start from.
2. A **clean parametrized input space** (`Geometry` segments) to
   generate diverse training data from.

Concretely, I'd scope a small, honest PINN add-on:
- Fix the physical setup to something simple (e.g., no combustion — just
  the duct + open boundaries, or even a plain shock-tube/pipe-resonance
  case) so the PINN has a tractable PDE to learn (1D unsteady Euler,
  no combustion source term).
- Train a small PINN (PyTorch, ~100-200 lines) to predict P(x,t) [and
  optionally U, R] given the duct geometry parameters, using the physics
  residual (the same characteristic-form PDEs this solver already
  encodes) plus MOC output as either supervision or validation data.
- **The post becomes:** "20 years ago I hand-coded a Method-of-
  Characteristics solver for duct gas dynamics in my PhD. Last month I
  ported it to Python. This month I trained a PINN to learn the same
  physics — here's MOC (ground truth, ~20s/run) vs. PINN (~2ms/run) on
  wave propagation through a duct, [gif of both side by side]." That is
  a genuinely strong, differentiated post — it's not "I read a PINN
  tutorial," it's "I have 20 years of domain physics + a real classical
  solver to validate against," which almost nobody posting PINN content
  has.
- Realistic scope: a first version of this is a few days of focused
  work, not months — the hard part (getting a correct, fast ground-truth
  generator) is already done.

**My advice:** don't post the MOC port alone under a "PINN specialist"
framing. Either (a) post it now under an honest framing — "resurrecting
a 20-year-old PhD solver in Python, here's what MOC gets you vs. CFD" —
which is a good post on its own merits and doesn't overclaim, or
(b) spend the few days to add the small PINN comparison first, then post
the combined story under the PINN framing. (b) is more work but is the
version that actually supports the "PINN specialist" positioning you
want, and it's not a big lift given what's already built.

### Goal B — Converting this into an MVP

**Reality check, market:** 1D gas-dynamics tools for engine/exhaust
tuning are not a green field — GT-Power, Ricardo WAVE, and Optimum Power
Technology's Engine Analyzer are entrenched, validated-for-decades,
OEM-trusted commercial tools. A solo MVP won't out-credential them for
automotive OEM work. The realistic wedge is **exactly the one you
described the original project as**: not "replace CFD/WAVE," but "cheap,
fast first-pass screening before committing to expensive tools" — for
users who don't have (or want to pay for) a WAVE license: hobbyists,
motorsport tuners, pulsejet/small-engine builders, students, or
early-stage concept screening inside a larger engineering org that *does*
have WAVE/CFD but wants to burn fewer license-hours on obviously-bad
geometries.

**Reality check, engineering gap between "solver" and "MVP":**
1. **Performance (§10) is the first blocker.** An MVP where a user drags
   a geometry slider needs sub-second-to-few-second feedback. At current
   pure-Python speed that's not there yet. This is the single highest-
   leverage piece of work — do it before building any UI.
2. **The physical model is currently one fixed topology** (AK valve +
   combustion chamber + duct, with several hardcoded scalars — `Xinj`,
   `Lcc`, `Vk`, `Lak` — describing a specific engine architecture, not a
   general one). `Geometry` already generalizes the *duct shape*
   beautifully; the combustion-chamber/valve/injector side does not yet
   generalize to "any engine a customer wants to model." **Decide
   deliberately how narrow the MVP's scope is** — I'd suggest keeping it
   exactly as narrow as what's already coded (this specific
   valve+chamber+duct architecture, geometry-parametrized) rather than
   trying to generalize the whole engine topology for v1. A narrow,
   working tool beats a broad, half-working one.
3. **Validation (§11) matters more for a product than for a demo.** If
   real users will make design decisions from this, the "faithfully
   reproduces some possibly-buggy 20-year-old MATLAB behavior" status
   quo (§6) needs to become "validated against known cases / experimental
   data" before you'd want to put it in front of paying customers. This
   doesn't have to block a *soft* MVP launch (free tool, clear "beta,
   screening-only, always validate final designs" messaging) but should
   block anything positioned as authoritative.
4. **Liability/framing:** be explicit in any product messaging that this
   is a *screening* tool, not a replacement for validated CFD/experimental
   testing before a real build — this protects you and matches the
   original honest framing of the PhD work.

**The synergy I'd actually recommend:** goals A and B compound if you
sequence them together rather than treating them as separate tracks.
A PINN surrogate trained on many MOC runs across your parametrized
geometry space isn't just a nice LinkedIn demo — **it's the actual
interactive backend an MVP needs.** MOC (even numba-accelerated) still
takes real time per run; a trained PINN surrogate is millisecond-fast
once trained, which is what makes a "drag the slider, see the pressure
wave update live" web tool actually feel good to use. Concretely:

```
MOC solver (numba-accelerated)  →  generates 1000s of labeled runs
      across randomized Geometry params
                    |
                    v
        Small PINN / neural surrogate
        trained on that data, physics-
        residual-regularized
                    |
                    v
   MVP web tool: user adjusts duct-shape sliders,
   PINN gives instant (ms) pressure-wave prediction;
   "verify with full MOC run" button for a slower,
   exact check before committing to a design
```

This gives you one coherent project (not two disconnected side quests):
the LinkedIn post documents the journey (classical solver → validated
data generator → neural surrogate), and the same surrogate is literally
the product. I'd sequence it as: **(1) numba Stage 5 →
(2) small PINN proof-of-concept on the simplified no-combustion case,
post about it → (3) if that lands well, scope the MVP's UI around the
trained surrogate, using full MOC as the "verify" fallback.**

---

## 13. Suggested next steps, in order

1. **Stage 5 (numba):** JIT the `moc_points.py` solvers. This unblocks
   everything else — longer runs, batch sweeps, and fast PINN
   training-data generation all need it.
2. **A minimal validation check:** at least one analytical sanity case
   (e.g., open-open pipe resonance frequency with no combustion) run
   through the solver and compared by hand. Cheap, and materially
   improves how confidently you can talk about this publicly.
3. **A longer, physically meaningful demo run** (multiple wave cycles,
   not the current 0.8ms default) — needed before any LinkedIn visual or
   MVP demo, since the current default run barely shows wave activity.
4. **Small PINN proof-of-concept** on a simplified (no-combustion) case,
   using MOC as ground truth — this is the LinkedIn post *and* the MVP's
   future interactive backend, done once.
5. **Decide MVP scope explicitly** (narrow: this exact engine topology,
   geometry-parametrized) before writing any UI code.
