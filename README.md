# MOC Solver for Valveless Pulsejet Engines

[![CI](https://github.com/Dynobite/moc-pulsejet-solver/actions/workflows/ci.yml/badge.svg)](https://github.com/Dynobite/moc-pulsejet-solver/actions/workflows/ci.yml)

A Python port of a 1D unsteady compressible-flow solver originally developed for
a PhD thesis on resonance-driven combustion in **valveless pulsejet engines with
aerodynamic valves** (2003, MATLAB). The solver uses the **Method of Characteristics
(MOC)** to model pressure-wave propagation, reflection, combustion, and contact-surface
dynamics in a variable-area resonance tube — the core physics that determines wave
timing, filling efficiency, and thrust in this class of engine.

![Wave animation](docs/wave_summary.gif)

---

## What is being modelled

The engine consists of three coupled components:

```
 [Aerodynamic valve (AK)]──[Combustion chamber]──[Resonance tube]──[Open end (atmosphere)]
   left boundary, k=1         lumped 0D model      variable A(x)     right boundary, k=n+2
   fluidic, no moving parts   Neumann/Arrhenius     the duct          open to atmosphere
```

- **Aerodynamic valve (AK):** a purely fluidic (no moving parts) check valve — its
  one-way behaviour emerges from pressure-driven flow reversal, not a mechanical flap.
  When flow reverses inward at the AK, the combustion cycle begins.
- **Combustion chamber:** modelled as a lumped 0D volume with quasi-isochoric heat
  addition. Fuel burn rate follows the Neumann bimolecular equation with an Arrhenius
  rate constant, calibrated experimentally (K = 2.8×10⁶ for a 55 mm diameter chamber).
  Ignition is triggered when mean charge velocity equals the diffusion flame speed at
  air excess ratio λ = 1.2.
- **Resonance tube:** the duct with user-defined variable cross-section A(x). This is
  the primary design parameter — tube geometry determines wave resonance frequency,
  reflection timing, and ultimately engine performance. It is fully parametrised in
  the Python port.
- **Open end (RT):** subsonic open boundary to atmosphere. Flow reversal here spawns
  a **contact surface** — the moving interface between duct gas and re-ingested
  atmospheric air — which is tracked explicitly throughout the simulation.

---

## ⚠️ Physical model assumptions and limitations

These are stated explicitly in Chapter 3 of the original PhD dissertation.
**Read them before drawing any engineering conclusions from solver output.**

### Governing equations
The solver implements the **1D unsteady Euler equations** — inviscid and
non-heat-conducting — not the Navier-Stokes equations. This is appropriate
for preliminary design where the dominant physics is wave dynamics, but it
means the following effects are **absent by construction**:

| Omitted effect | Practical consequence |
|---|---|
| **Wall friction** | Viscous attenuation of waves along long or narrow tubes is not captured; wave amplitudes and resonance sharpness will be overpredicted |
| **Wall heat transfer** | The model is fully adiabatic; temperature and pressure levels will be overpredicted relative to a real engine with convective/radiative losses to the duct wall |
| **Total pressure losses at open ends** | Intake losses at the AK and tube open end during the suction phase are not modelled; filling efficiency will be optimistically estimated |
| **External flow field** | The flow field outside the valve and tube openings is not modelled — only the internal duct is resolved |
| **Duct centreline curvature** | The model assumes a straight duct; bends and curved sections cannot be represented |
| **Transport phenomena at the contact surface** | Turbulent mixing, mass diffusion, and thermal conduction across the contact surface are ignored; the density discontinuity is treated as sharp |

### Combustion model
The combustion chamber is a simplified **quasi-isochoric** (near-constant-volume)
0D model:

| Assumption | What it means |
|---|---|
| **Fixed heat addition zone** | The zone is defined by charge penetration depth at ignition and does not move during burnout; real flame propagation is not tracked |
| **Uniform heat distribution** | Heat is added uniformly along the charge length; no spatial flame structure |
| **Homogeneous mixture** | Mixing is assumed complete; no fuel stratification or diffusion effects |
| **Constant γ** | Ratio of specific heats is fixed; real-gas effects and dissociation at high combustion temperatures are ignored |
| **Ideal gas** | Equation of state is P = ρR_g T throughout |
| **Calibration constant K** | The Neumann equation's rate constant (K = 2.8×10⁶) was determined experimentally for one specific combustion chamber geometry (55 mm diameter). Accuracy for significantly different geometries is unknown without re-calibration |

### Numerical method
The solver uses the **inverse Method of Characteristics** with a rectangular
(x = const, t = const) grid, a modified Euler predictor-corrector scheme for the
compatibility ODEs, and Newton backward interpolation at characteristic feet.
This introduces a known accuracy trade-off: interpolation at points *outside* the
domain of dependence of the solution point (a necessary consequence of the fixed
grid), partially compensated by satisfying the CFL condition. The direct MOC
(characteristics-fitted grid) would be more accurate but is harder to implement
for this problem topology.

### Intended use
This solver was designed as a **fast preliminary screening tool** to reduce the
number of expensive iterations in commercial CFD or experimental testing — not as
a replacement for them. The original thesis states this explicitly:

> *"The numerical methodology must provide the required solution accuracy while
> remaining accessible for investigation — minimising both the human time to set up
> the model and the machine time and hardware resources required to run it."*

**Before any hardware build or design commitment, results must be validated
against a commercial 1D gas-dynamics tool (GT-Power, Ricardo WAVE, or equivalent)
and/or 3D CFD.**

---

## What it does well

- Captures **pressure wave propagation, reflection, contact-surface dynamics,
  and resonance timing** in a variable-area duct — the physics that actually
  determines whether a pulsejet geometry will work, at negligible compute cost.
- Runs in **~15–25 seconds** per configuration in pure Python (~1 second target
  once numba JIT is added in Stage 5 — see `NEXT_STEPS.md`).
- The resonance tube **geometry is fully parametrised** — swap segment shapes
  with a few lines of Python, no solver code changes needed. This is the natural
  knob for design screening.
- Produces **animated visualisation** of wave propagation that makes resonance
  behaviour intuitively legible.
- **No module-level mutable state** — `simulate()` is safe to call in a loop for
  batch geometry sweeps or surrogate-model training data generation.

---

## Quickstart

```bash
git clone https://github.com/YOUR_USERNAME/moc-duct-solver.git
cd moc-duct-solver
pip install -e ".[dev]"

# Static 2×2 summary plot (P, U, ρ snapshots + P time-trace)
python main.py --out summary.png

# Preview duct geometry before running the full simulation
python main.py --geometry-out geometry.png

# Animate pressure wave propagation along the tube
python main.py --animate P --animate-out wave.mp4

# Animate P, U and ρ together
python main.py --animate-summary --animate-out wave.gif --animate-stride 4
```

---

## Custom geometry

The resonance tube shape is the primary design variable. Define it as piecewise
segments:

```python
from moc.config import Config
from moc.geometry import Geometry, GeometrySegment, linear_taper, _const
from moc.mesh import simulate

geom = Geometry([
    GeometrySegment(0.00, 0.15, _const(0.0255)),                         # constant section
    GeometrySegment(0.15, 0.22, linear_taper(0.15, 0.22, 0.0255, 0.015)), # taper
    GeometrySegment(0.22, 0.843, _const(0.015)),                          # narrow section
])

result = simulate(Config(), geom)
```

---

## Project layout

```
moc_project/
├── main.py                  # CLI entry point (run sim, save plots/animations)
├── MESH_original.m          # reference: original MATLAB driver (kept for diffing)
├── WALKTHROUGH.md           # detailed architecture + physics explanation
├── NEXT_STEPS.md            # stage-by-stage build log + roadmap
│
└── moc/
    ├── config.py            # Config dataclass: all physical constants + tolerances
    ├── geometry.py          # Geometry / GeometrySegment: duct area profile A(x)
    ├── thermo.py            # speed of sound: a = sqrt(γ·P/ρ)
    ├── combustion.py        # CombustionState + combust(): Neumann/Arrhenius burn ODE
    ├── inject.py            # inject(): fuel injector orifice mass-flow model
    ├── moc_points.py        # 6 point-type solvers (the numerical core)
    ├── mesh.py              # simulate(): grid setup + main time-stepping driver loop
    └── plotting.py          # static plots, geometry preview, wave animations
```

---

## Background

The original MATLAB code was written in 2003 as part of a PhD thesis on
**valveless pulsejet engines with aerodynamic valves** at a Ukrainian aerospace
engineering department. The governing equations (Chapter 3 of the thesis) are the
1D unsteady Euler equations in characteristic form, solved by the inverse MOC on a
rectangular finite-difference grid with a modified Euler predictor-corrector scheme.

The method of characteristics is the oldest and, for the 1D inviscid case, most
physically exact approach to unsteady compressible duct flow — it converts the
three hyperbolic PDEs (continuity, momentum, energy) into four ODEs along the
three families of characteristic curves (C⁺, C⁻ acoustic, and entropy path line),
which is exactly why even modern finite-difference methods for this class of problem
embed MOC in their foundations.

The Python port (2025) preserves the original algorithm faithfully, adds a
parametrised geometry layer, adds animated wave visualisation, and removes
module-level global state so the solver is safe to call in batch loops.

---

## Roadmap

- **Stage 5:** `numba` JIT on `moc_points.py` — target < 1 s/run
- **Stage 6:** batch geometry sweep + training data generation
- **Stage 7:** PINN surrogate trained on MOC output — millisecond-fast inference
  for interactive geometry exploration

---

## Known port-level caveats

- Three MATLAB behaviours were deliberately **preserved for validation parity**,
  even though they appear to be coding artefacts. Documented in `WALKTHROUGH.md §6`
  and `mesh.py`.
- **One real bug was fixed** in `inject.py` (wrong variable in the orifice-flow
  formula). Output differs numerically from the original MATLAB at injection steps.
- No independent physical validation against experimental data or a commercial 1D
  tool has been performed on this Python port yet.

---

## License

MIT — see `LICENSE`. Fill in your name before publishing.
