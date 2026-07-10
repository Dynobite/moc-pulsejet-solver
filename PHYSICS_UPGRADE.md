# Physics Upgrade: Wall Friction & Heat Transfer — Literature Review & Model Selection

## Why this matters for pipeline vs. pulsejet

The original PhD model explicitly excluded wall friction and heat transfer (Chapter 3, §3.5).
For a 0.843 m pulsejet tube that was correct — friction is negligible over sub-metre scales
and the whole process lasts ~0.8 ms. For a 100 km gas distribution network it is exactly
reversed: friction is the *dominant* pressure drop mechanism, and soil heat exchange
determines gas temperature at delivery points.

---

## Friction Models — Three tiers

### Tier 1: Quasi-steady (Darcy-Weisbach) — CHOSEN

The wall shear stress at any instant equals the value a steady flow at the same velocity
would produce:

```
τ_w = f · ρ·U·|U| / 8          (Fanning)
    = f · ρ·U·|U| / (2D)        per unit length, in momentum equation (Darcy-Weisbach)
```

where `f` is the Darcy friction factor, determined by the Churchill (1977) formula:

```
8     ⎡ (8/Re)^12  +  (A+B)^{-3/2} ⎤^{1/12}
f = 8 ⎢──────────────────────────────⎥
      ⎣                              ⎦

A = [ -2.457 · ln( (7/Re)^0.9 + 0.27·ε/D ) ]^16
B = ( 37530/Re )^16
```

Churchill (1977) is the only explicit formula that is exact for all flow regimes —
laminar (Re < 2100), transition, and turbulent — in a single equation.
No iteration required, unlike Colebrook-White.

**Compatibility equation additions (what changes in `moc_points.py`):**

Along C+ (carrying P + ρa·U):
```
TP ← TP - a1·R1 · (f·U1·|U1|/(2D)) · dt      # friction dissipates C+
```

Along C- (carrying P - ρa·U):
```
TM ← TM + a2·R2 · (f·U2·|U2|/(2D)) · dt      # same magnitude, opposite sign
```

**Why quasi-steady is sufficient here:**
The literature consensus (Ghidaoui et al. 2002; IWA Journal of Hydroinformatics 2021)
is that quasi-steady friction captures the *first* pressure peak correctly and is
adequate for design screening. It underestimates wave damping over multiple cycles
(important for detailed water-hammer analysis, less so for network state estimation).

**References:**
- Wylie & Streeter (1993) *Fluid Transients in Systems* — the canonical MOC pipeline text
- Churchill (1977) *Chem. Eng.* 84(24):91-92 — the all-regime friction factor

---

### Tier 2: Brunone-Vitkovský IAB (Instantaneous Acceleration Based) — OPTIONAL

Unsteady friction = quasi-steady + correction proportional to local acceleration:

```
f_unsteady = f_qs  +  k_B · (∂U/∂t  -  a · sign(U) · ∂U/∂x)
```

`k_B ≈ 0.01–0.05` (Vardy & Brown 2004 give `k_B = C*/2` where `C*` depends on Re).

Adds only one parameter. Dramatically better wave damping prediction over multiple
reflections without the cost of the convolution-based models.

**In `moc_points.py`:** ∂U/∂t and ∂U/∂x are approximated at the characteristic foot
from the known previous time level — one extra finite-difference per point.

**When to use:** if your validation against SCADA data shows the quasi-steady model
over-predicts oscillation amplitude (which is likely for multi-cycle transients).

**References:**
- Brunone et al. (1991, 1995) *IAHR*
- Vitkovský et al. (2006) *J. Hydraulic Research*
- Cao et al. (2022) *AQUA* 71(2):330 — most recent MOC implementation

---

### Tier 3: Zielke / Vardy-Brown Convolution Based — NOT CHOSEN

Convolution of all past flow accelerations with a weighting function.
Physically most accurate. Computationally O(N²) per time step — impractical
for a 100 km network with hundreds of grid points without further approximation
(Trikha 1975; Vardy-Brown 2004 have simplified versions).

**Verdict:** overkill for screening and surrogate training data generation.
Revisit only if detailed valve-closure analysis is needed.

---

## Heat Transfer Models — Two practical choices

### Option A: Isothermal (T = T_soil) — SIMPLEST

Assume the gas fully equilibrates to ground temperature immediately.
This is equivalent to infinite wall conductance.

For a buried gas distribution network near ambient (e.g. Mosgas: ground
temperature ~10-15°C, gas supply ~15-20°C, ΔT small): this is the
**best first approximation**. Research shows pressure predictions are
essentially unchanged between isothermal and full heat transfer models
when ΔT < 20 K (Helgaker et al. 2008, 2014; Chaczykowski 2010).

**In code:** remove the full energy equation from T0, replace with
`P4 = a²·R4` (isentropic relation drops out, energy equation reduces to
isothermal: `P = ρ·Rg·T_soil`).

---

### Option B: Newtonian Cooling (Lumped U_wall) — CHOSEN for non-isothermal

Single overall heat transfer coefficient `U_wall` [W/m²K] lumps internal
convection + pipe wall conduction + soil conduction into one number:

```
q_vol = 4·U_wall·(T_soil - T) / D      [W/m³]
```

Typical values for buried steel distribution pipe:
- `U_wall ≈ 2–5 W/m²K` (Helgaker et al. 2014, SINTEF report)
- `T_soil ≈ 283 K` (10°C, typical Northern/Eastern European buried depth 0.8–1.5 m)

**Compatibility equation addition (path-line characteristic, T0):**

```python
T_local = P3 / (Rg * R3)                        # ideal gas temperature
q_wall = 4.0 * U_wall * (T_soil - T_local) / D  # Newtonian cooling
T0 ← T0 + ((ka - 1) * q_wall / U3) * (X6 - X3) # add to entropy path-line RHS
```

**Why not the 1D radial unsteady soil model (Tier 3):**
Research (Helgaker & Ytrehus 2012; offshore gas pipelines) shows the 1D
steady/lumped model gives gas temperature error < 1 K vs. 2D unsteady
when ΔT < 20 K. For the distribution (low-pressure, near-ambient) case at
Mosgas this is entirely adequate.

**References:**
- Helgaker et al. (2008, 2014) *SPE/OTC* — heat transfer modelling of gas pipe flow
- Chaczykowski (2010) *J. Nat. Gas Sci. Eng.* — non-isothermal gas pipeline simulation

---

## What changes in the code

### New parameters in `config.py`
```python
friction_model: str = "none"          # "none" | "quasi_steady" | "brunone"
heat_model:     str = "none"          # "none" | "isothermal" | "newtonian"
pipe_roughness: float = 5.0e-5        # ε [m], commercial steel
mu_gas:         float = 1.1e-5        # dynamic viscosity [Pa·s], CH4 at 20°C
brunone_k:      float = 0.02          # Brunone k_B coefficient (used only if brunone)
U_wall:         float = 3.0           # overall wall HTC [W/m²K] (newtonian only)
T_soil:         float = 283.0         # soil/ambient temperature [K]
```

Defaults reproduce current behaviour exactly (frictionless, adiabatic).
No existing tests break.

### New module `moc/friction.py`
- `churchill_factor(Re, epsilon, D)` → Darcy f, explicit, all regimes
- `quasi_steady_source(U, R, a, f, D)` → `(delta_TP, delta_TM)`
- `brunone_source(U, R, a, D, f, dU_dt, dU_dx)` → `(delta_TP, delta_TM)`

### New module `moc/heat_transfer.py`
- `newtonian_q(P, R, Rg, ka, T_soil, U_wall, D)` → `q_vol [W/m³]`

### Modified `moc/moc_points.py`
Add `friction_params` and `heat_params` keyword dicts to every point function.
Two lines added to TP, two to TM, one to T0. Backward-compatible defaults = None.
