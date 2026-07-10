# MOC Dataset Generator — Physics-Informed ML Synthetic Data Engine

[![CI](https://github.com/Dynobite/moc-pulsejet-solver/actions/workflows/ci.yml/badge.svg)](https://github.com/Dynobite/moc-pulsejet-solver/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Physics-Informed ML](https://img.shields.io/badge/PIML-Surrogate%20Models-orange.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **A high-performance 1D gas-dynamics solver used as a synthetic data generator for training surrogate ML models (Gradient Boosting, PINNs, FNOs) on gas pipeline pressure and velocity predictions.**

This repository solves a real-world ML problem: **the cold-start problem in industrial predictive analytics**. When sensor infrastructure is expensive or unavailable, you cannot collect enough ground-truth data to train ML models. This solver generates physically accurate synthetic time-series datasets that can substitute for real measurements — the exact approach used at **JSC Mosgaz** for predictive modelling of technological gas losses.

---

## The ML Problem This Solves

```
Real world:          "We need 50,000 timesteps of pressure/velocity
                      data from a gas duct — but there are no sensors."

This repo:           Run the MOC solver → get physically valid
                      synthetic time-series → train your ML model.
```

**Downstream ML tasks enabled by this generator:**
| Task | Model type | Target variable |
|---|---|---|
| Pressure wave prediction | Gradient Boosting, LSTM | `P(x, t)` |
| Velocity field surrogate | FNO, DeepONet | `u(x, t)` |
| Anomaly detection baseline | Isolation Forest, Autoencoder | `ρ(x, t)` deviation |
| Gas loss estimation | XGBoost regression | integrated mass flux |

---

## Architecture: From Physics to ML Dataset

```
┌─────────────────────────────────────────────────────────────────┐
│                       MOC SOLVER ENGINE                         │
│  Config(geometry, n_steps, γ, K_combustion)                     │
│         ↓                                                        │
│  simulate() → Solution(P[t,x], u[t,x], ρ[t,x], a[t,x])        │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                    Feature Engineering
                           │
         ┌─────────────────▼──────────────────┐
         │   Structured tabular dataset        │
         │   shape: (n_timesteps × n_probes)   │
         │                                     │
         │  Columns:                           │
         │   t, x_probe, P, u, rho, a,         │
         │   dP_dt, dP_dx, Ma                  │
         └─────────────────┬──────────────────┘
                           │
              ┌────────────▼────────────┐
              │  CSV / Parquet output   │
              │  → ML model training    │
              └─────────────────────────┘
```

---

## Quick Start

### Installation

```bash
git clone https://github.com/Dynobite/moc-pulsejet-solver.git
cd moc-pulsejet-solver
pip install -e .
```

### Run the solver and generate a summary plot

```bash
python main.py --out moc_summary.png --with-geometry
```

![Wave animation](docs/wave_summary_realistic.gif)

### Generate a dataset for ML training (see the notebook)

Open `EDA_and_Data_Generation.ipynb` for a full walkthrough:
- Running the solver
- Extracting pressure/velocity time-series
- EDA visualisations (pressure profiles, Mach number, phase-space plots)
- Saving to **CSV** and **Parquet** for use in scikit-learn / PyTorch pipelines

---

## Dataset Schema

The solver output `Solution` object contains 2D arrays indexed as `[time_step, grid_point]`.

| Field | Description | Units |
|---|---|---|
| `P[t, x]` | Static pressure at grid point `x`, timestep `t` | Pa |
| `u[t, x]` | Flow velocity | m/s |
| `rho[t, x]` | Gas density | kg/m³ |
| `a[t, x]` | Speed of sound | m/s |
| `Ma[t, x]` | Mach number (derived: `u/a`) | — |
| `dP_dt[t, x]` | Pressure time derivative (feature engineering) | Pa/s |
| `dP_dx[t, x]` | Pressure spatial gradient (feature engineering) | Pa/m |

**Typical dataset size:** ~50,000 rows × 8 features per simulation run. Multiple runs with varied geometry parameters (`tube_length`, `area_ratio`, combustion energy) produce a rich multi-condition training set.

---

## Physics Background

<details>
<summary>Click to expand — Method of Characteristics (MOC) overview</summary>

The solver implements the **1D unsteady Euler equations** (inviscid compressible flow) using the **inverse Method of Characteristics** on a fixed rectangular grid.

The modelled system is a valveless pulsejet engine:

```
[Aerodynamic valve]──[Combustion chamber]──[Resonance tube]──[Open end]
  fluidic, no parts    lumped 0D, Arrhenius   variable A(x)   atmosphere
```

**Key physical parameters exposed for ML dataset generation:**
- `n` — number of spatial grid points (resolution)
- `tube_length` — resonance tube length [m]
- `area_profile` — cross-section function `A(x)` (the primary design variable)
- `K_combustion` — Neumann equation rate constant (calibrated at K=2.8×10⁶)
- `gamma` — ratio of specific heats (default 1.4)

**Governing equations:** 1D Euler (no viscosity, no heat conduction). Appropriate for wave-dynamics dominated problems. See `WALKTHROUGH.md` for the full numerical scheme derivation.

**Original work:** Python port of a 1D solver from a PhD dissertation on resonance-driven combustion in aerodynamic-valve pulsejets (2003, MATLAB). See `MESH_original.m` for the original MATLAB source.

</details>

---

## PIML Context — Why Synthetic Data Works Here

Physics-Informed ML (PIML) is the strategy of using physics simulators to generate training data where real measurements are impractical. This approach was used at **JSC Mosgaz** for safe exhaust gas line flow prediction and Predictive Maintenance of gas pipeline infrastructure:

1. **No sensors** → CFD/MOC simulation generates pressure time-series
2. **Synthetic dataset** → train XGBoost / gradient boosting surrogate
3. **Surrogate model** → deployed in production for real-time anomaly detection and loss estimation

The MOC solver here is the **data generation step** in that pipeline. It can be parameterized over geometry configurations to produce a diverse training corpus, enabling surrogate models that generalise across pipeline designs.

---

## Physics Upgrades (Rev 6)

Rev 6 adds two optional physics layers on top of the original frictionless, adiabatic solver. Due to NDA restriction Defaults reproduce the original pulsejet behaviour exactly (backward-compatible).

| Parameter | Options | Use case |
|---|---|---|
| `friction_model` | `"none"` (default), `"quasi_steady"`, `"brunone"` | `"quasi_steady"` for gas pipelines; `"brunone"` for multi-cycle validation |
| `heat_model` | `"none"` (default), `"isothermal"`, `"newtonian"` | `"isothermal"` for buried distribution pipes; `"newtonian"` with `U_wall` for above-ground |
| `Pcc_ratio` | float ≥ 1.0 (default `1.0`) | Initial combustion chamber overpressure ratio — set to `1.2` for a realistic ignition pulse |

```python
# Gas pipeline dataset generation with physical losses:
cfg = Config(
    friction_model="quasi_steady",  # Darcy-Weisbach + Churchill (1977)
    heat_model="isothermal",        # T = T_soil — buried pipe
    T_ambient=283.0,                # 10°C soil temperature
    pipe_roughness=5e-5,            # commercial steel / PE-coated
)
result = simulate(cfg=cfg)
```

See `PHYSICS_UPGRADE.md` for derivation and validation details.

---

## Repository Structure

```
moc-pulsejet-solver/
├── moc/                        # Core solver package
│   ├── config.py               # Config dataclass — all parameters incl. physics upgrades
│   ├── geometry.py             # Tube geometry definition (A(x) profiles)
│   ├── mesh.py                 # simulate() — the main MOC integration loop
│   ├── friction.py             # Wall friction: Darcy-Weisbach + Brunone-Vitkovský IAB
│   ├── heat_transfer.py        # Wall heat exchange: isothermal & Newtonian models
│   ├── xt_diagram.py           # x-t characteristic diagram visualisation
│   └── plotting.py             # Summary plot and animation utilities
├── main.py                     # CLI runner
├── EDA_and_Data_Generation.ipynb  # ← ML dataset extraction walkthrough
├── WALKTHROUGH.md              # Detailed numerical scheme documentation
├── PHYSICS_UPGRADE.md          # Friction & heat-transfer model derivation
├── NEXT_STEPS.md               # Planned extensions (FNO integration, etc.)
├── MESH_original.m             # Original MATLAB source (reference)
├── docs/
│   ├── wave_summary_realistic.gif  # Pressure wave animation
│   └── xt_realistic.png            # x-t diagram
└── tests/
```

---

## Related Work & Further Reading

- **Physics-Informed Neural Networks (PINNs):** Raissi et al. (2019) — using physics residuals as loss terms
- **Fourier Neural Operators (FNOs):** Li et al. (2020) — learning solution operators for PDEs
- **Surrogate modelling for gas pipelines:** Thodi et al. (2021) — ML for transient flow prediction
- **Method of Characteristics:** Anderson, *Modern Compressible Flow* (3rd ed.)

---

## License

MIT — see [LICENSE](LICENSE).

---

*Built as part of a Physics-Informed ML pipeline for industrial gas infrastructure monitoring.*
