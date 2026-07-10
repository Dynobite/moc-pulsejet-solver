"""
heat_transfer.py — Wall heat exchange models for 1D compressible MOC solver.

Two models are provided:

1. **Isothermal** (T → T_soil) — the gas temperature is pinned to the
   ground temperature everywhere. Appropriate for long buried distribution
   pipes where ΔT between gas and soil is small (<15-20 K) and transit
   time is long. Zero computational cost — the energy equation degenerates
   to P = ρ·Rg·T_soil.

2. **Newtonian cooling (lumped U_wall)** — a single overall heat-transfer
   coefficient U_wall [W/m²K] lumps internal film convection, pipe-wall
   conduction, insulation (if any), and soil conduction into one parameter.
   Enters the path-line (entropy) compatibility equation as a volumetric
   heat source/sink.

   Reference: Helgaker & Ytrehus (2012), Chaczykowski (2010) — both show
   that the lumped model agrees with 1D/2D radial unsteady soil models to
   within 1 K for ΔT < 20 K, which covers most gas distribution scenarios.

Typical U_wall values for buried steel pipe:
    Bare steel, good soil contact :  3–5  W/m²K
    Polyethylene-wrapped           :  1–2  W/m²K
    Heavy insulation (offshore)    :  0.3–0.8 W/m²K
"""
from __future__ import annotations
import math


def newtonian_q(P: float, R: float, Rg: float, T_soil: float,
                U_wall: float, D: float) -> float:
    """Volumetric heat flux from pipe wall to gas [W/m³] — Newtonian cooling.

    q_vol = 4·U_wall·(T_soil - T_gas) / D

    A positive value means heat flows INTO the gas (gas colder than soil).
    For near-ambient buried distribution pipes this is the normal direction
    in winter; in summer the sign may reverse.

    Args:
        P:       local gas pressure [Pa]
        R:       local gas density [kg/m³]
        Rg:      specific gas constant [J/kg·K] (= R_universal / M_molar)
        T_soil:  soil (ambient) temperature [K]
        U_wall:  overall wall heat-transfer coefficient [W/m²K]
        D:       local pipe diameter [m]

    Returns:
        q_vol [W/m³]
    """
    T_gas = P / (Rg * R)       # ideal gas: P = ρ·Rg·T
    return 4.0 * U_wall * (T_soil - T_gas) / D


def heat_source_T0(q_vol: float, ka: float, U3: float,
                    dx_path: float) -> float:
    """Additive correction to the path-line RHS term T0 in moc_points.py.

    The entropy compatibility equation (along C₀: dx/dt = U) is:

        dP/dt - a²·dρ/dt = (γ-1) · q_vol

    In finite-difference form, with characteristic running from foot (point 3)
    to grid point (point 4) over spatial distance dx_path = X6 - X3:

        T0 ← T0 + (γ-1) · q_vol / U3 · dx_path

    The factor (dx_path / U3) converts spatial integration along the path line
    to the time interval dt = dx_path / U3 at that characteristic foot.

    Args:
        q_vol:    volumetric heat flux [W/m³] from `newtonian_q`
        ka:       ratio of specific heats γ
        U3:       gas velocity at path-line foot [m/s]
        dx_path:  X6 - X3 (spatial length of the path characteristic) [m]

    Returns:
        delta_T0: additive correction to T0
    """
    if abs(U3) < 1e-12:
        return 0.0  # stagnant gas: avoid division by zero
    return (ka - 1.0) * q_vol / U3 * dx_path
