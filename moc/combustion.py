"""
Combustion model: port of COMBUST.m.

The original used module-level `global` variables (Trs, Trr, St, zcom, Ga,
Gf, x) that persisted across calls during the MESH.m time loop. Those are
now held explicitly in a `CombustionState` object that you pass in and
mutate, which makes the solver state explicit/inspectable and safe to use
inside a vectorized/batched data-generation or optimization driver.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --- Reaction-kinetics constants (from COMBUST.m) ---
_EA = 23_800.0          # activation energy [kJ/kmol]
_RGC = 8.312             # universal gas constant [kJ/(kmol*K)]
_M0 = 0.505               # stoichiometric air required per kg fuel [kmol/kg]
_L0 = 14.625               # stoichiometric air required per kg fuel [kg/kg]
_NG = 0.95                  # combustion completeness
_ATS = 1.8                   # excess-air ratio at launch/start
_PS = 1.1                     # boost pressure ratio at launch/start
_S = 1.0e10                    # steric factor (particle-orientation probability)
_Z = 1.0                        # collision factor
_KTU = 1.0                       # turbulence factor
_HU = 46_360_000.0                 # lower heating value of fuel [J/kg]


@dataclass
class CombustionState:
    """Mutable combustion state, persists across timesteps (replaces globals)."""
    St: int = 0           # 0 = launch/start phase, 1 = running mode
    Trs: int = 0           # trigger: launch-phase initial values have been set
    Trr: int = 0           # trigger: running-mode initial values have been set
    zcom: int = 0           # 1 while combustion is actively in progress (running mode)
    Ga: float = 0.0          # mass of air currently in the chamber [kg]
    Gf: float = 0.0           # mass of fuel currently in the chamber [kg]
    frac_burned: float = 0.0   # fraction of charge fuel burned so far ("x" in MATLAB)


def combust(Tzar: float, cstate: CombustionState, cfg, Vk: float) -> float:
    """
    Advance the combustion state by one timestep `cfg.dt` and return the
    heat released per unit mass of charge, dQ [J/kg].

    Tzar : mean charge temperature in the combustion zone [K]
    """
    if cstate.St == 0:  # LAUNCH
        if cstate.Trs == 0:
            cstate.frac_burned = 0.1
            cstate.Ga = (_PS * cfg.Pa * Vk) / (cfg.Rg * cfg.Ta)
            cstate.Gf = cstate.Ga / (_ATS * _L0)
            cstate.Trs = 1
        # else: continue with combustion calc below
    else:  # RUNNING MODE
        if cstate.Trr == 0:
            cstate.frac_burned = 0.045
            cstate.Trr = 1
        # else: continue with combustion calc below

    at = cstate.Ga / (cstate.Gf * _L0)
    if at == 1:
        at = 1.01

    x = cstate.frac_burned
    p = (
        _S * _Z * np.exp(-(_EA / (_RGC * Tzar)))
        * (0.209 * cstate.Gf * _M0 * abs(at - 1) * x) / Vk
    )
    dx = _KTU * p * (1.0 - x) * cfg.dt
    x = x + dx
    cstate.frac_burned = x

    dQc = dx * cstate.Gf * _HU * _NG       # [J]
    dQ = dQc / (cstate.Ga + cstate.Gf)     # [J/kg]

    if x >= 0.99:  # charge fully burned
        cstate.zcom = 0
        cstate.Ga = 0.0
        cstate.Gf = 0.0
        cstate.St = 1

    return dQ
