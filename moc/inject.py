"""
Fuel injector model: port of INJECT.m.

Bug fix vs. the original: the MATLAB code computed
    Gfi = 4*m*F*Pf*sqrt((2*k*psi)/((ka-1)*Rg*Tf))
using an undefined variable `k` (MATLAB would have silently picked up
whatever `k` happened to be in the caller's workspace, since this isn't a
function-scoped local -- a latent bug). This should be `ka` (the adiabatic
index), which is what's used everywhere else in this formula. Fixed here.
"""
import numpy as np

_TF = 273.0          # fuel temperature [K]
_PF = 202_650.0      # fuel (rail) pressure [Pa]
_D = 0.00025         # injector hole diameter [m]
_SIG = 0.528         # critical pressure ratio
_M = 0.85            # discharge coefficient
_N_HOLES = 4         # number of injector holes


def inject(Pcc: float, ka: float, Rg: float) -> float:
    """Instantaneous mass flow rate through the injector(s) [kg/s]."""
    F = (np.pi * _D ** 2) / 4.0  # area of a single hole

    ratio = Pcc / _PF
    if ratio > _SIG:  # subcritical
        psi = np.sqrt(ratio ** (2 / ka) - ratio ** ((ka + 1) / ka))
    else:  # critical / supercritical
        psi = np.sqrt(_SIG ** (2 / ka) - _SIG ** ((ka + 1) / ka))

    Gfi = _N_HOLES * _M * F * _PF * np.sqrt((2 * ka * psi) / ((ka - 1) * Rg * _TF))
    return Gfi
