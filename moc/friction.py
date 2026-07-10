"""
friction.py — Wall friction models for 1D compressible MOC pipeline solver.

Two models are provided:

1. **Quasi-steady (Darcy-Weisbach)** with the Churchill (1977) explicit
   friction factor — exact for all flow regimes (laminar/transitional/
   turbulent) in a single equation, no iteration required.
   Reference: S.W. Churchill, "Friction-factor equation spans all fluid-flow
   regimes", Chem. Eng. 84(24):91-92, 1977.

2. **Brunone-Vitkovský IAB (Instantaneous Acceleration Based)** — adds
   one coefficient k_B (~0.02) that accounts for the phase lag between
   velocity and wall shear stress during transients. Dramatically improves
   multi-cycle wave damping prediction over quasi-steady without the O(N²)
   cost of convolution-based models.
   References: Brunone et al. (1991, 1995); Vitkovský et al. (2006).

Both functions return (delta_TP, delta_TM): the additive corrections to the
C+ and C- RHS terms in moc_points.py. Signs follow Wylie & Streeter (1993):
friction dissipates both characteristics symmetrically.

For gas distribution networks (Re ~ 10⁵-10⁷, commercial steel ε ~ 5×10⁻⁵ m)
quasi-steady is the right first choice. Upgrade to Brunone if multi-cycle
validation against SCADA shows the model over-predicts oscillation amplitude.
"""
from __future__ import annotations
import math


def churchill_factor(Re: float, epsilon: float, D: float) -> float:
    """Darcy-Weisbach friction factor via Churchill (1977) — explicit, all regimes.

    Valid for 0 < Re < 10^8, 0 ≤ ε/D < 1.

    Args:
        Re:      Reynolds number (ρ·U·D/μ), always positive (use |U|·D/ν)
        epsilon: absolute pipe roughness [m]
        D:       pipe inner diameter [m]

    Returns:
        f: Darcy friction factor (dimensionless)
    """
    if Re < 1e-10:
        return 0.0  # no flow, no friction
    Re = abs(Re)
    A = (-2.457 * math.log((7.0 / Re) ** 0.9 + 0.27 * epsilon / D)) ** 16
    B = (37530.0 / Re) ** 16
    f = 8.0 * ((8.0 / Re) ** 12 + (A + B) ** (-1.5)) ** (1.0 / 12.0)
    return f


def quasi_steady_source(U: float, R: float, a: float, f: float, D: float,
                         dt: float) -> tuple[float, float]:
    """Quasi-steady friction source terms for the C+ and C- compatibility equations.

    Implements the Darcy-Weisbach quasi-steady model as source-term corrections
    to TP (C+ RHS) and TM (C- RHS) following Wylie & Streeter (1993):

        C+: TP ← TP  - a·R·f·U·|U|/(2D) · dt
        C-: TM ← TM  + a·R·f·U·|U|/(2D) · dt

    Signs: friction always opposes flow (dissipates energy), so it reduces TP
    and increases TM, symmetrically damping both acoustic characteristics.

    Args:
        U, R, a: velocity [m/s], density [kg/m³], sound speed [m/s]
                 at the foot of the characteristic
        f:       Darcy friction factor (from `churchill_factor`)
        D:       local pipe diameter [m] = 2·sqrt(A/π)
        dt:      time step [s]

    Returns:
        (delta_TP, delta_TM): additive corrections — add delta_TP to TP,
                               add delta_TM to TM
    """
    fric = a * R * f * U * abs(U) / (2.0 * D) * dt
    return -fric, +fric


def brunone_source(U: float, R: float, a: float, f: float, D: float,
                    dt: float, dU_dt: float, dU_dx: float,
                    k_B: float = 0.02) -> tuple[float, float]:
    """Brunone-Vitkovský unsteady friction source terms (IAB model).

    Extends quasi-steady friction with an instantaneous-acceleration correction:

        f_total = f_qs + k_B · (∂U/∂t  - a·sign(U)·∂U/∂x)

    The additional term captures the phase lag between velocity and wall shear
    stress during rapid transients, giving much better wave damping prediction
    over multiple reflections (Vitkovský et al. 2006).

    k_B is typically 0.01–0.05. Vardy & Brown (2004) give k_B = C*/2 where C*
    depends on Re, but a constant k_B ≈ 0.02 is a good starting point for
    turbulent gas-pipe flow.

    Args:
        U, R, a: velocity, density, sound speed at characteristic foot
        f:       Darcy friction factor
        D:       local diameter [m]
        dt:      time step [s]
        dU_dt:   ∂U/∂t approximated from finite difference on previous time level
        dU_dx:   ∂U/∂x approximated from finite difference on previous time level
        k_B:     Brunone coefficient (default 0.02)

    Returns:
        (delta_TP, delta_TM): same convention as `quasi_steady_source`
    """
    sign_U = 1.0 if U >= 0.0 else -1.0
    f_unsteady = f + k_B * (dU_dt - a * sign_U * dU_dx)
    fric = a * R * f_unsteady * U * abs(U) / (2.0 * D) * dt
    return -fric, +fric


def reynolds_number(U: float, R: float, D: float, mu: float) -> float:
    """Reynolds number Re = ρ·|U|·D/μ."""
    return R * abs(U) * D / mu if mu > 0.0 else 0.0
