"""
Method-of-characteristics point solvers.

Each function below is a faithful port of one MATLAB file:
    inter          <- INTER.m
    contact        <- CONTACT.m
    open_subin_l   <- OPEN_subin_L.m
    open_subin_r   <- OPEN_subin_R.m
    open_subout_l  <- OPEN_subout_L.m
    open_subout_r  <- OPEN_subout_R.m

These solve, point by point, the C+/C-/path-line compatibility equations
of unsteady 1D gas dynamics in a duct of varying cross-section, using a
predictor-corrector scheme with an inner location loop (interpolating
along known data from the previous time level to find where each
characteristic originates).

Bug fix applied to all of these (per the project's own "Замечания.txt"
notes): the original area-change term in the C+/C- compatibility
coefficients (TP, TM) must use a^2 (speed of sound squared), not a -- this
was already corrected in the source .m files we were given (INTER.m is
explicitly noted as "fully modernized"; the others already match), so no
behavior change was needed there. The previously-reported stray `*1000`
on dt is likewise already absent from the files we received.

Because each call is a small (3-4 unknown) nonlinear iterative solve with
data-dependent branching (which side of a stencil point an interpolated
characteristic falls on, etc.), these are intentionally NOT vectorized
across grid points -- the MOC sweep in mesh.py is inherently sequential
(each point's solution depends on already-computed neighbors / dynamic
point classification). They *are* written as plain functions on Python
floats/Config, so they can be JIT-compiled with numba (@njit) directly if
profiling shows this loop is the bottleneck for your data-generation /
optimization use case -- swap np.log/np.sqrt for math.log/math.sqrt and
add the decorator.
"""
from __future__ import annotations

import math
import numpy as np

from .config import Config
from .friction import churchill_factor, quasi_steady_source, brunone_source, reynolds_number
from .heat_transfer import newtonian_q, heat_source_T0


def _local_diameter(area: float) -> float:
    """Pipe diameter from cross-sectional area: D = 2·sqrt(A/π)."""
    return 2.0 * math.sqrt(area / math.pi)


def _friction_sources(U: float, R: float, a: float, A: float, cfg: Config,
                       dt: float,
                       dU_dt: float = 0.0, dU_dx: float = 0.0
                       ) -> tuple[float, float]:
    """Return (delta_TP, delta_TM) for the configured friction model, or (0,0)."""
    if cfg.friction_model == "none":
        return 0.0, 0.0
    D = _local_diameter(A)
    Re = reynolds_number(U, R, D, cfg.mu_gas)
    f = churchill_factor(Re, cfg.pipe_roughness, D)
    if cfg.friction_model == "brunone":
        return brunone_source(U, R, a, f, D, dt, dU_dt, dU_dx, cfg.brunone_k)
    return quasi_steady_source(U, R, a, f, D, dt)


def _heat_source(P: float, R: float, U: float, ka: float, area_fn, x: float,
                  cfg: Config, dx_path: float) -> float:
    """Return delta_T0 for the configured heat model, or 0.0.
    Computes area lazily — area_fn is only called when heat_model != 'none'.
    """
    if cfg.heat_model == "none":
        return 0.0
    x_clamped = max(0.0, min(x, cfg.L))   # clamp floating-point boundary overshoot
    D = _local_diameter(area_fn(x_clamped))
    if cfg.heat_model == "isothermal":
        q_vol = newtonian_q(P, R, cfg.Rg, cfg.T_ambient, 1e6, D)
    else:  # "newtonian"
        q_vol = newtonian_q(P, R, cfg.Rg, cfg.T_ambient, cfg.U_wall, D)
    return heat_source_T0(q_vol, ka, U, dx_path)


def inter(dQq, U5, P5, R5, U6, P6, R6, U7, P7, R7, X5, X6, X7, cfg: Config, area_fn):
    """Interior point solve (port of INTER.m). Returns (U4, P4, R4, X1, X2, X3)."""
    ka, dt, dX = cfg.ka, cfg.dt, cfg.dX
    ITL, ITC = cfg.ITL, cfg.ITC
    EL, ECU, ECP, ECR = cfg.EL, cfg.ECU, cfg.ECP, cfg.ECR

    # Interpolation coefficients: left of 6 (line 5-6), right of 6 (line 6-7)
    MUL = (U5 - U6) / (X5 - X6); BUL = U6 - MUL * X6
    MPL = (P5 - P6) / (X5 - X6); BPL = P6 - MPL * X6
    MRL = (R5 - R6) / (X5 - X6); BRL = R6 - MRL * X6
    MUR = (U6 - U7) / (X6 - X7); BUR = U7 - MUR * X7
    MPR = (P6 - P7) / (X6 - X7); BPR = P7 - MPR * X7
    MRR = (R6 - R7) / (X6 - X7); BRR = R7 - MRR * X7

    U1, P1, R1 = U5, P5, R5
    U2, P2, R2 = U7, P7, R7
    U3, P3, R3 = U6, P6, R6
    X1S, X2S, X3S = X5, X7, X6
    U4, P4, R4 = U5, P5, R5
    U4S, P4S, R4S = U5, P5, R5
    X1 = X1S; X2 = X2S; X3 = X3S
    A4 = area_fn(X6)

    for itcor in range(ITC):
        # --- locate point 1 (C+ characteristic) ---
        for itloc in range(ITL):
            if itcor == 0:
                U4, P4, R4 = U1, P1, R1
            U = (U1 + U4) * 0.5; P = (P1 + P4) * 0.5; R = (R1 + R4) * 0.5
            a = (ka * P / R) ** 0.5
            LP = 1.0 / (U + a)
            X1 = X6 - dt / LP
            if X1 < X6:
                U1 = MUL * X1 + BUL; P1 = MPL * X1 + BPL; R1 = MRL * X1 + BRL
            else:
                U1 = MUR * X1 + BUR; P1 = MPR * X1 + BPR; R1 = MRR * X1 + BRR
            if abs(X1S - X1) < EL:
                break
            X1S = X1
        a1 = (ka * P1 / R1) ** 0.5
        A1 = area_fn(X1)
        QP = a1 * R1
        TP = (-R1 * U1 * a1 ** 2 * ((np.log(A4) - np.log(A1)) / (X6 - X1))
              + (ka - 1) * (R1 * U1 * (dQq / dX))) * dt + P1 + a1 * R1 * U1
        dTP, _ = _friction_sources(U1, R1, a1, A1, cfg, dt)
        TP += dTP

        # --- locate point 2 (C- characteristic) ---
        for itloc in range(ITL):
            if itcor == 0:
                U4, P4, R4 = U2, P2, R2
            U = (U2 + U4) * 0.5; P = (P2 + P4) * 0.5; R = (R2 + R4) * 0.5
            a = (ka * P / R) ** 0.5
            LM = 1.0 / (U - a)
            X2 = X6 - dt / LM
            if X2 < X6:
                U2 = MUL * X2 + BUL; P2 = MPL * X2 + BPL; R2 = MRL * X2 + BRL
            else:
                U2 = MUR * X2 + BUR; P2 = MPR * X2 + BPR; R2 = MRR * X2 + BRR
            if abs(X2S - X2) < EL:
                break
            X2S = X2
        a2 = (ka * P2 / R2) ** 0.5
        A2 = area_fn(X2)
        QM = a2 * R2
        TM = (-R2 * U2 * a2 ** 2 * ((np.log(A4) - np.log(A2)) / (X6 - X2))
              + (ka - 1) * (R2 * U2 * (dQq / dX))) * dt + P2 - a2 * R2 * U2
        _, dTM = _friction_sources(U2, R2, a2, A2, cfg, dt)
        TM += dTM

        # --- locate point 3 (path/streak line) ---
        for itloc in range(ITL):
            if itcor == 0:
                U4, P4, R4 = U3, P3, R3
            U = (U3 + U4) * 0.5; P = (P3 + P4) * 0.5; R = (R3 + R4) * 0.5
            L0 = 1.0 / U
            X3 = X6 - dt / L0
            if X3 < X6:
                U3 = MUL * X3 + BUL; P3 = MPL * X3 + BPL; R3 = MRL * X3 + BRL
            else:
                U3 = MUR * X3 + BUR; P3 = MPR * X3 + BPR; R3 = MRR * X3 + BRR
            if abs(X3S - X3) < EL:
                break
            X3S = X3
        a3 = (ka * P3 / R3) ** 0.5
        A0 = a3 ** 2
        T0 = (((ka - 1) * (R3 * U3 * (dQq / dX))) / U3) * (X6 - X3) + P3 - (a3 ** 2) * R3
        T0 += _heat_source(P3, R3, U3, ka, area_fn, X3, cfg, X6 - X3)

        K4 = np.array([[1.0, QP, 0.0],
                        [1.0, -QM, 0.0],
                        [1.0, 0.0, -A0]])
        B4 = np.array([TP, TM, T0])
        V4 = np.linalg.solve(K4, B4)
        P4, U4, R4 = V4[0], V4[1], V4[2]

        if abs(U4 - U4S) < ECU and abs(P4 - P4S) < ECP and abs(R4 - R4S) < ECR:
            break
        U4S, P4S, R4S = U4, P4, R4

    return U4, P4, R4, X1, X2, X3


def contact(U5, P5, R5, U3, P3, R3L, R3R, U7, P7, R7, X5, X3, X7, cfg: Config, area_fn):
    """Contact-surface point solve (port of CONTACT.m). Returns (X4, U4, P4, R4L, R4R)."""
    ka, dt = cfg.ka, cfg.dt
    ITL, ITC = cfg.ITL, cfg.ITC
    EL, ECU, ECP, ECR = cfg.EL, cfg.ECU, cfg.ECP, cfg.ECR

    MUL = (U5 - U3) / (X5 - X3); BUL = U3 - MUL * X3
    MPL = (P5 - P3) / (X5 - X3); BPL = P3 - MPL * X3
    MRL = (R5 - R3L) / (X5 - X3); BRL = R3L - MRL * X3
    MUR = (U3 - U7) / (X3 - X7); BUR = U7 - MUR * X7
    MPR = (P3 - P7) / (X3 - X7); BPR = P7 - MPR * X7
    MRR = (R3R - R7) / (X3 - X7); BRR = R7 - MRR * X7

    U1, P1, R1 = U5, P5, R5
    U2, P2, R2 = U7, P7, R7
    X1S, X2S = X5, X7
    U4, P4, R4L, R4R = U5, P5, R5, R5
    U4S, P4S, R4LS, R4RS = U5, P5, R5, R5
    X4 = X3
    X1 = X1S; X2 = X2S

    for itcor in range(ITC):
        if itcor == 0:
            U4 = U3
        U = (U3 + U4) * 0.5
        L0 = 1.0 / U
        X4 = X3 + dt / L0

        # --- locate point 1 (C+) ---
        for itloc in range(ITL):
            if itcor == 0:
                U4, P4, R4 = U1, P1, R1
            U = (U1 + U4) * 0.5; P = (P1 + P4) * 0.5; R = (R1 + R4) * 0.5
            a = (ka * P / R) ** 0.5
            LP = 1.0 / (U + a)
            X1 = X4 - dt / LP
            U1 = MUL * X1 + BUL; P1 = MPL * X1 + BPL; R1 = MRL * X1 + BRL
            if abs(X1S - X1) < EL:
                break
            X1S = X1
        a1 = (ka * P1 / R1) ** 0.5
        A1 = area_fn(X1); A4 = area_fn(X4)
        QP = a1 * R1
        TP = -R1 * U1 * a1 ** 2 * ((np.log(A4) - np.log(A1)) / (X4 - X1)) * dt + P1 + a1 * R1 * U1
        dTP, _ = _friction_sources(U1, R1, a1, A1, cfg, dt)
        TP += dTP

        # --- locate point 2 (C-) ---
        for itloc in range(ITL):
            if itcor == 0:
                U4, P4, R4 = U2, P2, R2
            U = (U2 + U4) * 0.5; P = (P2 + P4) * 0.5; R = (R2 + R4) * 0.5
            a = (ka * P / R) ** 0.5
            LM = 1.0 / (U - a)
            X2 = X4 - dt / LM
            U2 = MUR * X2 + BUR; P2 = MPR * X2 + BPR; R2 = MRR * X2 + BRR
            if abs(X2S - X2) < EL:
                break
            X2S = X2
        a2 = (ka * P2 / R2) ** 0.5
        A2 = area_fn(X2)
        QM = a2 * R2
        TM = -R2 * U2 * a2 ** 2 * ((np.log(A4) - np.log(A2)) / (X4 - X2)) * dt + P2 - a2 * R2 * U2
        _, dTM = _friction_sources(U2, R2, a2, A2, cfg, dt)
        TM += dTM

        # --- path lines on each side of the contact surface (3L, 3R) ---
        a0L = (ka * P3 / R3L) ** 0.5
        A0L = a0L ** 2
        T0L = P3 - (a0L ** 2) * R3L
        a0R = (ka * P3 / R3R) ** 0.5
        A0R = a0R ** 2
        T0R = P3 - (a0R ** 2) * R3R
        A3 = area_fn(X3)
        dx_cs = X4 - X3
        T0L += _heat_source(P3, R3L, U3, ka, area_fn, X3, cfg, dx_cs)
        T0R += _heat_source(P3, R3R, U3, ka, area_fn, X3, cfg, dx_cs)

        K4 = np.array([[1.0, QP, 0.0, 0.0],
                        [1.0, -QM, 0.0, 0.0],
                        [1.0, 0.0, -A0L, 0.0],
                        [1.0, 0.0, 0.0, -A0R]])
        B4 = np.array([TP, TM, T0L, T0R])
        V4 = np.linalg.solve(K4, B4)
        P4, U4, R4L, R4R = V4[0], V4[1], V4[2], V4[3]

        if (abs(U4 - U4S) < ECU and abs(P4 - P4S) < ECP
                and abs(R4L - R4LS) < ECR and abs(R4R - R4RS) < ECR):
            break
        U4S, P4S, R4LS, R4RS = U4, P4, R4L, R4R

    return X4, U4, P4, R4L, R4R


def open_subin_r(U5, P5, R5, U6, P6, R6, X5, X6, cfg: Config, area_fn, Pa, Ra):
    """Right-end open boundary, subsonic inflow from atmosphere (port of OPEN_subin_R.m)."""
    ka, dt = cfg.ka, cfg.dt
    ITL, ITC = cfg.ITL, cfg.ITC
    EL, ECU, ECP, ECR = cfg.EL, cfg.ECU, cfg.ECP, cfg.ECR

    MUL = (U5 - U6) / (X5 - X6); BUL = U6 - MUL * X6
    MPL = (P5 - P6) / (X5 - X6); BPL = P6 - MPL * X6
    MRL = (R5 - R6) / (X5 - X6); BRL = R6 - MRL * X6

    U1, P1, R1 = U5, P5, R5
    X1S = X5
    U4 = U5
    P4, R4 = Pa, Ra  # frozen atmospheric stagnation conditions at the boundary
    U4S, P4S, R4S = U5, P5, R5
    X1 = X1S

    for itcor in range(ITC):
        for itloc in range(ITL):
            if itcor == 0:
                U4, P4, R4 = U1, P1, R1
            U = (U1 + U4) * 0.5; P = (P1 + P4) * 0.5; R = (R1 + R4) * 0.5
            a = (ka * P / R) ** 0.5
            LP = 1.0 / (U + a)
            X1 = X6 - dt / LP
            U1 = MUL * X1 + BUL; P1 = MPL * X1 + BPL; R1 = MRL * X1 + BRL
            if abs(X1S - X1) < EL:
                break
            X1S = X1
        a1 = (ka * P1 / R1) ** 0.5
        A1 = area_fn(X1); A4 = area_fn(X6)
        QP = a1 * R1
        TP = -R1 * U1 * a1 ** 2 * ((np.log(A4) - np.log(A1)) / (X6 - X1)) * dt + P1 + a1 * R1 * U1
        dTP, _ = _friction_sources(U1, R1, a1, A1, cfg, dt)
        TP += dTP

        U4 = (TP - P4) / QP

        if abs(U4 - U4S) < ECU and abs(P4 - P4S) < ECP and abs(R4 - R4S) < ECR:
            break
        U4S, P4S, R4S = U4, P4, R4

    return U4, P4, R4


def open_subin_l(U5, P5, R5, U6, P6, R6, X5, X6, cfg: Config, area_fn, Pa, Ra):
    """Left-end open boundary, subsonic inflow from atmosphere (port of OPEN_subin_L.m)."""
    ka, dt = cfg.ka, cfg.dt
    ITL, ITC = cfg.ITL, cfg.ITC
    EL, ECU, ECP, ECR = cfg.EL, cfg.ECU, cfg.ECP, cfg.ECR

    MUL = (U5 - U6) / (X5 - X6); BUL = U6 - MUL * X6
    MPL = (P5 - P6) / (X5 - X6); BPL = P6 - MPL * X6
    MRL = (R5 - R6) / (X5 - X6); BRL = R6 - MRL * X6

    U2, P2, R2 = U5, P5, R5
    X2S = X5
    U4 = U5
    P4, R4 = Pa, Ra
    U4S, P4S, R4S = U5, P5, R5
    X2 = X2S

    for itcor in range(ITC):
        for itloc in range(ITL):
            if itcor == 0:
                U4, P4, R4 = U2, P2, R2
            U = (U2 + U4) * 0.5; P = (P2 + P4) * 0.5; R = (R2 + R4) * 0.5
            a = (ka * P / R) ** 0.5
            LM = 1.0 / (U - a)
            X2 = X5 - dt / LM
            U2 = MUL * X2 + BUL; P2 = MPL * X2 + BPL; R2 = MRL * X2 + BRL
            if abs(X2S - X2) < EL:
                break
            X2S = X2
        a2 = (ka * P2 / R2) ** 0.5
        A2 = area_fn(X2); A4 = area_fn(X5)
        QM = a2 * R2
        TM = -R2 * U2 * a2 ** 2 * ((np.log(A4) - np.log(A2)) / (X5 - X2)) * dt + P2 - a2 * R2 * U2
        _, dTM = _friction_sources(U2, R2, a2, A2, cfg, dt)
        TM += dTM

        U4 = (P4 - TM) / QM

        if abs(U4 - U4S) < ECU and abs(P4 - P4S) < ECP and abs(R4 - R4S) < ECR:
            break
        U4S, P4S, R4S = U4, P4, R4

    return U4, P4, R4


def open_subout_l(U5, P5, R5, U6, P6, R6, X5, X6, cfg: Config, area_fn, Pa):
    """Left-end open boundary, subsonic outflow to atmosphere (port of OPEN_subout_L.m)."""
    ka, dt = cfg.ka, cfg.dt
    ITL, ITC = cfg.ITL, cfg.ITC
    EL, ECU, ECP, ECR = cfg.EL, cfg.ECU, cfg.ECP, cfg.ECR

    MUL = (U5 - U6) / (X5 - X6); BUL = U6 - MUL * X6
    MPL = (P5 - P6) / (X5 - X6); BPL = P6 - MPL * X6
    MRL = (R5 - R6) / (X5 - X6); BRL = R6 - MRL * X6

    U2, P2, R2 = U6, P6, R6
    U3, P3, R3 = U5, P5, R5
    X2S, X3S = X6, X5
    P4 = Pa
    U4, R4 = U5, R5
    U4S, P4S, R4S = U5, P5, R5
    X2 = X2S; X3 = X3S

    for itcor in range(ITC):
        for itloc in range(ITL):
            if itcor == 0:
                U4, R4 = U2, R2
            U = (U2 + U4) * 0.5; P = (P2 + P4) * 0.5; R = (R2 + R4) * 0.5
            a = (ka * P / R) ** 0.5
            LM = 1.0 / (U - a)
            X2 = X5 - dt / LM
            U2 = MUL * X2 + BUL; P2 = MPL * X2 + BPL; R2 = MRL * X2 + BRL
            if abs(X2S - X2) < EL:
                break
            X2S = X2
        a2 = (ka * P2 / R2) ** 0.5
        A2 = area_fn(X2); A4 = area_fn(X5)
        QM = a2 * R2
        TM = -R2 * U2 * a2 ** 2 * ((np.log(A4) - np.log(A2)) / (X5 - X2)) * dt + P2 - a2 * R2 * U2
        _, dTM = _friction_sources(U2, R2, a2, A2, cfg, dt)
        TM += dTM

        for itloc in range(ITL):
            if itcor == 0:
                U4, R4 = U3, R3
            U = (U3 + U4) * 0.5; P = (P3 + P4) * 0.5; R = (R3 + R4) * 0.5
            L0 = 1.0 / U
            X3 = X5 - dt / L0
            U3 = MUL * X3 + BUL; P3 = MPL * X3 + BPL; R3 = MRL * X3 + BRL
            if abs(X3S - X3) < EL:
                break
            X3S = X3
        a3 = (ka * P3 / R3) ** 0.5
        A0 = a3 ** 2
        T0 = P3 - (a3 ** 2) * R3
        T0 += _heat_source(P3, R3, U3, ka, area_fn, X3, cfg, X5 - X3)

        K4 = np.array([[-QM, 0.0], [0.0, -A0]])
        B4 = np.array([TM - P4, T0 - P4])
        V4 = np.linalg.solve(K4, B4)
        U4, R4 = V4[0], V4[1]

        if abs(U4 - U4S) < ECU and abs(P4 - P4S) < ECP and abs(R4 - R4S) < ECR:
            break
        U4S, P4S, R4S = U4, P4, R4

    return U4, P4, R4


def open_subout_r(U5, P5, R5, U6, P6, R6, X5, X6, cfg: Config, area_fn, Pa):
    """Right-end open boundary, subsonic outflow to atmosphere (port of OPEN_subout_R.m)."""
    ka, dt = cfg.ka, cfg.dt
    ITL, ITC = cfg.ITL, cfg.ITC
    EL, ECU, ECP, ECR = cfg.EL, cfg.ECU, cfg.ECP, cfg.ECR

    MUL = (U5 - U6) / (X5 - X6); BUL = U6 - MUL * X6
    MPL = (P5 - P6) / (X5 - X6); BPL = P6 - MPL * X6
    MRL = (R5 - R6) / (X5 - X6); BRL = R6 - MRL * X6

    U1, P1, R1 = U5, P5, R5
    U3, P3, R3 = U6, P6, R6
    X1S, X3S = X5, X6
    P4 = Pa
    U4, R4 = U6, R6
    U4S, P4S, R4S = U6, P6, R6
    X1 = X1S; X3 = X3S

    for itcor in range(ITC):
        for itloc in range(ITL):
            if itcor == 0:
                U4, R4 = U1, R1
            U = (U1 + U4) * 0.5; P = (P1 + P4) * 0.5; R = (R1 + R4) * 0.5
            a = (ka * P / R) ** 0.5
            LP = 1.0 / (U + a)
            X1 = X6 - dt / LP
            U1 = MUL * X1 + BUL; P1 = MPL * X1 + BPL; R1 = MRL * X1 + BRL
            if abs(X1S - X1) < EL:
                break
            X1S = X1
        a1 = (ka * P1 / R1) ** 0.5
        A1 = area_fn(X1); A4 = area_fn(X6)
        QP = a1 * R1
        TP = -R1 * U1 * a1 ** 2 * ((np.log(A4) - np.log(A1)) / (X6 - X1)) * dt + P1 + a1 * R1 * U1
        dTP, _ = _friction_sources(U1, R1, a1, A1, cfg, dt)
        TP += dTP

        for itloc in range(ITL):
            if itcor == 0:
                U4, R4 = U3, R3
            U = (U3 + U4) * 0.5; P = (P3 + P4) * 0.5; R = (R3 + R4) * 0.5
            L0 = 1.0 / U
            X3 = X6 - dt / L0
            U3 = MUL * X3 + BUL; P3 = MPL * X3 + BPL; R3 = MRL * X3 + BRL
            if abs(X3S - X3) < EL:
                break
            X3S = X3
        a3 = (ka * P3 / R3) ** 0.5
        A0 = a3 ** 2
        T0 = P3 - (a3 ** 2) * R3
        T0 += _heat_source(P3, R3, U3, ka, area_fn, X3, cfg, X6 - X3)

        K4 = np.array([[QP, 0.0], [0.0, -A0]])
        B4 = np.array([TP - P4, T0 - P4])
        V4 = np.linalg.solve(K4, B4)
        U4, R4 = V4[0], V4[1]

        if abs(U4 - U4S) < ECU and abs(P4 - P4S) < ECP and abs(R4 - R4S) < ECR:
            break
        U4S, P4S, R4S = U4, P4, R4

    return U4, P4, R4
