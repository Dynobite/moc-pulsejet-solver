"""
Main MOC driver loop: port of MESH.m.

This is a line-by-line transliteration of the original MATLAB driver, not a
redesign. MESH.m relies on a lot of MATLAB-specific behavior (1-based
indexing, mutation of pre-allocated matrices, `find()` returning the first
matching row index, etc.) and on several quirks/asymmetries that look like
bugs but are reproduced exactly here so the Python port can be validated
bit-for-bit against the original before anyone "fixes" them:

  * Rdat(n,j) is seeded from Rdat(n-1,j) while Pdat/Udat(n,j) are seeded
    from Pdat/Udat(n+2,j) when the right-end contact surface first forms
    (MESH.m line ~271).
  * The injector-pressure averaging loop `for of=jinj:1:(j-1)` only keeps
    the *last* Pcc value computed (the running sum is never accumulated),
    and is keyed on `jinj` (valve-opening time), not `jind`
    (charge-penetrates-AK time) which is used for the air-mass loop right
    above it.
  * Once a contact surface exists, I(k,j) for k below the CS keeps getting
    re-seeded to the static initial fill (1/2/3) for *future* time columns
    (the I matrix is fully pre-allocated for all j up front and only
    patched locally), so case 3 / case "z==1" logic re-triggers at the
    fixed row n each step rather than tracking a moving row index.

To keep the index arithmetic identical to the original, all 2-D state
arrays here are allocated with one extra dummy row and one extra dummy
column (index 0 in either axis is unused) so that MATLAB's 1-based
`array(k, j)` translates directly to `array[k, j]` in Python.

Functions used from the rest of the package (matching their MATLAB
counterparts):
    geometry.Geometry.area      <- AREA.m
    combustion.combust          <- COMBUST.m
    inject.inject                <- INJECT.m
    moc_points.inter             <- INTER.m
    moc_points.contact            <- CONTACT.m
    moc_points.open_subin_l/_r     <- OPEN_subin_L.m / OPEN_subin_R.m
    moc_points.open_subout_l/_r     <- OPEN_subout_L.m / OPEN_subout_R.m
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import Config
from .geometry import Geometry, default_geometry
from .combustion import CombustionState, combust
from .inject import inject
from .moc_points import (
    inter,
    contact,
    open_subin_l,
    open_subin_r,
    open_subout_l,
    open_subout_r,
)


@dataclass
class MeshResult:
    """Result of a full MESH.m-equivalent run.

    All 2-D arrays are shaped (n+3, m+1): row 0 and column 0 are unused
    padding so that `result.Pdat[k, j]` matches MATLAB's `Pdat(k,j)` for
    k in 1..n+2 and j in 1..m.
    """
    n: int
    m: int
    X: np.ndarray
    T: np.ndarray
    I: np.ndarray
    Pdat: np.ndarray
    Rdat: np.ndarray
    Udat: np.ndarray
    Tdat: np.ndarray
    A: np.ndarray
    cstate: CombustionState = field(repr=False, default=None)


def _find_eq(arr_1indexed: np.ndarray, value: float, n_plus_2: int) -> np.ndarray:
    """Port of MATLAB `find(arr(1:n+2) == value)`.

    `arr_1indexed` must be a full padded array (index 0 unused). Returns
    the 1-based row indices (matching MATLAB's `find`) where the first
    n_plus_2 valid (1-based) entries equal `value`, in ascending order.
    """
    window = arr_1indexed[1:n_plus_2 + 1]
    return np.flatnonzero(window == value) + 1


def simulate(cfg: Config | None = None, geom: Geometry | None = None,
             verbose: bool = False) -> MeshResult:
    """Run the full MOC simulation (port of MESH.m's main body).

    Returns a MeshResult with 1-indexed-compatible (n+3, m+1) arrays.
    """
    if cfg is None:
        cfg = Config()
    if geom is None:
        geom = default_geometry()
    area_fn = geom.area

    ka, Pa, Ta, Ra, Rg = cfg.ka, cfg.Pa, cfg.Ta, cfg.Ra, cfg.Rg
    L, Lak, Xinj, Lcc, Vk = cfg.L, cfg.Lak, cfg.Xinj, cfg.Lcc, cfg.Vk
    Tcomp, Uf = cfg.Tcomp, cfg.Uf
    dt, dX = cfg.dt, cfg.dX
    Pini, Rini, Uini = cfg.Pini, cfg.Rini, cfg.Uini

    # ----- trigger/flag state (mirrors the MATLAB scalars at the top of
    # MESH.m; St/Trs/Trr/zcom/Ga/Gf/frac_burned live in CombustionState) ---
    z = 0          # RT (right/tailpipe) end: 0 = outflow regime, 1 = inflow regime
    zav = 0        # AK (aerodynamic valve) end: 0 = inflow(intake), 1 = outflow established
    w = 0          # 0 = no contact surface yet, 1 = contact surface exists
    Xafl = 0.0     # flame-front penetration distance past the AK
    zq = 0         # 0 = first AK-front point not yet sampled
    zafl = 0       # trigger: flame front has reached the end of the AK (Lak)
    cstate = CombustionState()

    jinj = None    # time column when zav first becomes 1 (valve opens)
    jind = None    # time column when AK-penetration tracking (zav&zcom) starts
    Xc1 = Xc2 = 0.0
    CSLk = CSLj = CSRk = CSRj = None

    ks1 = ks2 = kc1 = kc2 = 0
    dq = 0.0

    # ----------------------- grid sizing -----------------------
    n = int(round(L / dX + 1))   # number of "vertical" grid columns (rounded)
    m = int(round(Tcomp / dt + 1))

    # ----------------------- I (point classification) -----------------------
    I = np.zeros((n + 3, m + 1), dtype=np.int64)
    I[1, 1:m + 1] = 1
    if n - 1 >= 2:
        I[2:n, 1:m + 1] = 2     # MATLAB I(2:(n-1),:) -> python rows 2..n-1 inclusive
    I[n, 1:m + 1] = 3

    # ----------------------- X (spatial coordinate) -----------------------
    X = np.zeros((n + 3, m + 1))
    base_x = np.arange(0, n) * dX
    base_x[-1] = L  # guard against floating point drift; X(n) must equal L exactly
    for jx in range(1, m + 1):
        X[1:n + 1, jx] = base_x
        X[n + 1:n + 3, jx] = L

    # ----------------------- T (time vector) -----------------------
    T = np.arange(0, m) * dt  # T[0] == 0 == t at j=1 (python 0-index here, not padded)

    # ----------------------- A (area at every initial grid point) -----------------------
    A = np.asarray(area_fn(X[:, 1]), dtype=float)  # constant across columns initially

    # ----------------------- state arrays -----------------------
    Pdat = np.ones((n + 3, m + 1))
    Rdat = np.ones((n + 3, m + 1))
    Udat = np.zeros((n + 3, m + 1))
    Tdat = np.zeros((n + 3, m + 1))

    Pdat[1:n + 3, 1] = Pini
    Rdat[1:n + 3, 1] = Rini
    Udat[1:n + 3, 1] = Uini

    # Optional ignition overpressure in the combustion-chamber region.
    # The CC spans k=1..k_cc where k_cc = round((Lak+Lcc)/dX).
    # Physically: the initial hot charge is already compressed by the ignition event.
    # Pressure and density are raised proportionally (constant temperature, ideal gas).
    if cfg.Pcc_ratio != 1.0:
        k_cc  = int(round((Lak + Lcc) / dX))
        Pcc   = Pini * cfg.Pcc_ratio
        Rcc   = Rini * cfg.Pcc_ratio     # ρ ∝ P at constant T (ideal gas)
        Pdat[1:k_cc + 1, 1] = Pcc
        Rdat[1:k_cc + 1, 1] = Rcc

    n2 = n + 2  # shorthand for "n+2", used constantly below

    # ----------------------- main time loop -----------------------
    for j in range(2, m + 1):

        # --- combustion trigger logic (launch vs running mode) ---
        if cstate.St == 0:
            ks1 = int((Lak + Xinj) / dX) + 2
            ks2 = int((Lak + Lcc) / dX)
            Tzar = 500.0
            dQ = combust(Tzar, cstate, cfg, Vk)
            dq = dQ
        elif cstate.zcom == 1:
            kc1 = int(Xc1 / dX) + 1
            kc2 = int(Xc2 / dX) + 1
            Tzar0 = 0.0
            for tz in range(kc1, kc2 + 1):
                Tzar0 += Pdat[tz, j - 1] / (Rg * Rdat[tz, j - 1])
            Tzar = Tzar0 / ((kc2 - kc1) + 1)
            dQ = combust(Tzar, cstate, cfg, Vk)
            dq = dQ / ((kc2 - kc1) + 1)
        else:
            pass  # no combustion this step; dQq below will be forced to 0

        br = 0

        # --- per-grid-point sweep ---
        for k in range(1, n2 + 1):
            ik = I[k, j]

            if ik == 1:  # ----- AK (aerodynamic valve) end -----
                U5, P5, R5, X5 = Udat[k, j - 1], Pdat[k, j - 1], Rdat[k, j - 1], X[k, j - 1]
                U6, P6, R6, X6 = Udat[k + 1, j - 1], Pdat[k + 1, j - 1], Rdat[k + 1, j - 1], X[k + 1, j - 1]

                if zav == 0:  # currently outflow regime
                    U4, P4, R4 = open_subout_l(U5, P5, R5, U6, P6, R6, X5, X6, cfg, area_fn, Pa)
                    if U4 > 0:  # flow reversed -> intake begins
                        U4, P4, R4 = open_subin_l(U5, P5, R5, U6, P6, R6, X5, X6, cfg, area_fn, Pa, Ra)
                        Udat[k, j], Pdat[k, j], Rdat[k, j] = U4, P4, R4
                        zav = 1
                        jinj = j
                        # St/Trr/zcom reset is done inside combust() once
                        # frac_burned reaches the completion threshold; see
                        # combustion.py (matches the MATLAB comment here).
                    else:
                        Udat[k, j], Pdat[k, j], Rdat[k, j] = U4, P4, R4
                else:  # currently intake regime
                    U4, P4, R4 = open_subin_l(U5, P5, R5, U6, P6, R6, X5, X6, cfg, area_fn, Pa, Ra)
                    if U4 < 0:  # flow reversed -> outflow resumes
                        U4, P4, R4 = open_subout_l(U5, P5, R5, U6, P6, R6, X5, X6, cfg, area_fn, Pa)
                        Udat[k, j], Pdat[k, j], Rdat[k, j] = U4, P4, R4
                        zav = 0
                    else:
                        Udat[k, j], Pdat[k, j], Rdat[k, j] = U4, P4, R4

            elif ik == 2:  # ----- interior point -----
                if cstate.St == 0:
                    dQq = dq if (ks1 <= k <= ks2) else 0.0
                else:
                    if cstate.zcom == 1:
                        dQq = dq if (kc1 <= k <= kc2) else 0.0
                    else:
                        dQq = 0.0

                # locate (k,j-1)-equivalent column index whose X matches X(k,j)
                matches = _find_eq(X[:, j - 1], X[k, j], n2)
                k4 = int(matches[0])

                cs_left = (I[k - 1, j] == 4 and I[k4 + 1, j - 1] == 4)
                cs_right = (I[k + 1, j] == 4 and I[k4 - 1, j - 1] == 4)
                if cs_left or cs_right:
                    I[k, j] = 251  # mark for post-sweep linear interpolation (type 1)
                else:
                    U5, P5, R5, X5 = Udat[k4 - 1, j - 1], Pdat[k4 - 1, j - 1], Rdat[k4 - 1, j - 1], X[k4 - 1, j - 1]
                    U6, P6, R6, X6 = Udat[k4, j - 1], Pdat[k4, j - 1], Rdat[k4, j - 1], X[k4, j - 1]
                    U7, P7, R7, X7 = Udat[k4 + 1, j - 1], Pdat[k4 + 1, j - 1], Rdat[k4 + 1, j - 1], X[k4 + 1, j - 1]

                    U4, P4, R4, X1, X2, X3 = inter(dQq, U5, P5, R5, U6, P6, R6, U7, P7, R7,
                                                    X5, X6, X7, cfg, area_fn)

                    if I[k4 - 1, j - 1] == 4 or I[k4 + 1, j - 1] == 4:
                        if (X1 - X5) < 0 or (X7 - X2) < 0:
                            I[k, j] = 252  # mark for post-sweep linear interpolation (type 2)
                        else:
                            Udat[k, j], Pdat[k, j], Rdat[k, j] = U4, P4, R4
                    else:
                        Udat[k, j], Pdat[k, j], Rdat[k, j] = U4, P4, R4

            elif ik == 3:  # ----- RT (tailpipe/open) end -----
                if z == 0:  # currently outflow regime
                    k3 = int(_find_eq(I[:, j - 1], 3, n2)[0])
                    kx = int(_find_eq(X[:, j - 1], L - dX, n2)[0])
                    U5, P5, R5, X5 = Udat[kx, j - 1], Pdat[kx, j - 1], Rdat[kx, j - 1], X[kx, j - 1]
                    U6, P6, R6, X6 = Udat[k3, j - 1], Pdat[k3, j - 1], Rdat[k3, j - 1], X[k3, j - 1]

                    U4, P4, R4 = open_subout_r(U5, P5, R5, U6, P6, R6, X5, X6, cfg, area_fn, Pa)

                    if U4 < 0:  # flow reversed -> intake begins, contact surface forms
                        U4, P4, R4 = open_subin_r(U5, P5, R5, U6, P6, R6, X5, X6, cfg, area_fn, Pa, Ra)
                        Udat[n2, j], Pdat[n2, j], Rdat[n2, j] = U4, P4, R4
                        X[n2, j] = L
                        I[n2, j] = 3

                        Udat[n, j] = Udat[n2, j]
                        Udat[n + 1, j] = Udat[n2, j]
                        Pdat[n, j] = Pdat[n2, j]
                        Pdat[n + 1, j] = Pdat[n2, j]
                        Rdat[n, j] = Rdat[n - 1, j]      # asymmetric vs P/U -- matches MESH.m exactly
                        Rdat[n + 1, j] = Rdat[n2, j]
                        X[n, j] = L
                        X[n + 1, j] = L
                        I[n, j] = 4
                        I[n + 1, j] = 4

                        CSLk, CSLj = n, j
                        CSRk, CSRj = n + 1, j
                        w = 1
                        z = 1
                        br = 1  # break out of the k-loop for this time step
                    else:  # outflow continues
                        if w == 0:
                            Udat[k, j], Pdat[k, j], Rdat[k, j] = U4, P4, R4
                            Udat[k + 1, j] = U4; Udat[k + 2, j] = U4
                            Pdat[k + 1, j] = P4; Pdat[k + 2, j] = P4
                            Rdat[k + 1, j] = R4; Rdat[k + 2, j] = R4
                            X[k + 1, j] = L
                            X[k + 2, j] = L
                            I[k + 1, j] = 0
                            I[k + 2, j] = 0
                        else:
                            Udat[k, j], Pdat[k, j], Rdat[k, j] = U4, P4, R4
                else:  # currently inflow regime (z == 1)
                    k3 = int(_find_eq(I[:, j - 1], 3, n2)[0])
                    kx = int(_find_eq(X[:, j - 1], L - dX, n2)[0])
                    U5, P5, R5, X5 = Udat[kx, j - 1], Pdat[kx, j - 1], Rdat[kx, j - 1], X[kx, j - 1]
                    U6, P6, R6, X6 = Udat[k3, j - 1], Pdat[k3, j - 1], Rdat[k3, j - 1], X[k3, j - 1]

                    U4, P4, R4 = open_subin_r(U5, P5, R5, U6, P6, R6, X5, X6, cfg, area_fn, Pa, Ra)

                    if U4 > 0:  # flow reversed -> outflow resumes
                        U4, P4, R4 = open_subout_r(U5, P5, R5, U6, P6, R6, X5, X6, cfg, area_fn, Pa)
                        Udat[k, j], Pdat[k, j], Rdat[k, j] = U4, P4, R4
                        z = 0
                    else:
                        Udat[k, j], Pdat[k, j], Rdat[k, j] = U4, P4, R4
            else:
                pass  # otherwise: nothing (matches MATLAB's `otherwise` no-op)

            if br == 1:
                br = 0
                break  # exit the k-loop early (mirrors MESH.m's `for k=1:n+2` break)

        # --- post-sweep: resolve points marked 251/252 by plain linear interpolation ---
        for k in range(1, n2 + 1):
            if I[k, j] == 251 or I[k, j] == 252:
                MU = (Udat[k - 1, j] - Udat[k + 1, j]) / (X[k - 1, j] - X[k + 1, j])
                MP = (Pdat[k - 1, j] - Pdat[k + 1, j]) / (X[k - 1, j] - X[k + 1, j])
                MR = (Rdat[k - 1, j] - Rdat[k + 1, j]) / (X[k - 1, j] - X[k + 1, j])
                BU = Udat[k + 1, j] - MU * X[k + 1, j]
                BP = Pdat[k + 1, j] - MP * X[k + 1, j]
                BR = Rdat[k + 1, j] - MR * X[k + 1, j]

                U4 = MU * X[k, j] + BU
                P4 = MP * X[k, j] + BP
                R4 = MR * X[k, j] + BR
                Udat[k, j], Pdat[k, j], Rdat[k, j] = U4, P4, R4

        # --- contact-surface advance / row insertion ---
        if j < m:
            if w == 1:  # a contact surface exists
                if CSLk == n and CSRk == n + 1:
                    # CS is still at its just-formed location
                    U5, P5, R5, X5 = Udat[CSLk - 1, j], Pdat[CSLk - 1, j], Rdat[CSLk - 1, j], X[CSLk - 1, j]
                    U7, P7, R7, X7 = 0.0001, Pa, Ra, L + dX
                    U3, P3 = Udat[CSLk, j], Pdat[CSLk, j]
                    R3L, R3R = Rdat[CSLk, j], Rdat[CSRk + 1, j]
                    X3 = X[CSLk, j]
                else:
                    l1 = X[CSLk, CSLj] - X[CSLk - 1, CSLj]
                    l2 = X[CSRk + 1, CSRj] - X[CSRk, CSRj]
                    l = l1 - l2
                    if l < 0:
                        U5, P5, R5 = Udat[CSLk - 2, CSLj], Pdat[CSLk - 2, CSLj], Rdat[CSLk - 2, CSLj]
                        X5 = X[CSLk - 2, CSLj]
                        U7, P7, R7 = Udat[CSRk + 1, CSRj], Pdat[CSRk + 1, CSRj], Rdat[CSRk + 1, CSRj]
                        X7 = X[CSRk + 1, CSRj]
                        U3, P3, R3L = Udat[CSLk, CSLj], Pdat[CSLk, CSLj], Rdat[CSLk, CSLj]
                        R3R = Rdat[CSRk, CSRj]
                        X3 = X[CSLk, CSLj]
                    elif l > 0 and (CSRk + 1) == n2:
                        U5, P5, R5 = Udat[CSLk - 1, CSLj], Pdat[CSLk - 1, CSLj], Rdat[CSLk - 1, CSLj]
                        X5 = X[CSLk - 1, CSLj]
                        U7, P7, R7 = Udat[CSRk + 1, CSLj], Pdat[CSRk + 1, CSLj], Rdat[CSRk + 1, CSLj]
                        X7 = X[CSRk + 1, CSLj]
                        U3, P3, R3L = Udat[CSLk, CSLj], Pdat[CSLk, CSLj], Rdat[CSLk, CSLj]
                        R3R = Rdat[CSRk, CSRj]
                        X3 = X[CSLk, CSLj]
                    else:
                        U5, P5, R5 = Udat[CSLk - 1, CSLj], Pdat[CSLk - 1, CSLj], Rdat[CSLk - 1, CSLj]
                        X5 = X[CSLk - 1, CSLj]
                        U7, P7, R7 = Udat[CSRk + 2, CSLj], Pdat[CSRk + 2, CSLj], Rdat[CSRk + 2, CSLj]
                        X7 = X[CSRk + 2, CSLj]
                        U3, P3, R3L = Udat[CSLk, CSLj], Pdat[CSLk, CSLj], Rdat[CSLk, CSLj]
                        R3R = Rdat[CSRk, CSRj]
                        X3 = X[CSLk, CSLj]

                X4, U4, P4, R4L, R4R = contact(U5, P5, R5, U3, P3, R3L, R3R, U7, P7, R7,
                                                X5, X3, X7, cfg, area_fn)

                if X4 < L:  # CS has not yet exited the duct
                    kmin = int(X4 / dX) + 1
                    jmin = j + 1  # (unused downstream, kept for parity with MESH.m)

                    CSLk, CSLj = kmin + 1, j + 1
                    CSRk, CSRj = kmin + 2, j + 1

                    Imov = I[(kmin + 1):(n + 1), j + 1].copy()
                    Xmov = X[(kmin + 1):(n + 1), j + 1].copy()
                    I[(kmin + 3):(n + 3), j + 1] = Imov
                    X[(kmin + 3):(n + 3), j + 1] = Xmov

                    Udat[(kmin + 1):(kmin + 3), j + 1] = U4
                    Pdat[(kmin + 1):(kmin + 3), j + 1] = P4
                    Rdat[kmin + 1, j + 1] = R4L
                    Rdat[kmin + 2, j + 1] = R4R
                    X[(kmin + 1):(kmin + 3), j + 1] = X4
                    I[(kmin + 1):(kmin + 3), j + 1] = 4
                else:  # CS has exited the duct
                    w = 0

        # --- flame-front penetration through the AK into the combustion chamber ---
        if zav == 1 and cstate.zcom == 0:
            if zq == 0:
                Uafl = Udat[1, j]
                zq = 1
            else:
                kl = int(Xafl / dX) + 1
                kr = kl + 1
                MUa = (Udat[kl, j] - Udat[kr, j]) / (X[kl, j] - X[kr, j])
                BUa = Udat[kr, j] - MUa * X[kr, j]
                Uafl = MUa * Xafl + BUa

            Xafl = Xafl + dt * Uafl
            if Xafl >= Lak and zafl == 0:
                zafl = 1
                jind = j

        # --- combustion-chamber inflammation-zone bookkeeping ---
        if zafl == 1 and jind is not None and j > jind:
            kz1 = int(Lak / dX) + 2
            kz2 = int(Xafl / dX)
            Umix = np.sum(Udat[kz1:kz2 + 1, j]) / len(Udat[kz1:kz2 + 1, j])
            if Umix <= Uf and Xafl > (Lak + Xinj):
                k1 = int(Lak / dX) + 1
                Aa = A[k1]
                for o in range(jind, j):
                    Ra_avg = (Rdat[k1, o] + Rdat[k1, o + 1]) / 2
                    Ua_avg = (Udat[k1, o] + Udat[k1, o + 1]) / 2
                    cstate.Ga = cstate.Ga + Ra_avg * Ua_avg * Aa * dt

                kf = int((Lak + Xinj) / dX) + 2
                Pcc = None
                for of in range(jinj, j):
                    Pcc = (Pdat[kf, of] + Pdat[kf, of + 1]) / 2
                Gfi = inject(Pcc, ka, Rg)
                cstate.Gf = cstate.Gf + Gfi

                Xc1 = Lak + Xinj
                Xc2 = Xafl

                cstate.Trr = 0
                cstate.zcom = 1

                zq = 0
                zafl = 0
                Xafl = 0.0

        if verbose:
            print(f"TimeStep={j}")

    # ----------------------- temperature post-processing -----------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        Tdat[1:n2 + 1, 1:m + 1] = Pdat[1:n2 + 1, 1:m + 1] / (Rg * Rdat[1:n2 + 1, 1:m + 1])

    return MeshResult(n=n, m=m, X=X, T=T, I=I, Pdat=Pdat, Rdat=Rdat, Udat=Udat,
                       Tdat=Tdat, A=A, cstate=cstate)
