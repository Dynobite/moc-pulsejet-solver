"""
xt_diagram.py — x-t (space-time) diagram: the natural visualization for MOC.

The x-t plane shows the COMPLETE space-time history of the solution in one image:
  x-axis  : spatial coordinate along the duct  [0, L]
  t-axis  : physical time                       [0, Tcomp]
  colour  : field variable (P-Pa, U, ρ, T)

This is the canonical visualization for MOC solvers because the characteristic
lines (C⁺, C⁻, C₀) ARE the computation paths — wave propagation appears as
diagonal bands, reflections as V-shapes, and the contact surface as a curved
trajectory through the plane.

Three public functions
──────────────────────
plot_xt_field
    Static 2-D heatmap of the complete space-time solution.

animate_xt
    Builds the x-t plane progressively from t = 0, like watching the solver
    march forward in time.  Optionally overlays approximate characteristic
    lines and the contact-surface trajectory.

plot_xt_with_chars
    Static x-t heatmap with approximate characteristic lines overlaid.

All animations return a matplotlib.animation.FuncAnimation; save with
moc.plotting.save_animation(anim, "xt.mp4").
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.lines import Line2D

from .config import Config
from .mesh import MeshResult


# ── helpers ──────────────────────────────────────────────────────────────────

_FIELD_META = {
    "P": dict(label="P − Pₐ  (Pa)",  cmap="RdBu_r",  diverge=True),
    "U": dict(label="U  (m/s)",       cmap="RdBu_r",  diverge=True),
    "R": dict(label="ρ  (kg/m³)",     cmap="viridis",  diverge=False),
    "T": dict(label="T  (K)",         cmap="inferno",  diverge=False),
}


def _extract(result: MeshResult, cfg: Config,
             field: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
    """Return (x_1d, t_1d, Z_2d, label, cmap).

    Z_2d has shape (n_x, n_t) — [space, time] — matching pcolormesh convention.
    """
    field = field.upper()
    if field not in _FIELD_META:
        raise ValueError(f"field must be one of {list(_FIELD_META)}, got {field!r}")

    n2 = result.n + 2
    x = result.X[1:n2 + 1, 1]        # spatial positions, 1-D (n+2,)
    t = result.T                       # time array, 1-D (m,) — T[j-1] at data col j

    raw = {
        "P": result.Pdat[1:n2 + 1, 1:result.m + 1] - cfg.Pa,
        "U": result.Udat[1:n2 + 1, 1:result.m + 1],
        "R": result.Rdat[1:n2 + 1, 1:result.m + 1],
        "T": result.Tdat[1:n2 + 1, 1:result.m + 1],
    }[field]                           # shape (n_x, n_t)

    meta = _FIELD_META[field]
    return x, t, raw, meta["label"], meta["cmap"]


def _norm(Z: np.ndarray, diverge: bool, vmin=None, vmax=None):
    """Return an appropriate matplotlib Normalize instance."""
    _vmin = float(Z.min()) if vmin is None else vmin
    _vmax = float(Z.max()) if vmax is None else vmax
    if diverge and _vmin < 0 < _vmax:
        return TwoSlopeNorm(vmin=_vmin, vcenter=0.0, vmax=_vmax)
    return Normalize(vmin=_vmin, vmax=_vmax)


def _trace_characteristics(result: MeshResult, cfg: Config,
                             n_lines: int = 14) -> dict[str, list]:
    """Approximate C⁺, C⁻, C₀ trajectories by forward-integrating the stored field.

    Starting positions are spread evenly across [0, L].  Each trajectory is
    integrated with the local (u ± a) or u at the nearest grid point, stepping
    by dt.  Lines stop when they exit [0, L].

    Returns dict with keys 'cp', 'cm', 'c0', each a list of (x_arr, t_arr).
    """
    ka = cfg.ka
    dt = cfg.dt
    L  = cfg.L
    n2 = result.n + 2
    m  = result.m

    # Spatial grid at first time step (used for nearest-point lookup)
    xg = result.X[1:n2 + 1, 1]       # (n+2,)

    # Starting x positions, avoiding exact endpoints (reflect immediately)
    x0_arr = np.linspace(0.01 * L, 0.99 * L, n_lines)

    def _integrate(x0: float, sign: int):
        """sign: +1 → C⁺, −1 → C⁻, 0 → C₀."""
        xs = [x0]
        ts = [0.0]
        x  = x0
        for j in range(1, m):
            k = int(np.argmin(np.abs(xg - x)))   # nearest grid index (0-based into xg)
            k1 = k + 1                             # back to 1-based
            P  = result.Pdat[k1, j]
            R  = result.Rdat[k1, j]
            u  = result.Udat[k1, j]
            a  = math.sqrt(ka * P / R)
            x += (u + sign * a) * dt
            if x < 0.0 or x > L:
                break
            xs.append(x)
            ts.append(result.T[j - 1])
        return np.array(xs), np.array(ts)

    cp = [_integrate(x0, +1) for x0 in x0_arr]
    cm = [_integrate(x0, -1) for x0 in x0_arr]
    c0 = [_integrate(x0,  0) for x0 in x0_arr]
    return {"cp": cp, "cm": cm, "c0": c0}


def _contact_surface_trajectory(result: MeshResult,
                                  cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Extract contact-surface trajectory from result.I[k,j] == 4.

    Returns (x_cs, t_cs) or (empty, empty) if no CS exists.
    """
    n2  = result.n + 2
    xs, ts = [], []
    for j in range(1, result.m + 1):
        row = result.I[1:n2 + 1, j]
        ks  = np.where(row == 4)[0]     # 0-based into the 1..n+2 slice
        if len(ks):
            k1 = ks[0] + 1              # 1-based
            xs.append(result.X[k1, j])
            ts.append(result.T[j - 1])
    return np.array(xs), np.array(ts)


# ── public API ───────────────────────────────────────────────────────────────

def plot_xt_field(result: MeshResult, cfg: Config, field: str = "P",
                   ax=None, *, cmap: str | None = None,
                   vmin: float | None = None, vmax: float | None = None,
                   show_contact_surface: bool = True) -> plt.Axes:
    """Static x-t space-time heatmap of the full solution.

    The colour map is automatically diverging (centred at zero) for P-Pa
    and U, and sequential for ρ and T.

    Args:
        result, cfg : solver output and config used to produce it.
        field       : 'P' | 'U' | 'R' | 'T'  (case-insensitive).
        ax          : existing Axes to draw into; creates one if None.
        cmap        : override the default colormap.
        vmin, vmax  : override the colour scale limits.
        show_contact_surface : draw the CS trajectory if one was produced.

    Returns the Axes.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 6))

    x, t, Z, label, default_cmap = _extract(result, cfg, field)
    cm = cmap or default_cmap
    nrm = _norm(Z, _FIELD_META[field.upper()]["diverge"], vmin, vmax)

    # pcolormesh: X → spatial, Y → time, Z.T → (n_t, n_x)
    mesh = ax.pcolormesh(x, t * 1e3, Z.T, cmap=cm, norm=nrm,
                          shading="auto", rasterized=True)
    plt.colorbar(mesh, ax=ax, label=label, shrink=0.85)

    if show_contact_surface:
        x_cs, t_cs = _contact_surface_trajectory(result, cfg)
        if len(x_cs):
            ax.plot(x_cs, t_cs * 1e3, color="white", linewidth=1.5,
                    linestyle="--", label="contact surface", zorder=3)
            ax.legend(fontsize=8, loc="upper right")

    ax.set_xlabel("x  (m)")
    ax.set_ylabel("t  (ms)")
    ax.set_title(f"x-t diagram — {_FIELD_META[field.upper()]['label']}")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(t[0] * 1e3, t[-1] * 1e3)
    return ax


def plot_xt_with_chars(result: MeshResult, cfg: Config, field: str = "P",
                        ax=None, *, n_char_lines: int = 14,
                        show_cp: bool = True, show_cm: bool = True,
                        show_c0: bool = False,
                        show_contact_surface: bool = True,
                        char_alpha: float = 0.45,
                        cmap: str | None = None) -> plt.Axes:
    """Static x-t heatmap with approximate characteristic lines overlaid.

    C⁺ (rightward acoustic) lines are drawn in white, C⁻ (leftward) in cyan,
    and C₀ (path lines) in yellow — all semi-transparent so the colour field
    remains readable.

    Args:
        n_char_lines    : number of evenly-spaced starting positions for
                          characteristic tracing.
        show_cp/cm/c0   : toggle each family.
        char_alpha      : transparency of the characteristic lines.

    Returns the Axes.
    """
    ax = plot_xt_field(result, cfg, field, ax, cmap=cmap,
                        show_contact_surface=show_contact_surface)

    chars = _trace_characteristics(result, cfg, n_char_lines)

    char_styles = [
        ("cp", "white",  "C⁺"),
        ("cm", "cyan",   "C⁻"),
        ("c0", "yellow", "C₀"),
    ]
    legend_handles = []
    for key, color, label in char_styles:
        show = {"cp": show_cp, "cm": show_cm, "c0": show_c0}[key]
        if not show:
            continue
        first = True
        for x_tr, t_tr in chars[key]:
            ax.plot(x_tr, t_tr * 1e3, color=color, linewidth=0.7,
                    alpha=char_alpha, zorder=4)
            if first:
                legend_handles.append(
                    Line2D([0], [0], color=color, linewidth=1.2, label=label))
                first = False

    if legend_handles:
        leg = ax.get_legend()
        existing = leg.legend_handles if leg else []
        ax.legend(handles=existing + legend_handles, fontsize=8,
                  loc="upper right")
    return ax


def animate_xt(result: MeshResult, cfg: Config, field: str = "P", *,
                show_characteristics: bool = True,
                n_char_lines: int = 12,
                show_cp: bool = True,
                show_cm: bool = True,
                show_c0: bool = False,
                show_contact_surface: bool = True,
                char_alpha: float = 0.5,
                frame_stride: int = 3,
                fps: int = 15,
                figsize: tuple[float, float] = (9, 6)):
    """Animated x-t diagram — the solution builds up from t=0.

    Each frame reveals another slice of time, with a white scan-line showing
    the current simulation time front.  Characteristic lines grow upward as
    the solver advances, making the MOC computation visually explicit.

    Args:
        show_characteristics : trace and animate C⁺ / C⁻ lines.
        n_char_lines         : number of characteristic starting positions.
        show_cp / cm / c0    : toggle each characteristic family.
        char_alpha           : transparency of characteristic lines.
        frame_stride         : render every Nth time step (higher = faster render).
        fps                  : playback speed.
        figsize              : figure size.

    Returns a matplotlib.animation.FuncAnimation.
    Use moc.plotting.save_animation(anim, "xt.mp4") to save.
    """
    x, t, Z, label, default_cmap = _extract(result, cfg, field)
    cm = default_cmap
    diverge = _FIELD_META[field.upper()]["diverge"]
    nrm = _norm(Z, diverge)

    # Pre-trace characteristics
    chars = {} if not show_characteristics else \
        _trace_characteristics(result, cfg, n_char_lines)

    x_cs, t_cs = _contact_surface_trajectory(result, cfg) \
        if show_contact_surface else (np.array([]), np.array([]))

    # Frame indices (0-based into t array)
    n_t = len(t)
    frame_cols = list(range(0, n_t, max(1, frame_stride)))
    if frame_cols[-1] != n_t - 1:
        frame_cols.append(n_t - 1)

    # ── figure setup ─────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=figsize)
    t_ms = t * 1e3

    # Background: full dimmed field
    ax.pcolormesh(x, t_ms, Z.T, cmap=cm, norm=nrm,
                   shading="auto", alpha=0.12, rasterized=True, zorder=0)

    # Active field (will be revealed frame by frame via masked array)
    Z_init = np.full_like(Z, np.nan)
    mesh_active = ax.pcolormesh(x, t_ms, Z_init.T, cmap=cm, norm=nrm,
                                 shading="auto", rasterized=True, zorder=1)
    plt.colorbar(mesh_active, ax=ax, label=label, shrink=0.85)

    # Scan line at current time front
    scan_line = ax.axhline(t_ms[0], color="white", linewidth=1.2,
                            linestyle="-", alpha=0.9, zorder=5)

    # Time readout
    time_text = ax.text(0.02, 0.97, "", transform=ax.transAxes,
                         color="white", fontsize=9, va="top",
                         bbox=dict(boxstyle="round,pad=0.3",
                                   facecolor="black", alpha=0.45))

    # Contact surface line (grows as CS moves)
    cs_line, = ax.plot([], [], color="white", linewidth=1.5,
                        linestyle="--", zorder=6, label="contact surface")

    # Pre-create characteristic line objects
    char_line_objects: dict[str, list[Line2D]] = {"cp": [], "cm": [], "c0": []}
    char_styles = [
        ("cp", "white",  show_cp),
        ("cm", "cyan",   show_cm),
        ("c0", "yellow", show_c0),
    ]
    for key, color, show in char_styles:
        if not show or key not in chars:
            continue
        for _ in chars[key]:
            ln, = ax.plot([], [], color=color, linewidth=0.7,
                          alpha=char_alpha, zorder=4)
            char_line_objects[key].append(ln)

    # Legend
    legend_handles = []
    if len(x_cs):
        legend_handles.append(
            Line2D([0], [0], color="white", linewidth=1.5,
                   linestyle="--", label="contact surface"))
    for key, color, show in char_styles:
        if show and key in chars and chars[key]:
            legend_handles.append(
                Line2D([0], [0], color=color, linewidth=1.2,
                       label={"cp": "C⁺", "cm": "C⁻", "c0": "C₀"}[key]))
    if legend_handles:
        ax.legend(handles=legend_handles, fontsize=8, loc="upper right")

    ax.set_xlabel("x  (m)")
    ax.set_ylabel("t  (ms)")
    ax.set_title(f"x-t diagram — {label}")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(t_ms[0], t_ms[-1])

    # ── update function ───────────────────────────────────────────────────────
    def update(fi: int):
        j_up = frame_cols[fi]           # reveal up to this index (0-based)
        t_now = t_ms[j_up]

        # Reveal Z up to j_up
        Z_rev = np.full_like(Z, np.nan)
        Z_rev[:, :j_up + 1] = Z[:, :j_up + 1]
        mesh_active.set_array(Z_rev.T.ravel())

        # Scan line
        scan_line.set_ydata([t_now, t_now])

        # Time readout
        time_text.set_text(f"t = {t[j_up] * 1e3:.4f} ms")

        # Contact surface (show portion up to t_now)
        if len(x_cs):
            mask = t_cs * 1e3 <= t_now
            cs_line.set_data(x_cs[mask], t_cs[mask] * 1e3)

        # Characteristic lines (show portion up to t_now)
        for key, _, show in char_styles:
            if not show or key not in chars:
                continue
            for ln, (x_tr, t_tr) in zip(char_line_objects[key], chars[key]):
                mask = t_tr * 1e3 <= t_now
                ln.set_data(x_tr[mask], t_tr[mask] * 1e3)

        artists = [mesh_active, scan_line, time_text, cs_line]
        for lines in char_line_objects.values():
            artists.extend(lines)
        return artists

    anim = animation.FuncAnimation(
        fig, update, frames=len(frame_cols),
        interval=1000.0 / fps, blit=False)
    fig.tight_layout()
    return anim
