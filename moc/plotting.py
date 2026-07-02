"""
Plotting: port of the plotting code at the end of MESH.m.

The original produces a single 2x2 `subplot(221..224)` figure:
    221 - P(X)-Pa snapshots at several fractions of the run, all on one axes
    222 - P(t)-Pa "realization" at a fixed point ("point #7", k=85,
          X=20mm from the combustion chamber per the original's comment)
    223 - U(X) snapshots at several fractions of the run
    224 - R(X) snapshots at several fractions of the run

Two faithfulness notes carried over from MESH.m, both preserved by default
(see `fix_point7_bug` below for the one that's actually worth fixing):

  * subplot(222) plots `Pdat(85, :)` seven times under seven different
    colors/labels in the legend (red/green/blue/black/yellow/magenta/cyan)
    instead of seven different grid points -- almost certainly a
    copy/paste bug in the MATLAB (the other three subplots vary the time
    *fraction* across 7 curves; this one was clearly meant to vary the
    spatial *point* across 7 curves at a fixed set of times, or vice
    versa, but as written every curve is identical). We reproduce this
    by default for validation parity, and offer `fix_point7_bug=True` to
    instead plot Pdat at 7 different evenly-spaced points along the duct,
    which is what the subplot title/legend intent suggests.
  * The original also hard-codes k=85 for "point #7"; that's only valid
    for the default dX=3e-3/L=0.843 grid (n=282). We instead expose this
    as `probe_index` (1-based, matching MATLAB k) so callers with a
    different grid don't silently index out of bounds.
  * A few extra plots are commented out in the original (T(X), and a
    plain (non Pa-shifted) P(X)); we don't port those since they're not
    actually produced by the reference run, but they're trivial to add
    by following the same pattern as the others if wanted.

All plotting functions take a `moc.mesh.MeshResult` plus the `Config` used
to produce it (for `Pa`) and an optional matplotlib Axes/Figure to draw
into, so this module has no implicit global plotting state.

`plot_geometry` / `plot_geometry_from_result` additionally port the
*commented-out* geometry-preview subplot from MESH.m
(`plot(X, sqrt(A/pi)); axis equal; title('Geometry')`), letting you see
the actual duct radius profile `Geometry` is modeling -- e.g. to confirm
a custom `GeometrySegment` list (tapered exhaust shapes, etc.) looks
right before running a full simulation. `plot_geometry` resamples the
`Geometry` object smoothly along X (so tapers are visible even on a
coarse mesh); `plot_geometry_from_result` instead reuses a `MeshResult`'s
already-computed `A`/`X` grid arrays, matching the original MATLAB
comment more literally (grid-point resolution only).

`animate_field` / `animate_summary` turn the same snapshot data into
actual animations (wave propagation along X over time) instead of a
handful of overlaid static curves -- there's no MATLAB equivalent for
these, since MESH.m only ever plotted static snapshots.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from .config import Config
from .geometry import Geometry
from .mesh import MeshResult

# fractions of the run (of m) sampled for the X-snapshot plots, and the
# matching colors, in the same order as MESH.m's plot(...) argument list
_SNAPSHOT_FRACS: Sequence[float] = (0.1, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
_SNAPSHOT_COLORS: Sequence[str] = (
    "red", "green", "blue", "black", "yellow", "magenta", "cyan",
)

# default probe point for the P(t) plot ("point #7" in MESH.m, k=85,
# only valid for the default n=282 grid -- see probe_index docs below)
_DEFAULT_PROBE_K = 85

# field metadata shared by animate_field / animate_summary
_FIELD_INFO = {
    "P": dict(label="P-Pa (Pa)", color="red"),
    "U": dict(label="U (m/s)", color="blue"),
    "R": dict(label="R (kg/m3)", color="green"),
    "T": dict(label="T (K)", color="purple"),
}


def _field_data(result: MeshResult, field: str):
    """Resolve a field name ('P'/'U'/'R'/'T', case-insensitive) to its array."""
    field = field.upper()
    arrs = {"P": result.Pdat, "U": result.Udat, "R": result.Rdat, "T": result.Tdat}
    if field not in arrs:
        raise ValueError(f"field must be one of {list(arrs)}, got {field!r}")
    return field, arrs[field]


def _frame_columns(m: int, frame_stride: int) -> list[int]:
    """1-based time-columns to animate: 1, 1+stride, ..., always ending at m."""
    cols = list(range(1, m + 1, max(1, frame_stride)))
    if cols[-1] != m:
        cols.append(m)
    return cols


def _snapshot_columns(m: int) -> list[int]:
    """1-based MATLAB-style column indices: round(frac * m), frac in _SNAPSHOT_FRACS."""
    return [int(round(f * m)) for f in _SNAPSHOT_FRACS]


def plot_geometry(geom: Geometry, cfg: Config, ax=None, *, n_points: int = 2000,
                   mirror: bool = True, show_segments: bool = True):
    """Plot the duct's radius profile R(X), i.e. what `Geometry` is modeling.

    This is the port of the *commented-out* subplot(221) at the top of
    MESH.m's plotting block (`plot(X, sqrt(A/pi)); axis equal; title('Geometry')`),
    smoothly resampled across the full duct length rather than only at grid
    points, so segment shape (tapers etc.) is visible even on a coarse mesh.

    mirror=True (default) draws the duct as a filled pipe profile (+R/-R,
    symmetric about the centerline) which reads more like a physical duct
    cross-section. mirror=False draws just the R(X) curve as in the
    original MATLAB comment.

    show_segments draws a dashed vertical line at each `GeometrySegment`
    boundary so you can see where the piecewise definition changes, even
    if neighboring segments happen to have the same radius (e.g. the
    default constant-radius geometry, where the 6 segments are otherwise
    invisible).
    """
    if ax is None:
        ax = plt.gca()

    x = np.linspace(0.0, cfg.L, n_points)
    r = geom.radius(x)

    if mirror:
        ax.fill_between(x, r, -r, color="lightsteelblue", alpha=0.6)
        ax.plot(x, r, color="red", linewidth=2)
        ax.plot(x, -r, color="red", linewidth=2)
        ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
        ax.set_ylabel("R (m)  [mirrored]")
    else:
        ax.plot(x, r, color="red", linewidth=2)
        ax.set_ylabel("R (m)")

    if show_segments:
        boundaries = sorted({seg.x_start for seg in geom.segments} |
                             {seg.x_end for seg in geom.segments})
        for b in boundaries:
            ax.axvline(b, color="gray", linewidth=0.6, linestyle="--", alpha=0.6)

    ax.set_xlabel("X (m)")
    ax.set_title("Geometry")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True)
    return ax


def plot_geometry_from_result(result: MeshResult, ax=None, *, mirror: bool = True):
    """Same as `plot_geometry`, but reusing the already-computed `A`/`X`
    grid-point arrays from a `MeshResult` instead of resampling `Geometry`
    directly (closer to the literal MESH.m comment: `sqrt(A(1:n+2)/pi)` at
    grid points only -- coarser, but exactly what the original would show).
    """
    if ax is None:
        ax = plt.gca()
    n2 = result.n + 2
    x = result.X[1:n2 + 1, 1]
    r = np.sqrt(result.A[1:n2 + 1] / np.pi)

    if mirror:
        ax.fill_between(x, r, -r, color="lightsteelblue", alpha=0.6)
        ax.plot(x, r, color="red", linewidth=2)
        ax.plot(x, -r, color="red", linewidth=2)
        ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
        ax.set_ylabel("R (m)  [mirrored]")
    else:
        ax.plot(x, r, color="red", linewidth=2)
        ax.set_ylabel("R (m)")

    ax.set_xlabel("X (m)")
    ax.set_title("Geometry")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True)
    return ax


def plot_pressure_vs_x(result: MeshResult, cfg: Config, ax=None):
    """subplot(221): P(X) - Pa at several time-fraction snapshots."""
    if ax is None:
        ax = plt.gca()
    n2 = result.n + 2
    for jcol, color, frac in zip(_snapshot_columns(result.m), _SNAPSHOT_COLORS, _SNAPSHOT_FRACS):
        ax.plot(result.X[1:n2 + 1, jcol], result.Pdat[1:n2 + 1, jcol] - cfg.Pa,
                 color=color, linewidth=2, label=f"t={frac:g}·Tcomp")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("P-Pa (Pa)")
    ax.set_title("P(X) for t")
    ax.grid(True)
    return ax


def plot_velocity_vs_x(result: MeshResult, cfg: Config, ax=None):
    """subplot(223): U(X) at several time-fraction snapshots."""
    if ax is None:
        ax = plt.gca()
    n2 = result.n + 2
    for jcol, color, frac in zip(_snapshot_columns(result.m), _SNAPSHOT_COLORS, _SNAPSHOT_FRACS):
        ax.plot(result.X[1:n2 + 1, jcol], result.Udat[1:n2 + 1, jcol],
                 color=color, linewidth=2, label=f"t={frac:g}·Tcomp")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("U (m/s)")
    ax.set_title("U(X) for t")
    ax.grid(True)
    return ax


def plot_density_vs_x(result: MeshResult, cfg: Config, ax=None):
    """subplot(224): R(X) at several time-fraction snapshots."""
    if ax is None:
        ax = plt.gca()
    n2 = result.n + 2
    for jcol, color, frac in zip(_snapshot_columns(result.m), _SNAPSHOT_COLORS, _SNAPSHOT_FRACS):
        ax.plot(result.X[1:n2 + 1, jcol], result.Rdat[1:n2 + 1, jcol],
                 color=color, linewidth=2, label=f"t={frac:g}·Tcomp")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("R (kg/m3)")
    ax.set_title("R(X) for t")
    ax.grid(True)
    return ax


def plot_pressure_vs_t(result: MeshResult, cfg: Config, ax=None, *,
                        probe_index: int = _DEFAULT_PROBE_K,
                        fix_point7_bug: bool = False):
    """subplot(222): P(t) - Pa "realization" at a fixed point.

    By default reproduces MESH.m's subplot(222) exactly: all 7 curves are
    Pdat[probe_index, :] (the original's apparent copy/paste bug -- see
    module docstring). Pass `fix_point7_bug=True` to instead plot 7
    distinct, evenly-spaced probe points along the duct (1-based k
    indices into 1..n+2), which is what the title/legend intent suggests.
    """
    if ax is None:
        ax = plt.gca()
    n2 = result.n + 2
    if not (1 <= probe_index <= n2):
        raise ValueError(f"probe_index must be in 1..{n2}, got {probe_index}")

    if fix_point7_bug:
        k_points = np.unique(np.linspace(1, n2, num=len(_SNAPSHOT_COLORS), dtype=int))
        for k, color in zip(k_points, _SNAPSHOT_COLORS):
            ax.plot(result.T, result.Pdat[k, 1:result.m + 1] - cfg.Pa,
                     color=color, linewidth=2, label=f"X={result.X[k, 1]:.3f} m")
    else:
        for idx, color in enumerate(_SNAPSHOT_COLORS):
            label = f"k={probe_index} (x7, see MESH.m bug note)" if idx == 0 else None
            ax.plot(result.T, result.Pdat[probe_index, 1:result.m + 1] - cfg.Pa,
                     color=color, linewidth=2, label=label)

    ax.set_xlabel("t (s)")
    ax.set_ylabel("P-Pa (Pa)")
    ax.set_title("P(t) for X")
    ax.grid(True)
    return ax


def plot_summary(result: MeshResult, cfg: Config, geom: Geometry | None = None, *,
                  fix_point7_bug: bool = False, probe_index: int = _DEFAULT_PROBE_K,
                  include_geometry: bool = False, figsize=(11, 8)):
    """Reproduce MESH.m's full 2x2 figure (221=P(X), 222=P(t), 223=U(X), 224=R(X)).

    Pass `include_geometry=True` (and a `geom`) to instead lay out a 2x3
    grid with the duct geometry profile as an extra panel -- this isn't
    part of the original MATLAB figure (that plot was commented out there)
    but is handy for sanity-checking what shape is actually being modeled.

    Returns the created (fig, axes) so callers can further tweak/save it.
    """
    if include_geometry:
        if geom is None:
            raise ValueError("include_geometry=True requires a `geom` argument.")
        fig, axes = plt.subplots(2, 3, figsize=(figsize[0] * 1.4, figsize[1]))
        plot_geometry(geom, cfg, ax=axes[0, 2])
        axes[1, 2].axis("off")
        axes = axes[:, :2]
    else:
        fig, axes = plt.subplots(2, 2, figsize=figsize)

    plot_pressure_vs_x(result, cfg, ax=axes[0, 0])
    plot_pressure_vs_t(result, cfg, ax=axes[0, 1], probe_index=probe_index,
                        fix_point7_bug=fix_point7_bug)
    plot_velocity_vs_x(result, cfg, ax=axes[1, 0])
    plot_density_vs_x(result, cfg, ax=axes[1, 1])
    for ax in axes.flat:
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    return fig, axes


def animate_field(result: MeshResult, cfg: Config, field: str = "P", *, ax=None,
                   frame_stride: int = 2, fps: int = 20, ylim=None, color=None,
                   title=None):
    """Animate a single field (P, U, R, or T) along X as it evolves over the run.

    Much clearer than the static snapshot plots for seeing how a wave
    actually propagates/reflects along the duct. `field="P"` (default) is
    shown as P-Pa, matching the rest of this module's static plots; U/R/T
    are shown as-is.

    `frame_stride` selects every Nth time-column (of `result.m`) to keep
    animations quick to render/save; the final column is always included.
    `fps` sets the playback speed both live and when saved via
    `save_animation`.

    Returns a `matplotlib.animation.FuncAnimation`. Call
    `save_animation(anim, "wave.mp4")` (or `.gif`) to write it to disk, or
    display it directly if `ax` was created in a notebook/interactive backend.
    """
    field, dat = _field_data(result, field)
    offset = cfg.Pa if field == "P" else 0.0
    info = _FIELD_INFO[field]
    color = color or info["color"]
    n2 = result.n + 2

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 4))
    else:
        fig = ax.figure

    frame_cols = _frame_columns(result.m, frame_stride)

    line, = ax.plot([], [], color=color, linewidth=2)
    ax.set_xlabel("X (m)")
    ax.set_ylabel(info["label"])
    ax.grid(True)
    ax.set_xlim(0.0, cfg.L)

    if ylim is None:
        window = dat[1:n2 + 1, 1:result.m + 1] - offset
        pad = 0.05 * (window.max() - window.min() + 1e-12)
        ylim = (window.min() - pad, window.max() + pad)
    ax.set_ylim(*ylim)

    time_text = ax.text(0.02, 0.9, "", transform=ax.transAxes)
    ax.set_title(title or f"{field}(X)")

    def update(i):
        jcol = frame_cols[i]
        x = result.X[1:n2 + 1, jcol]
        y = dat[1:n2 + 1, jcol] - offset
        line.set_data(x, y)
        time_text.set_text(f"t = {result.T[jcol - 1] * 1e3:.4f} ms")
        return line, time_text

    anim = animation.FuncAnimation(fig, update, frames=len(frame_cols),
                                    interval=1000.0 / fps, blit=True)
    fig.tight_layout()
    return anim


def animate_summary(result: MeshResult, cfg: Config, *, fields: Sequence[str] = ("P", "U", "R"),
                     frame_stride: int = 2, fps: int = 20, figsize=(9, 8)):
    """Animate several fields (stacked, sharing an X axis and a time readout)
    as waves propagate through the duct over the run -- the animated
    counterpart of `plot_summary`'s P/U/R(X) panels.

    Returns `(fig, anim)`. Save with `save_animation(anim, "summary.mp4")`
    (or `.gif`).
    """
    n2 = result.n + 2
    nrows = len(fields)
    fig, axes = plt.subplots(nrows, 1, figsize=figsize, sharex=True)
    if nrows == 1:
        axes = [axes]

    frame_cols = _frame_columns(result.m, frame_stride)

    plotted = []
    for ax, raw_field in zip(axes, fields):
        field, dat = _field_data(result, raw_field)
        offset = cfg.Pa if field == "P" else 0.0
        info = _FIELD_INFO[field]
        line, = ax.plot([], [], color=info["color"], linewidth=2)
        ax.set_ylabel(info["label"])
        ax.grid(True)
        ax.set_xlim(0.0, cfg.L)
        window = dat[1:n2 + 1, 1:result.m + 1] - offset
        pad = 0.05 * (window.max() - window.min() + 1e-12)
        ax.set_ylim(window.min() - pad, window.max() + pad)
        plotted.append((line, dat, offset))
    axes[-1].set_xlabel("X (m)")

    suptitle = fig.suptitle("")

    def update(i):
        jcol = frame_cols[i]
        x = result.X[1:n2 + 1, jcol]
        artists = []
        for line, dat, offset in plotted:
            y = dat[1:n2 + 1, jcol] - offset
            line.set_data(x, y)
            artists.append(line)
        suptitle.set_text(f"t = {result.T[jcol - 1] * 1e3:.4f} ms")
        artists.append(suptitle)
        return artists

    anim = animation.FuncAnimation(fig, update, frames=len(frame_cols),
                                    interval=1000.0 / fps, blit=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig, anim


def save_animation(anim: animation.FuncAnimation, path: str, *, fps: int = 20, dpi: int = 120):
    """Save a FuncAnimation to disk. Writer is picked from the file extension:
    `.mp4` -> ffmpeg (requires the ffmpeg binary on PATH), `.gif` -> Pillow
    (always available, no external binary needed, but larger files).
    """
    path = str(path)
    if path.endswith(".mp4"):
        writer = animation.FFMpegWriter(fps=fps)
    elif path.endswith(".gif"):
        writer = animation.PillowWriter(fps=fps)
    else:
        raise ValueError("path must end in '.mp4' or '.gif'")
    anim.save(path, writer=writer, dpi=dpi)
