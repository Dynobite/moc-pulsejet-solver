"""
Flow-path geometry (port of AREA.m).

The original AREA.m hard-codes a piecewise-constant radius profile via
if/elseif on x. Here that becomes a list of `GeometrySegment`s, each with
its own radius function of x. This is fully vectorized (numpy) and is the
natural place to plug in a parametrized exhaust-pipe shape for an
optimizer: just change the `radius_fn` of one or more segments (or swap
out the whole segment list) and call `Geometry.area(x)`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

RadiusFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class GeometrySegment:
    x_start: float
    x_end: float
    radius_fn: RadiusFn  # vectorized: array in -> array out


class Geometry:
    """Piecewise flow-path geometry, x in meters, radius in meters."""

    def __init__(self, segments: Sequence[GeometrySegment]):
        if not segments:
            raise ValueError("Geometry needs at least one segment.")
        self.segments = list(segments)

    def radius(self, x):
        x_arr = np.atleast_1d(np.asarray(x, dtype=float))
        r = np.full_like(x_arr, np.nan)
        for seg in self.segments:
            mask = (x_arr >= seg.x_start) & (x_arr <= seg.x_end)
            if np.any(mask):
                r[mask] = seg.radius_fn(x_arr[mask])
        if np.any(np.isnan(r)):
            bad = x_arr[np.isnan(r)]
            raise ValueError(f"x outside all geometry segments: {bad}")
        return r if r.shape != (1,) else r[0]

    def area(self, x):
        r = self.radius(x)
        return np.pi * r ** 2


def _const(radius: float) -> RadiusFn:
    return lambda x: np.full_like(x, radius)


def default_geometry() -> Geometry:
    """
    Reproduces the geometry currently active in AREA.m: a constant
    radius of 0.0255 m over the whole 0..0.843 m channel, split into
    the same 6 segments as the original (their commented-out alternative
    radius profiles are preserved below as a starting point if you want
    to reintroduce a tapered exhaust shape).
    """
    R = 0.0255
    segs = [
        GeometrySegment(0.00, 0.110, _const(R)),   # segment 1
        GeometrySegment(0.110, 0.117, _const(R)),  # segment 2 (was a taper)
        GeometrySegment(0.117, 0.180, _const(R)),  # segment 3
        GeometrySegment(0.180, 0.230, _const(R)),  # segment 4 (was a taper)
        GeometrySegment(0.230, 0.450, _const(R)),  # segment 5
        GeometrySegment(0.450, 0.843, _const(R)),  # segment 6 (was a taper)
    ]
    return Geometry(segs)


def linear_taper(x_start: float, x_end: float, r_start: float, r_end: float) -> RadiusFn:
    """Convenience helper for exhaust-pipe shape optimization: a linear
    radius taper between two endpoints, for use as a segment's radius_fn."""
    slope = (r_end - r_start) / (x_end - x_start)

    def fn(x):
        return r_start + slope * (x - x_start)

    return fn
