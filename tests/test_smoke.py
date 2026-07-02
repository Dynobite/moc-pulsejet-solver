"""
Smoke tests — fast CI checks that catch regressions without being
a full physical validation suite (see WALKTHROUGH.md §11 for the
validation gap this leaves and why it's documented honestly).
"""
import numpy as np
import pytest

from moc.config import Config
from moc.geometry import default_geometry
from moc.mesh import simulate


@pytest.fixture(scope="module")
def default_result():
    """Run once per test session — ~15-25s on pure Python."""
    return simulate(Config(), default_geometry())


def test_no_nan(default_result):
    r = default_result
    n2 = r.n + 2
    assert not np.isnan(r.Pdat[1:n2 + 1, 1:r.m + 1]).any(), "NaN in Pdat"
    assert not np.isnan(r.Udat[1:n2 + 1, 1:r.m + 1]).any(), "NaN in Udat"
    assert not np.isnan(r.Rdat[1:n2 + 1, 1:r.m + 1]).any(), "NaN in Rdat"


def test_no_inf(default_result):
    r = default_result
    n2 = r.n + 2
    assert not np.isinf(r.Pdat[1:n2 + 1, 1:r.m + 1]).any(), "Inf in Pdat"
    assert not np.isinf(r.Udat[1:n2 + 1, 1:r.m + 1]).any(), "Inf in Udat"
    assert not np.isinf(r.Rdat[1:n2 + 1, 1:r.m + 1]).any(), "Inf in Rdat"


def test_grid_size(default_result):
    cfg = Config()
    r = default_result
    expected_n = int(round(cfg.L / cfg.dX + 1))
    expected_m = int(round(cfg.Tcomp / cfg.dt + 1))
    assert r.n == expected_n, f"Expected n={expected_n}, got {r.n}"
    assert r.m == expected_m, f"Expected m={expected_m}, got {r.m}"


def test_pressure_near_atmospheric(default_result):
    """For the default short run, pressure perturbations are small."""
    cfg = Config()
    r = default_result
    n2 = r.n + 2
    p = r.Pdat[1:n2 + 1, 1:r.m + 1]
    # Should stay within 10% of atmospheric for this short frictionless run
    assert p.min() > cfg.Pa * 0.9, "Pressure dropped >10% below atmospheric"
    assert p.max() < cfg.Pa * 1.1, "Pressure rose >10% above atmospheric"


def test_density_positive(default_result):
    r = default_result
    n2 = r.n + 2
    assert (r.Rdat[1:n2 + 1, 1:r.m + 1] > 0).all(), "Non-positive density found"
