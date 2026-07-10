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
from moc.friction import churchill_factor, reynolds_number, quasi_steady_source


@pytest.fixture(scope="module")
def default_result():
    """Run once per test session — ~15-25s on pure Python."""
    return simulate(Config(), default_geometry())


# ── Baseline smoke tests (frictionless, adiabatic) ───────────────────────────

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
    assert p.min() > cfg.Pa * 0.9, "Pressure dropped >10% below atmospheric"
    assert p.max() < cfg.Pa * 1.1, "Pressure rose >10% above atmospheric"


def test_density_positive(default_result):
    r = default_result
    n2 = r.n + 2
    assert (r.Rdat[1:n2 + 1, 1:r.m + 1] > 0).all(), "Non-positive density found"


# ── Churchill friction factor unit tests ──────────────────────────────────────

def test_churchill_laminar():
    """f = 64/Re in laminar regime (Re < 2100)."""
    Re = 500.0
    f = churchill_factor(Re, 1e-5, 0.1)
    assert abs(f - 64.0 / Re) < 0.01, f"Laminar friction factor wrong: {f}"


def test_churchill_turbulent_range():
    """Turbulent f should be in Moody-diagram range for typical gas pipe."""
    Re = 1e5
    f = churchill_factor(Re, 5e-5, 0.051)  # commercial steel, 51mm pipe
    assert 0.015 < f < 0.030, f"Turbulent f out of expected range: {f:.4f}"


def test_churchill_zero_flow():
    """Zero Reynolds number returns f=0 without error."""
    assert churchill_factor(0.0, 5e-5, 0.051) == 0.0


def test_quasi_steady_signs():
    """C+ gets negative friction correction, C- gets positive — both same magnitude."""
    dTP, dTM = quasi_steady_source(U=5.0, R=1.2, a=340.0, f=0.02, D=0.1, dt=1e-4)
    assert dTP < 0, "C+ friction correction should be negative (damping)"
    assert dTM > 0, "C- friction correction should be positive (damping)"
    assert abs(dTP + dTM) < 1e-12, "C+ and C- corrections must be equal and opposite"


# ── Physics model integration tests ──────────────────────────────────────────

def test_friction_model_runs():
    """quasi_steady friction model runs without error and produces valid output."""
    cfg = Config(friction_model="quasi_steady", Uini=5.0)
    result = simulate(cfg, default_geometry())
    n2 = result.n + 2
    p = result.Pdat[1:n2 + 1, 1:result.m + 1]
    assert not np.isnan(p).any() and not np.isinf(p).any()


def test_brunone_model_runs():
    """Brunone IAB friction model runs without error and produces valid output."""
    cfg = Config(friction_model="brunone", Uini=5.0)
    result = simulate(cfg, default_geometry())
    n2 = result.n + 2
    p = result.Pdat[1:n2 + 1, 1:result.m + 1]
    assert not np.isnan(p).any() and not np.isinf(p).any()


def test_newtonian_heat_runs():
    """Newtonian cooling heat model runs without error and produces valid output."""
    cfg = Config(heat_model="newtonian")
    result = simulate(cfg, default_geometry())
    n2 = result.n + 2
    p = result.Pdat[1:n2 + 1, 1:result.m + 1]
    assert not np.isnan(p).any() and not np.isinf(p).any()


def test_friction_changes_output_at_realistic_velocity():
    """Friction must produce a measurable pressure difference at pipeline velocities."""
    geom = default_geometry()
    r_base = simulate(Config(Uini=5.0), geom)
    r_fric = simulate(Config(Uini=5.0, friction_model="quasi_steady"), geom)
    n2 = r_base.n + 2
    diff = np.abs(r_base.Pdat[1:n2 + 1, 1:r_base.m + 1]
                  - r_fric.Pdat[1:n2 + 1, 1:r_fric.m + 1]).max()
    assert diff > 1e-4, f"Expected measurable friction effect, got max diff={diff}"


def test_config_invalid_friction_model():
    """Config rejects unknown friction model names."""
    with pytest.raises(ValueError, match="friction_model"):
        Config(friction_model="darcy_weisbach_typo")


def test_config_invalid_heat_model():
    """Config rejects unknown heat model names."""
    with pytest.raises(ValueError, match="heat_model"):
        Config(heat_model="isothermic")  # common typo

