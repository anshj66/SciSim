"""Units, parameters, states, formulas and results."""

import json
import math

import numpy as np
import pytest

from scisim import simulate
from scisim.catalog import SYSTEMS, get_system
from scisim.core.boundary import Absorbing, Dirichlet, Neumann, Periodic, make_bc
from scisim.core.expr import ExpressionError, compile_expression
from scisim.core.parameters import Param, ParameterError, ParameterSet
from scisim.core.results import clean_json
from scisim.core.state import StateSpace, StateVar
from scisim.core.system import check_dimensions
from scisim.core.units import DimensionError, Quantity, parse_unit


# -- units ---------------------------------------------------------------------------------


def test_unit_algebra():
    assert parse_unit("J") == parse_unit("kg*m^2/s^2") == parse_unit("N*m")
    assert parse_unit("V") == parse_unit("J/C")
    assert parse_unit("1").dimensionless and parse_unit("rad").dimensionless


def test_unknown_unit_is_an_error():
    with pytest.raises((ValueError, KeyError)):
        parse_unit("parrot")


def test_quantities_catch_mistakes():
    length, time = Quantity(2.0, parse_unit("m")), Quantity(4.0, parse_unit("s"))
    assert (length / time).dim == parse_unit("m/s")
    assert np.sqrt(length * length).dim == parse_unit("m")
    with pytest.raises(DimensionError):
        length + time
    with pytest.raises(DimensionError):
        np.sin(length)


@pytest.mark.parametrize("sid", SYSTEMS)
def test_every_equation_is_dimensionally_consistent(sid):
    assert all(c.ok for c in check_dimensions(get_system(sid)))


def test_dimension_check_finds_a_wrong_equation():
    from scisim.mechanics.pendulum import SimplePendulum

    class Wrong(SimplePendulum):
        kernel = None

        def rhs(self, t, y):
            theta, omega = y
            return np.array([omega, -self.p.g * np.sin(theta)])  # the length is missing

    assert not all(c.ok for c in check_dimensions(Wrong()))


# -- parameters and states ------------------------------------------------------------------

PARAMS = (
    Param("mass", 1.0, "kg", "Mass", "m", 0.1, 10),
    Param("n", 3, "1", "Count", "", 1, 9, 1),
    Param("kind", "a", "1", "Kind", choices=(("a", "A"), ("b", "B"))),
    Param("on", True, "1", "On"),
)


def test_parameter_defaults_and_values():
    p = ParameterSet.build(PARAMS, {"mass": "2.5", "n": 4})
    assert (p.mass, p.n, p.kind, p.on) == (2.5, 4, "a", True)
    assert isinstance(p.n, int)


@pytest.mark.parametrize(
    "bad",
    [{"mass": 0}, {"mass": 11}, {"mass": float("nan")}, {"mass": "heavy"}, {"kind": "c"}, {"weight": 1}, {"n": 2.5}],
)
def test_parameter_errors(bad):
    with pytest.raises(ParameterError):
        ParameterSet.build(PARAMS, bad)


def test_state_packing():
    space = StateSpace((StateVar("x", 1.0, "m"), StateVar("v", 0.0, "m/s")))
    np.testing.assert_array_equal(space.pack({"v": 2}), [1, 2])
    np.testing.assert_array_equal(space.pack([3, 4]), [3, 4])
    with pytest.raises((ValueError, KeyError)):
        space.pack({"speed": 2})
    with pytest.raises(ValueError):
        space.pack([1, 2, 3])
    with pytest.raises(ValueError):
        space.pack([1, np.inf])


def test_boundary_conditions():
    assert isinstance(make_bc("periodic"), Periodic) and isinstance(make_bc("absorbing"), Absorbing)
    assert isinstance(make_bc(Dirichlet(2.0)), Dirichlet) and make_bc(Neumann(1.0)).value == 1.0
    with pytest.raises(ValueError):
        make_bc("sticky")


# -- user formulas ------------------------------------------------------------------------------


def test_formula_values():
    x = np.linspace(-2, 2, 9)
    np.testing.assert_allclose(compile_expression("0.5*x**2 + 3*exp(-x**2)")(x), 0.5 * x**2 + 3 * np.exp(-(x**2)))
    np.testing.assert_allclose(np.broadcast_to(compile_expression("4")(x), x.shape), 4)


@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').system('ls')",
        "x.__class__",
        "open('a')",
        "lambda: 1",
        "[x for x in (1,2)]",
        "x; x",
        "y + 1",
        "exp",
        "'a'*9",
        "x if x else 1",
        "9**9**9**9",
        "",
        "x +",
    ],
)
def test_formula_rejects_everything_else(text):
    with pytest.raises(ExpressionError):
        compile_expression(text)(np.array([1.0, 2.0]))


# -- simulation and results ------------------------------------------------------------------------


def test_simulation_is_reproducible():
    a, b = (simulate(get_system("lorenz"), t_end=5.0, error="none") for _ in range(2))
    np.testing.assert_array_equal(a.y, b.y)


def test_export_round_trip(tmp_path):
    r = simulate(get_system("kepler"), {"x": 0.5, "vy": 10.0}, t_end=1.0, solver="yoshida4", dt=0.001, samples=50)
    csv = np.genfromtxt(r.export(tmp_path / "a.csv"), delimiter=",", names=True)
    np.testing.assert_allclose(np.asarray(csv[csv.dtype.names[1]]), r.y[0], rtol=1e-15)
    z = np.load(r.export(tmp_path / "a.npz"), allow_pickle=False)
    np.testing.assert_array_equal(z["y"], r.y)
    data = json.loads(r.export(tmp_path / "a.json").read_text(encoding="utf-8"))
    assert (data["system"], data["solver"], data["status"]) == ("kepler", "yoshida4", "completed")
    np.testing.assert_array_equal(np.array(data["y"]), r.y)
    with pytest.raises(ValueError):
        r.export(tmp_path / "a.xlsx")


def test_one_blas_thread_is_restored():
    from scisim.core.threads import blas_threads, one_blas_thread

    before = blas_threads()
    with one_blas_thread():
        assert set(blas_threads()) <= {1}
        with one_blas_thread():
            pass
        assert set(blas_threads()) <= {1}  # the outer block still holds
    assert blas_threads() == before
    with pytest.raises(RuntimeError), one_blas_thread():
        raise RuntimeError
    assert blas_threads() == before


def test_json_has_no_nan():
    text = json.dumps(
        clean_json({"a": np.nan, "b": np.array([1.0, np.inf]), "c": np.int64(3), "d": (1, 2)}), allow_nan=False
    )
    assert json.loads(text) == {"a": None, "b": [1.0, None], "c": 3, "d": [1, 2]}


def test_error_estimates_bound_the_true_error():
    s = get_system("simple-pendulum")
    y0 = {"theta": 1.2, "omega": 0.0}
    common = dict(t_end=10.0, solver="rk4", dt=0.05)
    exact = simulate(s, y0, error="exact", **common).error.maximum
    for kind in ("reference", "richardson"):
        assert simulate(s, y0, error=kind, **common).error.maximum == pytest.approx(exact, rel=0.15)


def test_divergence_is_reported_not_hidden():
    r = simulate(get_system("lorenz"), t_end=10.0, solver="euler", dt=0.2, error="none")
    assert not r.ok and "diverged" in r.status
    assert np.isfinite(r.y).all()


def test_plunge_stops_at_the_horizon():
    s = get_system("schwarzschild-orbit")
    p = s.presets["Plunge"]
    s = get_system("schwarzschild-orbit", **p["params"])
    r = simulate(s, p.get("state"), t_end=p.get("t_end"), error="none")
    assert r.status.startswith("stopped") and r.y[0, -1] == pytest.approx(2, abs=0.05)


@pytest.mark.parametrize(
    "bad", [{"t_end": -1}, {"dt": 0}, {"solver": "magic"}, {"rtol": -1, "solver": "rk45"}, {"dt": 1e-9, "t_end": 1e3}]
)
def test_bad_run_settings(bad):
    with pytest.raises(ValueError):
        simulate(get_system("kepler"), max_steps=100_000, **bad)


def test_every_preset_starts():
    for sid, cls in SYSTEMS.items():
        for name, p in cls().presets.items():
            s = get_system(sid, **p.get("params", {}))
            dt = p.get("dt", s.default_dt)
            r = simulate(s, p.get("state"), t_end=20 * dt, dt=dt, solver=p.get("solver"), error="none")
            assert r.y.shape[1] > 1 and np.isfinite(r.y).all(), (sid, name)


def test_documentation_is_complete():
    for sid, cls in SYSTEMS.items():
        s = cls()
        for text in ("title", "summary", "equations", "derivation", "assumptions", "limits", "regime"):
            assert getattr(s, text), (sid, text)
        assert all(math.isfinite(v.default) for v in s.space)
