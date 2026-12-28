"""The research studies run end to end and write what they measured."""

import json
import re

import numpy as np
import pytest

from scisim.research import STUDIES, common, get_study


@pytest.mark.slow
@pytest.mark.parametrize("name", STUDIES)
def test_quick_study(name, tmp_path):
    study = get_study(name)
    results = study.run("quick")
    common.save_results(results, tmp_path)
    results = common.load_results(tmp_path)
    study.figures(results, tmp_path)
    page = study.report(results, tmp_path)
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert page.is_file() and "nan" not in re.findall(r"\bnan\b", text)
    for image in re.findall(r"\((\w+\.png)\)", text):
        assert (tmp_path / image).stat().st_size > 5000
    # the saved record names the settings that the report is based on
    info = json.loads((tmp_path / "data.json").read_text(encoding="utf-8"))["provenance"]
    assert (info["study"], info["mode"]) == (name, "quick")
    assert info["config"] == study.CONFIG["quick"] and info["config_id"] == common.fingerprint(study.CONFIG["quick"])
    assert info["config_id"] in text and info["environment"]["numpy"] == np.__version__


def test_power_law_fit():
    x = np.logspace(0, 3, 30)
    exponent, error = common.fit_power_law(x, 2 * x**1.5)
    assert exponent == pytest.approx(1.5, abs=1e-6) and error < 1e-6
    noisy = 2 * x**1.5 * np.exp(np.random.default_rng(0).normal(0, 0.1, x.size))
    exponent, error = common.fit_power_law(x, noisy)
    assert abs(exponent - 1.5) < 4 * error and 0.001 < error < 0.05


def test_fingerprint_depends_on_the_configuration():
    assert common.fingerprint({"a": 1}) == common.fingerprint({"a": 1}) != common.fingerprint({"a": 2})


def test_growth_law_of_an_energy_error():
    """The exponent describes the error before the energy is lost, not the collapse that follows."""
    from scisim.research.study_a import LOST, growth

    t = np.linspace(0, 1000, 20001)
    wobble = 1 + 0.2 * np.sin(7 * t)
    steady = growth(t, 1e-6 * t * wobble, 1.0)
    assert steady["exponent"] == pytest.approx(1, abs=0.05) and steady["lost_at"] is None
    assert growth(t, 1e-3 * wobble, 1.0)["exponent"] == pytest.approx(0, abs=0.01)
    collapse = np.where(t < 500, 1e-4 * t, 50.0)
    r = growth(t, collapse, 1.0)
    assert r["exponent"] == pytest.approx(1, abs=0.05) and r["lost_at"] == 500 and r["failed_at"] is None
    broken = np.where(t < 3, 0.05 * t, np.nan)
    r = growth(t, broken, 1.0)
    assert r["failed_at"] == pytest.approx(3) and r["lost_at"] == pytest.approx(LOST / 0.05, abs=0.06)
    assert np.isnan(r["exponent"]) and len(r["envelope"]) > 0
