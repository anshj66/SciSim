"""Every check of the validation registry is also a test."""

import pytest

from scisim.catalog import SYSTEMS
from scisim.validation import registry

registry._load()
CHECKS = list(registry.CHECKS.values())


@pytest.mark.parametrize("item", [pytest.param(c, id=c.id, marks=pytest.mark.slow if c.slow else ()) for c in CHECKS])
def test_check(item):
    out = registry.run_check(item)
    assert out.passed, (
        f"{out.model}: {out.statement}: error {out.error:.3g}, allowed {out.tolerance:.3g}. {out.message}"
    )


def test_a_failing_check_is_reported(tmp_path):
    make = lambda name, f: registry.Check(name, "engine", "Example", "analytic", name, 1e-3, False, f)  # noqa: E731
    outcomes = [
        registry.run_check(c)
        for c in (
            make("wrong", lambda: (1.0, 2.0)),
            make("crash", lambda: 1 / 0),
            make("nan", lambda: (float("nan"), 1.0)),
        )
    ]
    assert not any(o.passed for o in outcomes) and "ZeroDivisionError" in outcomes[1].message
    text = registry.write_report(outcomes, tmp_path / "v.md").read_text(encoding="utf-8")
    assert "0 of 3 checks passed" in text and "FAIL" in text


def test_unknown_lab_is_an_error():
    with pytest.raises(ValueError):
        registry.run_checks("nothing")


def test_every_model_is_covered():
    """Units, a limiting case and something to reproduce for every model; conservation laws where it has any."""
    kinds = {}
    for c in CHECKS:
        kinds.setdefault(c.model, set()).add(c.kind)
    for sid, cls in SYSTEMS.items():
        system = cls()
        have = kinds[system.title]
        assert {"dimensions", "limit"} <= have, sid
        assert have & {"analytic", "published", "cross-check"}, sid
        assert "conservation" in have or not system.invariants(), sid
    for c in CHECKS:
        if c.lab in ("electromagnetism", "quantum", "relativity"):
            assert "dimensions" in kinds[c.model], c.model
            assert kinds[c.model] & {"analytic", "published", "cross-check"}, c.model


def test_kinds_of_evidence_per_lab():
    """Every lab has analytic or published references, conservation or structure, and limiting cases or convergence."""
    for lab in registry.LABS[1:]:
        kinds = {c.kind for c in CHECKS if c.lab == lab}
        assert kinds & {"analytic", "published"} and kinds & {"conservation", "cross-check", "limit", "convergence"}, (
            lab
        )


def test_reference_documents_are_current():
    """docs/MODELS.md and docs/SOLVERS.md equal fresh output of ``python -m scisim docs``."""
    from pathlib import Path

    from scisim.reference import models_markdown, solvers_markdown

    docs = Path(__file__).resolve().parents[1] / "docs"
    if not (docs / "MODELS.md").is_file():
        pytest.skip("only the installed package is present")
    assert (docs / "MODELS.md").read_text(encoding="utf-8") == models_markdown()
    assert (docs / "SOLVERS.md").read_text(encoding="utf-8") == solvers_markdown()


def test_reference_covers_every_check():
    from scisim.reference import CHECKED_BY

    named = {m for models in CHECKED_BY.values() for m in models}
    assert named <= {c.model for c in CHECKS} | set()
    missing = {c.model for c in CHECKS if c.lab != "numerics"} - named - {"All models"}
    assert not missing
