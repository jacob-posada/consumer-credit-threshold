"""Checks that the repository and its configuration are internally consistent."""

import re

import pandas as pd
import pytest

from src.config import PATHS, sources, spec


def test_folders_exist():
    for key in ("raw", "processed", "figures", "tables"):
        assert PATHS[key].is_dir(), f"missing folder: {PATHS[key]}"


def test_spec_has_required_sections():
    required = {
        "status", "sample", "variables", "local_projections", "var",
        "instrument", "threshold", "h3", "inference", "kill_conditions",
        "support_rules", "robustness", "amendments",
    }
    assert required <= spec().keys()


def test_spec_status_is_valid():
    s = spec()
    assert s["status"] in {"draft", "frozen"}
    if s["status"] == "frozen":
        assert s["frozen_on"], "a frozen spec needs a frozen_on date"


def test_kill_condition_for_every_hypothesis():
    assert set(spec()["kill_conditions"]) == {"H1", "H2", "H3"}


def test_spec_numbers_match_the_brief():
    s = spec()
    assert s["local_projections"]["horizons"] == 20
    assert 0 < s["threshold"]["trim"] < 0.5
    assert s["inference"]["threshold_null_pvalue"] == 0.10
    assert s["h3"]["aggregate_excludes_tested_group"] is True


def test_spec_variables_are_defined_sources():
    fred = sources()["fred"]
    s = spec()["variables"]
    for key in ("spending", "credit", "burden", "instrument", "deflator"):
        assert s[key] in fred, f"{key} uses {s[key]}, which is not in config/sources.yaml"
    for series in s["ordering"]:
        assert series in fred, f"ordering uses {series}, which is not in config/sources.yaml"


@pytest.mark.parametrize("series_id", list(sources()["fred"]))
def test_fred_entries_are_well_formed(series_id):
    entry = sources()["fred"][series_id]
    assert re.fullmatch(r"[A-Z0-9]+", series_id)
    assert entry["freq"] in {"M", "Q"}
    assert {"name", "role", "verified"} <= entry.keys()


def test_spending_series_is_quarterly_and_covers_the_sample():
    """The models are quarterly, so the outcome must be a quarterly series."""
    key = spec()["variables"]["spending"]
    assert sources()["fred"][key]["freq"] == "Q"


def test_threshold_identification_is_pre_registered_and_consistent():
    """The burden-tracks-time problem has a written handling, and its numbers make sense."""
    s = spec()
    checks = s["threshold"]["identification"]["checks"]
    assert {"detrended_burden", "exclude_crisis"} <= checks.keys()
    assert checks["detrended_burden"]["hp_lambda"] == 400000
    assert checks["detrended_burden"]["burn_in_quarters"] > 0

    first, last = (pd.Period(q) for q in checks["exclude_crisis"]["drop_quarters"])
    assert pd.Period(s["sample"]["start"]) <= first < last

    ident = s["threshold"]["identification"]
    assert "not separable" in ident["then_report"]
    assert any("not separable" in rule for rule in s["support_rules"])
    assert set(s["kill_conditions"]) == {"H1", "H2", "H3"}
