"""Tests for the FRED fetcher. No network: FRED responses are faked."""

import json
from datetime import datetime, timezone

import pandas as pd
import pytest
import requests

from src.fetch import fred

KEY = "k" * 32
NOW = datetime(2026, 11, 22, tzinfo=timezone.utc)


def fake_get(meta_overrides=None, observations=None):
    """Build a replacement for fred._get that returns canned FRED responses."""
    meta = {
        "id": "X", "title": "Test series", "frequency_short": "Q",
        "units_short": "Percent", "seasonal_adjustment_short": "SA",
        "last_updated": "2026-10-01 08:00:00-05",
    }
    meta.update(meta_overrides or {})
    obs = observations or [
        {"date": "2025-01-01", "value": "9.8"},
        {"date": "2025-04-01", "value": "."},
        {"date": "2025-07-01", "value": "9.9"},
    ]

    def _get(endpoint, key, **params):
        if endpoint == "series":
            return {"seriess": [meta]}
        return {"observations": obs}

    return _get


def test_missing_values_are_dropped_not_zeroed(monkeypatch):
    monkeypatch.setattr(fred, "_get", fake_get())
    df, _ = fred.fetch_series("X", KEY)
    assert list(df["date"]) == ["2025-01-01", "2025-07-01"]
    assert list(df["value"]) == [9.8, 9.9]


def test_unknown_series_raises(monkeypatch):
    monkeypatch.setattr(fred, "_get", lambda *a, **k: {"seriess": []})
    with pytest.raises(fred.FredError, match="not found"):
        fred.fetch_series("NOPE", KEY)


def test_api_key_never_appears_in_errors(monkeypatch):
    def boom(url, params=None, timeout=None):
        raise requests.ConnectionError(f"failed for {url}?api_key={params['api_key']}")

    monkeypatch.setattr(requests, "get", boom)
    with pytest.raises(fred.FredError) as err:
        fred.fetch_series("X", KEY)
    assert KEY not in str(err.value)
    assert err.value.__cause__ is None and err.value.__suppress_context__


def test_check_passes_clean_series(monkeypatch):
    monkeypatch.setattr(fred, "_get", fake_get())
    df, meta = fred.fetch_series("X", KEY)
    assert fred.check_series("X", {"freq": "Q"}, df, meta, today=NOW) == []


def test_check_flags_wrong_frequency(monkeypatch):
    monkeypatch.setattr(fred, "_get", fake_get())
    df, meta = fred.fetch_series("X", KEY)
    problems = fred.check_series("X", {"freq": "M"}, df, meta, today=NOW)
    assert any("frequency" in p for p in problems)


def test_check_flags_discontinued_series(monkeypatch):
    old = [{"date": "2019-01-01", "value": "1.0"}]
    monkeypatch.setattr(fred, "_get", fake_get(observations=old))
    df, meta = fred.fetch_series("X", KEY)
    problems = fred.check_series("X", {"freq": "Q"}, df, meta, today=NOW)
    assert any("discontinued" in p for p in problems)


def test_check_flags_empty_series():
    empty = pd.DataFrame(columns=["date", "value"])
    assert fred.check_series("X", {"freq": "Q"}, empty, {}, today=NOW) == ["no observations returned"]


def test_write_series_hash_matches_file(tmp_path):
    df = pd.DataFrame({"date": ["2025-01-01"], "value": [1.5]})
    digest = fred.write_series("X", df, tmp_path)
    import hashlib

    assert digest == hashlib.sha256((tmp_path / "X.csv").read_bytes()).hexdigest()


def test_manifest_merges_sections(tmp_path):
    path = tmp_path / "MANIFEST.json"
    fred.update_manifest(path, "nyfed", {"a": 1}, "2026-11-01T00:00:00+00:00")
    fred.update_manifest(path, "fred", {"X": {"n_obs": 2}}, "2026-11-22T00:00:00+00:00")
    data = json.loads(path.read_text())
    assert data["nyfed"] == {"a": 1}
    assert data["fred"]["X"]["n_obs"] == 2
    assert set(data["retrieved_at"]) == {"nyfed", "fred"}


def test_mark_verified_edits_only_named_lines_and_keeps_comments(tmp_path):
    path = tmp_path / "sources.yaml"
    path.write_text(
        "# keep this comment\n"
        "fred:\n"
        "  AAA:  {name: One, freq: M, role: outcome, verified: false}\n"
        "  AAAB: {name: Two, freq: Q, role: control, verified: false}\n"
    )
    changed = fred.mark_verified(path, ["AAA"])
    text = path.read_text()
    assert changed == ["AAA"]
    assert "# keep this comment" in text
    assert "AAA:  {name: One, freq: M, role: outcome, verified: true}" in text
    assert "AAAB: {name: Two, freq: Q, role: control, verified: false}" in text
