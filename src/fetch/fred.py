"""Download FRED series, check them against config/sources.yaml, and stamp the vintage.

Each series is saved as data/raw/fred/<ID>.csv (columns: date, value) exactly as FRED
returns it. Nothing is transformed here; cleaning is step 5. What gets recorded in
data/raw/MANIFEST.json is what makes a rerun auditable: when the data was pulled,
which observations it covers, and a hash of each file.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.config import PATHS, sources

API = "https://api.stlouisfed.org/fred"
MAX_STALE_DAYS = 550  # a series whose last observation is older than this is flagged


class FredError(RuntimeError):
    """A FRED request failed. The message never contains the API key."""


def _redact(text: str, key: str) -> str:
    return text.replace(key, "***") if key else text


def _get(endpoint: str, key: str, **params) -> dict:
    """One FRED API call. Errors are re-raised without the URL, which contains the key."""
    try:
        resp = requests.get(
            f"{API}/{endpoint}",
            params={**params, "api_key": key, "file_type": "json"},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as err:
        what = f"{endpoint} {params.get('series_id', '')}".strip()
        raise FredError(f"{what}: {_redact(str(err), key)}") from None


def fetch_series(series_id: str, key: str) -> tuple[pd.DataFrame, dict]:
    """Return (observations, metadata) for one series.

    FRED marks missing values with ".", which are dropped here rather than turned
    into zeros.
    """
    meta_json = _get("series", key, series_id=series_id)
    if not meta_json.get("seriess"):
        raise FredError(f"series {series_id}: not found on FRED")
    meta = meta_json["seriess"][0]

    obs_json = _get("series/observations", key, series_id=series_id)
    df = pd.DataFrame(obs_json.get("observations", []), columns=["date", "value"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"]).reset_index(drop=True)
    return df, meta


def check_series(
    series_id: str, entry: dict, df: pd.DataFrame, meta: dict, today: datetime | None = None
) -> list[str]:
    """Problems that stop a series from being marked verified (empty list means it is fine)."""
    today = today or datetime.now(timezone.utc)
    problems = []

    if df.empty:
        return ["no observations returned"]

    if meta.get("frequency_short") != entry["freq"]:
        problems.append(
            f"frequency is {meta.get('frequency_short')} on FRED but {entry['freq']} in sources.yaml"
        )

    last = datetime.strptime(df["date"].iloc[-1], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    if (today - last).days > MAX_STALE_DAYS:
        problems.append(f"last observation is {df['date'].iloc[-1]}; series may be discontinued")

    if df["date"].duplicated().any():
        problems.append("duplicate dates")

    return problems


def write_series(series_id: str, df: pd.DataFrame, directory: Path) -> str:
    """Save one series and return the SHA-256 of the file."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{series_id}.csv"
    df.to_csv(path, index=False)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def update_manifest(path: Path, section: str, records: dict, retrieved_at: str) -> dict:
    """Merge one section (e.g. "fred") into the manifest, keeping any other sections."""
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest.setdefault(section, {}).update(records)
    manifest.setdefault("retrieved_at", {})[section] = retrieved_at
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def mark_verified(path: Path, series_ids: list[str]) -> list[str]:
    """Flip `verified: false` to `verified: true` in sources.yaml, one line per series.

    A text edit rather than a YAML rewrite, so the comments in the file survive.
    Returns the IDs that were actually changed.
    """
    text = path.read_text()
    changed = []
    for sid in series_ids:
        pattern = re.compile(rf"^(\s+{re.escape(sid)}:\s*\{{[^\n]*?verified:\s*)false(\s*\}})", re.M)
        text, n = pattern.subn(r"\1true\2", text)
        if n:
            changed.append(sid)
    path.write_text(text)
    return changed


def run(key: str, only: list[str] | None = None, update_sources: bool = False) -> int:
    """Fetch every FRED series in sources.yaml. Returns the number with problems."""
    fred = sources()["fred"]
    ids = only or list(fred)
    unknown = [s for s in ids if s not in fred]
    if unknown:
        raise SystemExit(f"Not in config/sources.yaml: {', '.join(unknown)}")

    directory = PATHS["raw"] / "fred"
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    records, clean, flagged = {}, [], []

    print(f"{'series':<15}{'freq':<6}{'first':<12}{'last':<12}{'n':>6}  status")
    for sid in ids:
        try:
            df, meta = fetch_series(sid, key)
        except FredError as err:
            print(f"{sid:<15}{'':<6}{'':<12}{'':<12}{'':>6}  ERROR {err}")
            flagged.append(sid)
            continue

        problems = check_series(sid, fred[sid], df, meta)
        records[sid] = {
            "title": meta.get("title"),
            "frequency": meta.get("frequency_short"),
            "units": meta.get("units_short"),
            "seasonal_adjustment": meta.get("seasonal_adjustment_short"),
            "fred_last_updated": meta.get("last_updated"),
            "first_obs": df["date"].iloc[0] if len(df) else None,
            "last_obs": df["date"].iloc[-1] if len(df) else None,
            "n_obs": int(len(df)),
            "sha256": write_series(sid, df, directory) if len(df) else None,
            "problems": problems,
        }
        status = "ok" if not problems else "CHECK: " + "; ".join(problems)
        print(
            f"{sid:<15}{meta.get('frequency_short', ''):<6}"
            f"{records[sid]['first_obs'] or '':<12}{records[sid]['last_obs'] or '':<12}"
            f"{len(df):>6}  {status}"
        )
        (flagged if problems else clean).append(sid)

    update_manifest(PATHS["manifest"], "fred", records, retrieved_at)
    print(f"\nManifest updated: {PATHS['manifest']}")

    if update_sources and clean:
        changed = mark_verified(PATHS["sources"], clean)
        print(f"Marked verified in sources.yaml: {', '.join(changed) or 'none changed'}")
    if flagged:
        print(f"Needs attention ({len(flagged)}): {', '.join(flagged)}")
    return len(flagged)
