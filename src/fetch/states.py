"""Download the H2b state-panel inputs: the NY Fed annual state workbook and, for every state,
BEA per capita personal income and per capita consumer spending from FRED (annual).

Files go to data/raw/states/ (FRED series under data/raw/states/fred/), and the manifest gets a
"states" section with dates, spans and hashes.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from src.config import PATHS, sources
from src.fetch import fred
from src.fetch.nyfed import get_bytes


def expected_freq(kind: str) -> str:
    return sources()["states"]["fred_templates"][kind].get("freq", "A")


def series_ids() -> dict[str, list[str]]:
    cfg = sources()["states"]
    return {kind: [t["id"].format(st=st) for st in cfg["codes"]] for kind, t in cfg["fred_templates"].items()}


def run(key: str, only: list[str] | None = None) -> int:
    cfg = sources()["states"]
    out = PATHS["raw"] / "states"
    out.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    records, problems = {}, []

    content = None if only else get_bytes(cfg["nyfed_annual"]["file_url"])
    if only:
        pass
    elif content is None:
        problems.append("NY Fed annual state workbook: download failed")
    else:
        path = out / "area_report_by_year.xlsx"
        path.write_bytes(content)
        records["nyfed_annual"] = {"file": path.name, "url": cfg["nyfed_annual"]["file_url"],
                                   "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
        print(f"NY Fed annual state workbook: {len(content):,} bytes")

    for kind, ids in series_ids().items():
        if only and kind not in only:
            continue
        spans = []
        for sid in ids:
            try:
                df, meta = fred.fetch_series(sid, key)
            except fred.FredError as err:
                problems.append(f"{sid}: {err}")
                continue
            if meta.get("frequency_short") != expected_freq(kind) or df.empty:
                problems.append(f"{sid}: expected frequency {expected_freq(kind)}, got {meta.get('frequency_short')} with {len(df)} rows")
            digest = fred.write_series(sid, df, out / "fred")
            records[sid] = {"first_obs": df["date"].iloc[0] if len(df) else None,
                            "last_obs": df["date"].iloc[-1] if len(df) else None, "n_obs": len(df), "sha256": digest}
            spans.append((records[sid]["first_obs"], records[sid]["last_obs"]))
        firsts = sorted({s[0] for s in spans}); lasts = sorted({s[1] for s in spans})
        print(f"FRED {kind}: {len(spans)} of {len(ids)} series; first obs {firsts}; last obs {lasts}")

    fred.update_manifest(PATHS["manifest"], "states", records, retrieved_at)
    for p in problems:
        print("PROBLEM:", p)
    return len(problems)
