"""Download the NY Fed files: the quarterly report workbook and the income-quartile file.

Both are Excel workbooks saved untouched under data/raw/nyfed/. Which tab holds which
table is not assumed here; the workbooks are inspected first (see `inspect_workbook`)
and the cleaning step reads what the inspection found.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.config import PATHS, sources
from src.fetch.fred import update_manifest

# NY Fed and WordPress hosts sometimes refuse the default python-requests agent.
HEADERS = {"User-Agent": "Mozilla/5.0 (research script; consumer-credit-threshold)"}
XLSX_MAGIC = b"PK"  # an .xlsx file is a zip archive; an HTML error page is not


def candidate_quarters(today: datetime, n: int = 4) -> list[tuple[int, int]]:
    """The current quarter and the n-1 before it, newest first, as (year, quarter)."""
    year, quarter = today.year, (today.month - 1) // 3 + 1
    out = []
    for _ in range(n):
        out.append((year, quarter))
        quarter -= 1
        if quarter == 0:
            year, quarter = year - 1, 4
    return out


def get_bytes(url: str) -> bytes | None:
    """The file at url, or None if it does not exist or is not a workbook."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=120)
    except requests.RequestException as err:
        raise RuntimeError(f"{url}: {err}") from None
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.content if resp.content[:2] == XLSX_MAGIC else None


def find_latest_report(template: str, today: datetime) -> tuple[str, bytes, tuple[int, int]]:
    """Try recent quarters newest first and return (url, content, (year, quarter))."""
    tried = []
    for year, quarter in candidate_quarters(today):
        url = template.format(year=year, quarter=quarter)
        content = get_bytes(url)
        if content:
            return url, content, (year, quarter)
        tried.append(url)
    raise RuntimeError("No quarterly report workbook found. Tried:\n  " + "\n  ".join(tried))


def sheet_names(path: Path) -> list[str]:
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True)
    try:
        return list(wb.sheetnames)
    finally:
        wb.close()


def _save(content: bytes, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def run(today: datetime | None = None) -> int:
    """Fetch both NY Fed files. Returns the number of failures."""
    today = today or datetime.now(timezone.utc)
    cfg = sources()["nyfed"]
    directory = PATHS["raw"] / "nyfed"
    records, failures = {}, 0

    try:
        url, content, (year, quarter) = find_latest_report(cfg["quarterly_report"]["url_template"], today)
        dest = directory / f"hhd_c_report_{year}q{quarter}.xlsx"
        records["quarterly_report"] = {
            "url": url, "file": dest.name, "release": f"{year}Q{quarter}",
            "bytes": len(content), "sha256": _save(content, dest), "sheets": sheet_names(dest),
        }
        print(f"quarterly report  {year}Q{quarter}  {len(content):>9,} bytes  {len(records['quarterly_report']['sheets'])} sheets")
    except RuntimeError as err:
        print(f"quarterly report  FAILED\n  {err}")
        failures += 1

    try:
        url = cfg["income_quartiles"]["file_url"]
        content = get_bytes(url)
        if content is None:
            raise RuntimeError(f"{url}: not found or not a workbook")
        dest = directory / "income_quartiles.xlsx"
        records["income_quartiles"] = {
            "url": url, "file": dest.name, "bytes": len(content),
            "sha256": _save(content, dest), "sheets": sheet_names(dest),
        }
        print(f"income quartiles  {len(content):>20,} bytes  {len(records['income_quartiles']['sheets'])} sheets")
    except RuntimeError as err:
        print(f"income quartiles  FAILED\n  {err}")
        failures += 1

    if records:
        update_manifest(PATHS["manifest"], "nyfed", records, today.isoformat(timespec="seconds"))
        print(f"\nManifest updated: {PATHS['manifest']}")
    return failures
