"""Tests for the NY Fed fetcher. No network: HTTP responses are faked."""

from datetime import datetime, timezone

import openpyxl
import pytest

from src.fetch import nyfed

TEMPLATE = "https://example.org/hhd_c_report_{year}q{quarter}.xlsx"


def make_xlsx(path):
    wb = openpyxl.Workbook()
    wb.active.title = "Page 1 Data"
    wb.create_sheet("Page 2 Data")
    wb.save(path)
    return path.read_bytes()


class FakeResponse:
    def __init__(self, status=200, content=b""):
        self.status_code, self.content = status, content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise nyfed.requests.HTTPError(f"{self.status_code}")


def test_candidate_quarters_newest_first_and_wrap_year():
    got = nyfed.candidate_quarters(datetime(2027, 2, 10, tzinfo=timezone.utc), n=3)
    assert got == [(2027, 1), (2026, 4), (2026, 3)]


def test_candidate_quarters_midyear():
    got = nyfed.candidate_quarters(datetime(2026, 11, 22, tzinfo=timezone.utc), n=2)
    assert got == [(2026, 4), (2026, 3)]


def test_get_bytes_returns_none_for_404_and_html(monkeypatch):
    monkeypatch.setattr(nyfed.requests, "get", lambda *a, **k: FakeResponse(404))
    assert nyfed.get_bytes("x") is None
    monkeypatch.setattr(nyfed.requests, "get", lambda *a, **k: FakeResponse(200, b"<html>not found</html>"))
    assert nyfed.get_bytes("x") is None


def test_find_latest_skips_missing_quarters(monkeypatch, tmp_path):
    good = make_xlsx(tmp_path / "ok.xlsx")
    available = {TEMPLATE.format(year=2026, quarter=3): good}
    monkeypatch.setattr(nyfed, "get_bytes", lambda url: available.get(url))
    url, content, yq = nyfed.find_latest_report(TEMPLATE, datetime(2026, 11, 22, tzinfo=timezone.utc))
    assert yq == (2026, 3) and content == good and url.endswith("2026q3.xlsx")


def test_find_latest_reports_every_url_tried(monkeypatch):
    monkeypatch.setattr(nyfed, "get_bytes", lambda url: None)
    with pytest.raises(RuntimeError) as err:
        nyfed.find_latest_report(TEMPLATE, datetime(2026, 11, 22, tzinfo=timezone.utc))
    assert str(err.value).count("hhd_c_report_") == 4


def test_sheet_names(tmp_path):
    path = tmp_path / "w.xlsx"
    make_xlsx(path)
    assert nyfed.sheet_names(path) == ["Page 1 Data", "Page 2 Data"]
