"""H2b tests on simulated data with known answers: two-way fixed effects, the interaction,
the panel threshold, and the national interaction projections."""

import numpy as np
import pandas as pd
import pytest

from src.models import lp, panel as pm


def sim_panel(n_states=51, years=range(2004, 2026), kind="gradual", seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product([[f"S{i:02d}" for i in range(n_states)], list(years)], names=["state", "year"])
    n = len(idx)
    st = pd.Series(rng.normal(size=n_states), index=[f"S{i:02d}" for i in range(n_states)])
    yr = pd.Series(rng.normal(size=len(years)) * 3, index=list(years))
    s_eff = st.reindex(idx.get_level_values("state")).values
    y_eff = yr.reindex(idx.get_level_values("year")).values
    q = 1.0 + 0.3 * s_eff + 0.2 * rng.normal(size=n)                    # burden, varies by state and noise
    g = rng.normal(size=n) + 0.5 * y_eff                                  # credit growth, partly national
    if kind == "gradual":
        slope = 0.2 + 1.0 * (q - q.mean())
    elif kind == "threshold":
        slope = np.where(q > 1.2, 0.8, 0.1)
    else:
        slope = np.full(n, 0.3)
    y = slope * g + 2 * s_eff + y_eff + 0.5 * rng.normal(size=n)
    return pd.DataFrame({"y": y, "g": g, "q": q, "c": rng.normal(size=n)}, index=idx)


def test_demean_matches_dummy_regression():
    d = sim_panel(n_states=8, years=range(2010, 2016))
    d = d.drop(d.index[[3, 10]])          # unbalanced
    dm = pm.demean(d[["y", "g"]])
    b_within = np.linalg.lstsq(dm[["g"]].values, dm["y"].values, rcond=None)[0][0]
    D = pd.get_dummies(d.reset_index()[["state", "year"]].astype(str), drop_first=True).astype(float).values
    X = np.column_stack([np.ones(len(d)), d["g"].values, D])
    b_lsdv = np.linalg.lstsq(X, d["y"].values, rcond=None)[0][1]
    assert b_within == pytest.approx(b_lsdv, abs=1e-8)


def test_interaction_recovers_gradual_slope():
    r = pm.interaction(sim_panel(), "y", "g", "q", ["c"])
    assert r["coef_g_x_q"] == pytest.approx(1.0, abs=0.15) and r["p_g_x_q"] < 0.01


def test_interaction_finds_nothing_when_slope_is_constant():
    r = pm.interaction(sim_panel(kind="none", seed=3), "y", "g", "q", ["c"])
    assert r["p_g_x_q"] > 0.01 and r["coef_g_x_q"] == pytest.approx(0.0, abs=0.15)


def test_panel_threshold_found_where_planted_and_not_otherwise():
    r = pm.threshold(sim_panel(kind="threshold"), "y", "g", "q", ["c"], reps=99, grid_points=40)
    assert r["threshold"] == pytest.approx(1.2, abs=0.08) and r["p_value"] <= 0.02
    assert r["difference"] == pytest.approx(0.7, abs=0.15)
    r0 = pm.threshold(sim_panel(kind="none", seed=5), "y", "g", "q", ["c"], reps=99, grid_points=40)
    assert r0["p_value"] > 0.02


def test_national_interaction_projection_recovers_known_interaction():
    rng = np.random.default_rng(2)
    n = 3000
    idx = pd.period_range("1000Q1", periods=n, freq="Q")
    e = rng.normal(size=n)
    s = rng.normal(size=n)                     # state known before the shock
    gr = rng.normal(scale=0.5, size=n)
    gr[1:] += (0.4 + 0.3 * s[:-1]) * e[:-1]
    out = pd.Series(np.cumsum(gr), index=idx)
    system = pd.DataFrame({"spending_growth": gr, "credit_growth": e}, index=idx)
    res = lp.project_interaction(out, system["credit_growth"], pd.Series(s, index=idx),
                                 system[["spending_growth"]], system, horizons=2, lags=1)
    assert res.loc[1, "interaction"] == pytest.approx(0.3, abs=0.07)
    assert res.loc[1, "response"] == pytest.approx(0.4, abs=0.07)


def test_state_panel_build_from_small_synthetic_files(tmp_path, monkeypatch):
    import openpyxl
    from src.clean import states
    import src.clean.states as cs

    codes = ["AA", "BB"]
    cfg = {"codes": codes, "nyfed_annual": {"sheets": {"total": "total", "student": "studentloan", "auto": "auto",
           "card": "creditcard", "mortgage": "mortgage", "auto_dq": "auto_delinq", "card_dq": "creditcard_delinq",
           "mortgage_dq": "mortgage_delinq"}},
           "fred_templates": {"income": {"id": "{st}PCPI"}, "spending": {"id": "{st}PCEPC"}}}
    monkeypatch.setattr(cs, "sources", lambda: {"states": cfg})
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    vals = {"total": 50000, "studentloan": 5000, "auto": 8000, "creditcard": 4000, "mortgage": 30000,
            "auto_delinq": 2.0, "creditcard_delinq": 10.0, "mortgage_delinq": 1.0}
    for sheet, v in vals.items():
        ws = wb.create_sheet(sheet)
        ws.append(["title"]); ws.append(["state"] + [f"Q4_{y}" for y in range(2003, 2026)])
        for c in codes + ["allUS"]:
            ws.append([c] + [v * (1.02 ** (y - 2003)) for y in range(2003, 2026)])
    wb.save(tmp_path / "area_report_by_year.xlsx")
    (tmp_path / "fred").mkdir()
    for c in codes:
        for t in ("PCPI", "PCEPC"):
            pd.DataFrame({"date": [f"{y}-01-01" for y in range(1997, 2026)], "value": 40000.0}).to_csv(tmp_path / "fred" / f"{c}{t}.csv", index=False)
    p = states.build(tmp_path)
    assert len(p) == 2 * 23 and states.check(p) == []
    row = p.loc[("AA", 2003)]
    assert row["burden"] == pytest.approx(45000 / 40000)
    assert row["dq_ex_student"] == pytest.approx((2 * 8000 + 10 * 4000 + 1 * 30000) / 42000)
    assert p.loc[("AA", 2004), "credit_growth"] == pytest.approx(100 * np.log(1.02))


def test_h2b_verdict_rule():
    from src.models import h2b

    good_i = {"p_g_x_q": 0.01, "coef_g_x_q": 0.5}
    none_t = {"p_value": 0.5, "difference": 0.1}
    assert "steadily" in h2b.verdict({"interaction": good_i, "threshold": none_t}, "delinquency")
    assert "opposite" in h2b.verdict({"interaction": good_i, "threshold": none_t}, "spending")
    assert h2b.verdict({"interaction": {"p_g_x_q": 0.03, "coef_g_x_q": 0.5}, "threshold": none_t}, "delinquency").startswith("refuted: no")
    assert "threshold" in h2b.verdict({"interaction": {"p_g_x_q": 0.5, "coef_g_x_q": 0.5},
                                       "threshold": {"p_value": 0.01, "difference": 0.2}}, "delinquency")


def test_quarterly_fred_series_contribute_their_fourth_quarter(tmp_path):
    from src.clean.states import read_fred_annual

    dates = [f"{y}-{m:02d}-01" for y in (2020, 2021) for m in (1, 4, 7, 10)]
    pd.DataFrame({"date": dates, "value": range(8)}).to_csv(tmp_path / "x.csv", index=False)
    s = read_fred_annual(tmp_path / "x.csv")
    assert s.to_dict() == {2020: 3, 2021: 7}
