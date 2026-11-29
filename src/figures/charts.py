"""The seven descriptive charts. Each function takes the cleaned panel, saves a PNG, and
returns the plotted data as a table (the table view of the chart, saved next to it).

None of these estimate anything. They show whether the data looks the way each hypothesis
needs it to, before any model is run.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.figures import style as s

SOURCES = {
    "fred": "Source: BEA, Federal Reserve Board and BLS via FRED.",
    "nyfed": "Source: New York Fed Consumer Credit Panel/Equifax.",
}
AGE_GROUPS = [("18_29", "Ages 18-29"), ("30_39", "30-39"), ("40_49", "40-49"),
              ("50_59", "50-59"), ("60_69", "60-69"), ("70plus", "70+")]


def _source(data: pd.DataFrame, kind: str = "fred") -> str:
    return f"{SOURCES[kind]} Data through {data.index.max()}."


def _figure(w: float, h: float, top: float = 0.75, bottom: float = 0.09, width: float = 0.80):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0.065, bottom, width, top - bottom])
    return fig, ax


def _legend(ax, handles=None, ncol=4):
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=ncol,
              handlelength=1.6, columnspacing=1.6)


# 1 ---------------------------------------------------------------------------------------
def spending_income_credit(panel: pd.DataFrame, out: Path) -> pd.DataFrame:
    cols = {"PCECC96": ("Real spending", s.BLUE), "DSPIC96": ("Real disposable income", s.ORANGE),
            "real_REVOLSL": ("Real revolving credit", s.AQUA)}
    data = panel[list(cols)].dropna()
    indexed = data / data.iloc[0] * 100
    fig, ax = _figure(9, 5.0)
    x = s.decimal_year(indexed.index)
    ax.set_xlim(x[0] - 0.2, x[-1] + 0.3)
    handles = []
    for col, (name, color) in cols.items():
        (line,) = ax.plot(x, indexed[col], color=color, lw=s.LINE_W, solid_capstyle="round", label=name, zorder=3)
        handles.append(line)
        s.end_dot(ax, x[-1], indexed[col].iloc[-1], color)
    band = s.shade_pandemic(ax, data.join(panel["pandemic"]))
    ax.axhline(100, color=s.AXIS, lw=1.0, zorder=1)
    s.year_ticks(ax, 2005, 2025, 5)
    ax.tick_params(axis="y", length=0)
    s.end_labels(ax, [(n, x[-1], indexed[c].iloc[-1]) for c, (n, _) in cols.items()], dx=0.45)
    _legend(ax, handles + ([band] if band else []))
    s.header(fig, "Credit, spending and income since 2005",
             f"Each series is real (inflation-adjusted) and set to 100 in {indexed.index[0]}.", _source(data))
    s.save(fig, out / "fig1_spending_income_credit.png")
    return indexed.round(2).rename_axis("quarter")


# 2 ---------------------------------------------------------------------------------------
def debt_service(panel: pd.DataFrame, out: Path) -> pd.DataFrame:
    data = panel[["TDSP", "CDSP", "pandemic"]].dropna(subset=["TDSP", "CDSP"])
    fig, ax = _figure(9, 5.0)
    x = s.decimal_year(data.index)
    ax.set_xlim(x[0] - 0.2, x[-1] + 0.3)
    handles = []
    for col, name, color in [("TDSP", "Total household debt service", s.BLUE),
                             ("CDSP", "Consumer debt service", s.ORANGE)]:
        (line,) = ax.plot(x, data[col], color=color, lw=s.LINE_W, solid_capstyle="round", label=name, zorder=3)
        handles.append(line)
        s.end_dot(ax, x[-1], data[col].iloc[-1], color)
    band = s.shade_pandemic(ax, data)
    ax.set_ylim(0, None)
    s.percent_axis(ax)
    s.year_ticks(ax, 2005, 2025, 5)
    s.end_labels(ax, [("Total", x[-1], data["TDSP"].iloc[-1]), ("Consumer", x[-1], data["CDSP"].iloc[-1])], dx=0.45)
    _legend(ax, handles + ([band] if band else []))
    s.header(fig, "How much of income goes to debt payments",
             "Debt service payments as a percent of disposable personal income.", _source(data))
    s.save(fig, out / "fig2_debt_service.png")
    return data[["TDSP", "CDSP"]].round(3).rename_axis("quarter")


# 3 ---------------------------------------------------------------------------------------
def credit_vs_spending(panel: pd.DataFrame, out: Path) -> pd.DataFrame:
    growth = (np.log(panel[["real_REVOLSL", "PCECC96"]]).diff(4) * 100).rename(
        columns={"real_REVOLSL": "credit_growth", "PCECC96": "spending_growth"})
    data = growth.join(panel[["TDSP", "pandemic"]])
    data["TDSP_lag1"] = data["TDSP"].shift(1)
    data = data.dropna(subset=["credit_growth", "spending_growth", "TDSP_lag1"])
    data = data[data["pandemic"] == 0]
    # Rank-based terciles: groups differ in size by at most one, whatever the ties or rounding.
    data["burden"] = pd.qcut(data["TDSP_lag1"].rank(method="first"), 3, labels=["low", "middle", "high"])
    cuts = np.array([data.loc[data["burden"] == "low", "TDSP_lag1"].max(),
                     data.loc[data["burden"] == "middle", "TDSP_lag1"].max()])
    labels = {"low": f"Low burden (under {cuts[0]:.1f}%)", "middle": f"Middle ({cuts[0]:.1f}-{cuts[1]:.1f}%)",
              "high": f"High burden (over {cuts[1]:.1f}%)"}

    fig, ax = _figure(8.4, 5.8, top=0.74, bottom=0.14, width=0.90)
    handles = []
    for level, color in zip(["low", "middle", "high"], s.RAMP3_LIGHT_FIRST):
        sub = data[data["burden"] == level]
        h = ax.scatter(sub["credit_growth"], sub["spending_growth"], s=46, color=color,
                       edgecolor=s.SURFACE, linewidth=1.5, zorder=3, label=f"{labels[level]}, n={len(sub)}")
        handles.append(h)
    ax.axhline(0, color=s.AXIS, lw=1.0, zorder=1)
    ax.axvline(0, color=s.AXIS, lw=1.0, zorder=1)
    ax.grid(axis="x", color=s.GRID, lw=0.8)
    ax.set_xlabel("Real revolving credit, change from a year earlier (%)", fontsize=9.5)
    ax.set_ylabel("Real spending, change from a year earlier (%)", fontsize=9.5)
    ax.tick_params(length=0)
    _legend(ax, handles, ncol=3)
    s.header(fig, "Credit growth and spending growth, by debt burden",
             "Each dot is a quarter, colored by the previous quarter's debt-service ratio (terciles of the "
             "sample). Pandemic quarters excluded.", _source(data))
    s.save(fig, out / "fig3_credit_vs_spending.png")
    return data[["credit_growth", "spending_growth", "TDSP_lag1", "burden"]].round(3).rename_axis("quarter")


# 4 ---------------------------------------------------------------------------------------
def instrument(panel: pd.DataFrame, out: Path) -> pd.DataFrame:
    data = panel[["DRTSCLCC", "real_REVOLSL", "pandemic"]].copy()
    data["credit_growth"] = np.log(data["real_REVOLSL"]).diff(4) * 100
    data = data.dropna(subset=["DRTSCLCC", "credit_growth"])
    fig = plt.figure(figsize=(9, 6.6))
    top = fig.add_axes([0.065, 0.55, 0.80, 0.25])
    bot = fig.add_axes([0.065, 0.10, 0.80, 0.33], sharex=top)
    x = s.decimal_year(data.index)
    for ax, col, color, title, fmt in [
        (top, "DRTSCLCC", s.BLUE, "Banks tightening credit card standards (net % of banks)", 0),
        (bot, "credit_growth", s.ORANGE, "Real revolving credit, change from a year earlier (%)", 0),
    ]:
        ax.plot(x, data[col], color=color, lw=s.LINE_W, solid_capstyle="round", zorder=3)
        s.end_dot(ax, x[-1], data[col].iloc[-1], color)
        s.shade_pandemic(ax, data)
        ax.axhline(0, color=s.AXIS, lw=1.0, zorder=1)
        s.percent_axis(ax, fmt)
        ax.set_title(title, loc="left", fontsize=10, color=s.INK["secondary"], pad=6)
    top.tick_params(axis="x", labelbottom=False, length=0)
    s.year_ticks(bot, 2005, 2025, 5)
    top.set_xlim(x[0] - 0.2, x[-1] + 0.3)
    s.header(fig, "Do banks tightening standards come before slower credit growth?",
             "Two panels, not one dual-axis chart: the measures have different units. Shaded: pandemic quarters.",
             _source(data))
    s.save(fig, out / "fig4_instrument.png")
    return data[["DRTSCLCC", "credit_growth"]].round(3).rename_axis("quarter")


# 5 ---------------------------------------------------------------------------------------
def delinquency_by_age(panel: pd.DataFrame, out: Path) -> pd.DataFrame:
    cols = {code: f"age_cc_{code}" for code, _ in AGE_GROUPS}
    data = panel[[*cols.values(), "age_cc_all", "pandemic"]].dropna(subset=["age_cc_all"])
    x = s.decimal_year(data.index)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.975, top=0.76, bottom=0.09, hspace=0.32, wspace=0.08)
    ymax = float(np.nanmax(data[[*cols.values(), "age_cc_all"]].to_numpy())) * 1.08
    for ax, (code, name) in zip(axes.ravel(), AGE_GROUPS):
        s.shade_pandemic(ax, data)
        (allline,) = ax.plot(x, data["age_cc_all"], color=s.GRAY, lw=1.4, zorder=2, label="All ages")
        (line,) = ax.plot(x, data[cols[code]], color=s.BLUE, lw=s.LINE_W, zorder=3, label="This age group")
        s.end_dot(ax, x[-1], data[cols[code]].iloc[-1], s.BLUE)
        ax.set_title(name, loc="left", fontsize=10.5, color=s.INK["primary"], fontweight="semibold", pad=4)
        ax.set_ylim(0, ymax)
        s.percent_axis(ax)
        s.year_ticks(ax, 2005, 2025, 10)
        ax.set_xlim(x[0] - 0.2, x[-1] + 0.4)
    fig.legend(handles=[line, allline], loc="lower left", bbox_to_anchor=(0.06, 0.775), ncol=2,
               frameon=False, fontsize=9.5, labelcolor=s.INK["secondary"])
    s.header(fig, "Credit card delinquency by age group",
             "Share of card balances moving into serious delinquency (90+ days late), four-quarter sum. "
             "Same scale in every panel.", _source(data, "nyfed"))
    s.save(fig, out / "fig5_delinquency_by_age.png")
    return data[[*cols.values(), "age_cc_all"]].round(3).rename_axis("quarter")


# 6 ---------------------------------------------------------------------------------------
def delinquency_by_income(panel: pd.DataFrame, out: Path) -> pd.DataFrame:
    names = ["Q1 (lowest income)", "Q2", "Q3", "Q4 (highest income)"]
    cols = ["inc_q1", "inc_q2", "inc_q3", "inc_q4"]
    data = panel[[*cols, "pandemic"]].dropna(subset=cols)
    fig, ax = _figure(9, 5.0)
    x = s.decimal_year(data.index)
    ax.set_xlim(x[0] - 0.2, x[-1] + 0.4)
    handles = []
    for col, name, color in zip(cols, names, s.RAMP4_DARK_FIRST):
        (line,) = ax.plot(x, data[col], color=color, lw=s.LINE_W, solid_capstyle="round", label=name, zorder=3)
        handles.append(line)
        s.end_dot(ax, x[-1], data[col].iloc[-1], color)
    band = s.shade_pandemic(ax, data)
    ax.set_ylim(0, None)
    s.percent_axis(ax)
    s.year_ticks(ax, 2016, 2026, 2)
    s.end_labels(ax, [(f"Q{i + 1}", x[-1], data[c].iloc[-1]) for i, c in enumerate(cols)], dx=0.3)
    _legend(ax, handles + ([band] if band else []), ncol=5)
    s.header(fig, "Credit card delinquency by neighborhood income",
             f"Share of card balances moving into serious delinquency, four-quarter sum, by zip-code income "
             f"quartile (Q1 = lowest). Only {len(data)} quarters, {data.index[0]} on.", _source(data, "nyfed"))
    s.save(fig, out / "fig6_delinquency_by_income.png")
    return data[cols].round(3).rename_axis("quarter")


# 7 ---------------------------------------------------------------------------------------
def student_loan_effect(panel: pd.DataFrame, out: Path) -> pd.DataFrame:
    data = panel[["lt_all", "lt_all_ex_student", "pandemic"]].dropna(subset=["lt_all", "lt_all_ex_student"])
    fig, ax = _figure(9, 5.0)
    x = s.decimal_year(data.index)
    ax.set_xlim(x[0] - 0.2, x[-1] + 0.3)
    ax.fill_between(x, data["lt_all"], data["lt_all_ex_student"], color=s.BLUE, alpha=0.10, lw=0, zorder=2)
    handles = []
    for col, name, color in [("lt_all", "All debt, as published", s.BLUE),
                             ("lt_all_ex_student", "Excluding student loans (rebuilt)", s.ORANGE)]:
        (line,) = ax.plot(x, data[col], color=color, lw=s.LINE_W, solid_capstyle="round", label=name, zorder=3)
        handles.append(line)
        s.end_dot(ax, x[-1], data[col].iloc[-1], color)
    band = s.shade_pandemic(ax, data)
    ax.set_ylim(0, None)
    s.percent_axis(ax)
    s.year_ticks(ax, 2005, 2025, 5)
    s.end_labels(ax, [("All debt", x[-1], data["lt_all"].iloc[-1]),
                      ("Ex-student", x[-1], data["lt_all_ex_student"].iloc[-1])], dx=0.45)
    _legend(ax, handles + ([band] if band else []), ncol=3)
    s.header(fig, "What student loans do to the aggregate delinquency rate",
             "Share of all household debt moving into serious delinquency, four-quarter sum. "
             "The shaded gap between the lines is the student-loan contribution.", _source(data, "nyfed"))
    s.save(fig, out / "fig7_student_loan_effect.png")
    return data[["lt_all", "lt_all_ex_student"]].round(3).rename_axis("quarter")


CHARTS = {
    "fig1_spending_income_credit": spending_income_credit,
    "fig2_debt_service": debt_service,
    "fig3_credit_vs_spending": credit_vs_spending,
    "fig4_instrument": instrument,
    "fig5_delinquency_by_age": delinquency_by_age,
    "fig6_delinquency_by_income": delinquency_by_income,
    "fig7_student_loan_effect": student_loan_effect,
}
