"""Build the analysis data set: python -m src.clean

Reads data/raw, writes data/processed/analysis_quarterly.csv and a coverage table, and
stops with a non-zero exit if any data-quality check fails.
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from src.clean import checks
from src.clean.macro import build_macro
from src.clean.nyfed_tables import load_income_quartiles, load_quarterly_report, reconstruct_all
from src.config import PATHS, sources, spec


def build() -> tuple[pd.DataFrame, dict, pd.DataFrame, dict]:
    """Return (panel, quarterly report tables, income table, partial-quarter notes)."""
    manifest = json.loads(PATHS["manifest"].read_text())
    report_file = PATHS["raw"] / "nyfed" / manifest["nyfed"]["quarterly_report"]["file"]
    income_file = PATHS["raw"] / "nyfed" / manifest["nyfed"]["income_quartiles"]["file"]

    macro, partial = build_macro(PATHS["raw"], spec(), sources()["fred"])
    report = load_quarterly_report(report_file)
    income = load_income_quartiles(income_file)

    pieces = [macro]
    for table, prefix in [
        ("balances", "bal"), ("flow_loan_type", "lt"), ("age_all", "age_all"), ("age_cc", "age_cc"),
        ("age_auto", "age_auto"), ("age_mortgage", "age_mortgage"), ("age_student", "age_student"),
    ]:
        pieces.append(report[table].add_prefix(prefix + "_"))
    pieces.append(income)
    ex_student = reconstruct_all(report["balances"], report["flow_loan_type"], drop=("student",))
    pieces.append(ex_student.rename("lt_all_ex_student"))

    panel = pieces[0].join(pieces[1:], how="left")
    return panel, report, income, partial


def main() -> int:
    panel, report, income, partial = build()
    problems = checks.run_all(panel, spec(), report, income)

    PATHS["processed"].mkdir(parents=True, exist_ok=True)
    PATHS["tables"].mkdir(parents=True, exist_ok=True)
    out = panel.copy()
    out.index = out.index.astype(str)
    out.to_csv(PATHS["processed"] / "analysis_quarterly.csv")
    checks.coverage(panel).to_csv(PATHS["tables"] / "data_coverage.csv")

    print(f"Panel: {panel.index.min()} to {panel.index.max()}, {len(panel)} quarters, {panel.shape[1]} columns")
    print(f"Written: {PATHS['processed'] / 'analysis_quarterly.csv'}")
    for sid, quarters in partial.items():
        print(f"Note: {sid} built from incomplete months in {[str(q) for q in quarters]}")
    print(f"Rebuild check (all-debt rate from loan types): max error {checks.reconstruction_error(report):.3f} points")
    if problems:
        print("\nCHECKS FAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("All data-quality checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
