# Credit, Spending, and the Debt-Burden Threshold

> **Status:** in progress. H1 and H2 are complete; H3, the borrower groups, is next.

## Question

Does household credit sustain real consumer spending, and does that support break down once debt-service burdens pass a measurable level? If so, which borrowers reach that limit first?

## Thesis

Credit growth raises real spending in the short run, but the effect weakens and delinquency sensitivity rises beyond a debt-service threshold. Because borrower groups cross that threshold at different times, aggregate measures understate household fragility.

## Hypotheses

| | Hypothesis | Main test | Status |
| --- | --- | --- | --- |
| H1 | Credit growth raises real spending in the short run, and the effect fades over a measurable horizon | Local projections and a VAR, with a supply instrument | **Refuted on aggregate data** |
| H2 | Past a debt-service threshold, extra credit yields diminishing returns on spending and rising delinquency | Threshold regression on the national debt-service ratio | **Refuted:** no threshold separable from the 2008 crisis |
| H2b | Credit's effect worsens as households get more indebted (added after H2) | State panel: 50 states and DC, 2004–2025, compared within each year | **Supported for delinquency, not for spending** |
| H3 | Borrower groups cross the threshold at different times, so aggregates understate fragility | Lead-lag tests and parallel analysis by age and neighborhood income | Not yet run |

The tests, kill conditions and robustness checks were fixed in [`spec/main_spec.yaml`](spec/main_spec.yaml) and tagged `spec-frozen` before any hypothesis was estimated. Every later change is logged there as a dated amendment, written before the analysis it adds was run.

## Findings

### H1: no aggregate effect of credit on spending

Using aggregate US data, there is no significant change in real consumer spending after a credit shock at any horizon up to five years. That holds in both models, on 2006–2026 data and on a longer sample back to 1970, with and without the savings rate. This result is consistent with the mixed US evidence on credit and aggregate spending, and with effects that differ across households and can cancel out when averaged. The aggregate data cannot tell these apart, so H2 and H3 will test the second reading. 

Cumulative change in real spending (100 × log points) after a one-standard-deviation credit shock, with 90% bands:

| | Quarter 1 | Quarter 4 | Quarter 20 |
| --- | --- | --- | --- |
| Local projections, 2006–2026 | 0.29 (0.01 to 0.57) | 0.39 (−0.13 to 0.91) | −0.76 (−1.67 to 0.14) |
| VAR, 2006–2026 | 0.10 (−0.05 to 0.21) | 0.07 (−0.14 to 0.23) | −0.08 (−0.18 to 0.08) |
| Local projections, 1970–2026 | −0.03 (−0.09 to 0.03) | 0.00 (−0.12 to 0.12) | −0.08 (−0.44 to 0.27) |
| VAR, 1970–2026 | −0.05 (−0.12 to 0.03) | 0.06 (−0.08 to 0.23) | 0.10 (−0.06 to 0.25) |

The tests use a 5% level, and no horizon's 95% band excludes zero in either model, which is the pre-set kill condition. The quarter-1 local projection clears zero only at 90% (p = 0.09) and disappears with 2 or 6 lags, or without the pandemic quarters.

What else was checked:

- **Is the shock clean?** Yes. It cannot be predicted from earlier spending, banks' lending standards, or card delinquency (placebo, joint p = 0.89).
- **A causal estimate.** Banks' card lending standards (Senior Loan Officer Survey) were the planned instrument for credit supply. They track credit growth on their own, but add almost nothing once credit growth's own recent past is controlled for (first-stage F below 1 at every lag). No reliable causal estimate is possible with them. Under the pre-set rule the recursive estimates above are the main result.
- **Savings rate.** Adding it to the model changes nothing. An exploratory test found larger responses at quarters 2–4 when the previous quarter's savings rate was below its median (p = 0.04 at quarter 2), but the sign reverses at quarters 8–12. It also does not survive a correction for testing several horizons, so it is reported as suggestive only.
- **Unit roots.** Spending, income, prices and credit are I(1) with no evidence of cointegration, so the models use growth rates ([`docs/DATA_NOTES.md`](docs/DATA_NOTES.md)). 

Tables: `outputs/tables/h1_*.csv`.

### H2: no national debt-service threshold

The pre-registered test finds no threshold in the national debt-service ratio, for delinquency (bootstrap p = 0.43) or spending (p = 0.56). The splits that appear in the robustness checks each isolate an episode, the 2005–2009 run-up and crisis or the 2009–2013 deleveraging, rather than a burden level, and most point the opposite way to H2. In national data, high debt service and the crisis are the same quarters, so a national test can't tell them apart. The regime-split projections planned as H2's second step were skipped, as recorded in the spec, because the threshold they needed was rejected.

### H2b: across states, the same borrowing is riskier where debt is higher

H2b compares states in the same year, removing the national cycle and the crisis. Across 50 states and D.C. from 2004 to 2025, states where households owe more relative to their income have a larger rise in delinquency following credit growth. The effect grows steadily with debt and sharpens near the top. Above a debt-to-income level of about 1.15, the same credit growth is followed by more than twice the rise in delinquency. Credit's support for spending, on the other hand, does not change with debt. In stretched states, borrowing still lifts spending. Its cost shows up later in missed payments. 

| State panel, state and year fixed effects, errors clustered by state | Estimate | p |
| --- | --- | --- |
| Delinquency: change in credit's effect per unit of debt-to-income | 0.092 | < 0.001 |
| Delinquency: threshold in debt-to-income (bootstrap) | 1.15 | < 0.001 |
| Delinquency: credit's effect below vs above the threshold | 0.032 vs 0.076 | < 0.001 |
| Spending: change in credit's effect per unit of debt-to-income | 0.017 | 0.61 |

The rules, written into the spec before the panel was estimated, required p ≤ 0.025 for the interaction or p ≤ 0.05 for the threshold in the delinquency equation.

Checks run after the main result was seen, so labelled post-hoc. The delinquency interaction stays significant in every one:

| Check | Interaction | p |
| --- | --- | --- |
| Without 2007–2012 | 0.058 | 0.006 |
| Without CA, NV, AZ, FL (the housing-boom states) | 0.060 | < 0.001 |
| Without HI and UT (most often above the threshold) | 0.097 | < 0.001 |
| Next year's delinquency instead of this year's | 0.215 | < 0.001 |
| Controlling for state house price growth | 0.080 | < 0.001 |
| … and letting credit's effect vary with house prices | 0.082 | < 0.001 |

These are associations: credit growth is not instrumented. The threshold mixes two "per capita" bases (NY Fed balances per consumer with a credit file, BEA income per resident), so 1.15 ranks states rather than measuring a literal debt-to-income ratio. Nationally, the same interaction with the debt-service ratio does not survive detrending ([`docs/DATA_NOTES.md`](docs/DATA_NOTES.md)).

Tables: `outputs/tables/h2_*.csv`, `outputs/tables/h2b_*.csv`.

### H3

*To be added.*

## Reproduce

Requires Python 3.11+ and a free [FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt         # exact versions used: requirements.lock
cp .env.example .env                    # then add your FRED API key
make test                               # check the setup
make data                               # download and clean (writes data/raw/MANIFEST.json)
make diagnostics                        # unit-root and cointegration tests
make h1                                 # every H1 estimate and check above
make h2                                 # national threshold test
python -m src.fetch --source states     # state data for H2b (also part of make data)
python -m src.clean.states
python -m src.models.h2b                # national interaction, state panel, post-hoc checks
```

Run `make help` to list every target. Downloads are tied to the date in `data/raw/MANIFEST.json`; FRED and the NY Fed revise past data, so a later download can move the numbers slightly.

## Repository layout

```
├── Makefile              # pipeline entry point
├── spec/main_spec.yaml   # main specification, frozen before estimation; amendments logged
├── config/sources.yaml   # every data series and where it comes from
├── data/raw/             # downloads, never edited by hand
├── data/processed/       # cleaned analysis data
├── src/
│   ├── fetch/            # FRED, NY Fed quarterly report, NY Fed income file
│   ├── clean/            # quarterly aggregation, deflating, NY Fed tables, data checks
│   ├── models/           # diagnostics, local projections, VAR, IV (later: threshold, factors)
│   └── figures/
├── docs/DATA_NOTES.md    # every cleaning choice and known data limit
├── tests/                # unit tests on simulated data with known answers, and data checks
├── note/                 # research note and theory note (Quarto)
└── outputs/              # figures and tables
```

## Data

FRED (BEA, Federal Reserve Board, BLS series), the New York Fed's *Quarterly Report on Household Debt and Credit*, and the New York Fed's chart data on credit card delinquency by zip-code income quartile. Every cleaning choice, series treatment and known limitation is documented in [`docs/DATA_NOTES.md`](docs/DATA_NOTES.md).

## Limits

There is no public quarterly spending data by age or income group, so H1 and H2 are aggregate, and H3 tests group delinquency rather than group spending. The debt-service ratio starts in 2005, so the financial crisis dominates the H2 sample. State data are annual and come as debt-to-income rather than debt service; H2b uses them to compare states within each year.

## Future work

Instrumenting state credit growth; Bayesian VAR; long-history threshold on the Fed's older debt-service series (1980–2024); delinquency-at-risk quantile models; broader income data.

## Background

This project tests and extends the argument in [my article on household debt](https://www.ibisworld.com/blog/record-debt-levels-for-americans/1/1126/).
