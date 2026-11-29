# Data notes

What the data is, what was done to it, and where it is limited. Written alongside the cleaning
code (`src/clean/`); if the two disagree, the code and its tests are right and this file is stale.

## Vintage

Downloads are stamped in `data/raw/MANIFEST.json` (retrieval time, observation range, row count and a
SHA-256 hash for every file). FRED series are pulled as currently published, so they are subject to
revision and a later `make fetch` can change values. The NY Fed report is the **2026Q3** release.

## Sources

| Source | What | Where it enters |
|---|---|---|
| FRED (St. Louis Fed) | Spending, credit, debt-service ratios, income, rates, prices | `config/sources.yaml`, section `fred` |
| NY Fed, Quarterly Report on Household Debt and Credit | Balances; flow into serious delinquency (90+ days) by loan type and by age | workbook `hhd_c_report_<year>q<q>.xlsx` |
| NY Fed, Liberty Street Economics | Credit card flow into serious delinquency by zip-code income quartile | workbook `income_quartiles.xlsx`, sheet "Chart 1" |

## FRED series

Native frequency and adjustment come from FRED's own metadata (recorded in the manifest).

| Series | Role | Native | Adjustment | Units | Treatment |
|---|---|---|---|---|---|
| PCECC96 | Spending outcome | Quarterly | SAAR | Bil. chained 2017 $ | Used as is |
| PCEC96 | Cross-check only | Monthly | SAAR | Bil. chained 2017 $ | Quarterly mean. Starts 2007, so it cannot be the outcome |
| PCDGCC96 | Durables robustness check | Quarterly | SAAR | Bil. chained 2017 $ | Starts 2007, so that check uses a shorter sample |
| REVOLSL | Credit shock | Monthly | SA | Mil. $ | Quarterly mean, then divided by PCEPI/100 (`real_REVOLSL`) |
| TOTALSL | Credit (alternative) | Monthly | SA | Mil. $ | Same as REVOLSL (`real_TOTALSL`) |
| DRTSCLCC | Instrument | Quarterly | NSA | Net % tightening | Used as is. A survey diffusion index |
| TDSP | Threshold variable | Quarterly | SA | % of disposable income | Used as is. Ends one quarter before spending |
| CDSP | Robustness | Quarterly | SA | % of disposable income | Used as is |
| DSPIC96 | Control | Monthly | SAAR | Bil. chained 2017 $ | Quarterly mean |
| PSAVERT | Control | Monthly | SAAR | % | Quarterly mean |
| FEDFUNDS | Control | Monthly | NSA | % | Quarterly mean |
| TERMCBCCALLNS | Control | Quarterly in practice | NSA | % | See "Known quirks" |
| UNRATE | Control | Monthly | SA | % | Quarterly mean, 2025Q4 flagged |
| PCEPI | Deflator | Monthly | SA | Index, 2017 = 100 | Quarterly mean |
| DSPI, B069RC1, CMDEBT | Debt recursion (H2) | Monthly, monthly, quarterly | SAAR, SAAR, SA | $ | Quarterly mean or as is |

## NY Fed tables

All delinquency flows are the share of balance that was not 90+ days past due last quarter and is
now, shown as a **four-quarter moving sum**, in percent.

| Table | Columns | Span |
|---|---|---|
| Balances by loan type | mortgage, HE revolving, auto, credit card, student, other, total (trillions $) | 2003Q1 on |
| Flow by loan type | auto, credit card, mortgage, HELOC, student, other, all | 2003Q1 on |
| Flow by age, all loans | 18-29, 30-39, 40-49, 50-59, 60-69, 70+, all | 2000Q1 on |
| Flow by age, mortgage / auto / credit card | same age bands | 2000Q1 on |
| Flow by age, student loans | 18-29, 30-39, 40-49, **50+**, all | 2000Q1 on |
| Flow by income quartile, credit cards only | Q1 (lowest) to Q4 (highest) | **2016Q1** on (43 quarters) |

Sheets are located by the title in cell A1, not by page number, and each table's column headers
are checked against what the code expects. A release that changes either fails with a message.

## Cleaning rules

1. **Missing values.** FRED's `.` marker is dropped at download. Nothing is interpolated or imputed;
   a missing quarter stays blank.
2. **Monthly to quarterly.** Mean of the months in the quarter. A quarter built from fewer than
   three months (inside the sample) keeps the mean of what exists and is flagged. A trailing
   quarter that is still incomplete is dropped.
3. **Real credit.** Nominal credit divided by (PCEPI / 100), giving constant 2017 dollars (millions).
4. **Pandemic indicator.** 1 for 2020Q2 through 2021Q2 (set in `spec/main_spec.yaml`), else 0.
5. **Aggregate delinquency without student loans** (`lt_all_ex_student`). The NY Fed publishes only
   the all-debt rate, which includes student loans. It is rebuilt from the loan-type rates,
   weighting each type by its balance (average of the previous four quarters, to match the
   four-quarter sum). Rebuilding the published rate with every type included misses it by at most
   about 0.11 points; the tests require this to stay under 0.15.
6. **Sample window.** 2005Q1 (the start of the current debt-service series) through the last quarter
   of spending data.
7. **No outlier removal, no seasonal adjustment, no log transforms.** Logs and differences are
   taken inside the models so the cleaned file stays in natural units.

The output is `data/processed/analysis_quarterly.csv` (one row per quarter) and
`outputs/tables/data_coverage.csv` (first and last observation of every column).

## Known quirks and limits

- **Unemployment, October 2025.** There is no observation (the 2025 federal
  government shutdown). 2025Q4 is the mean of November and December and carries `UNRATE_partial = 1`.
- **Effective sample end.** The debt-service ratios and household debt end in 2026Q2, one quarter
  before spending, so the last spending quarter is not used by models that need the burden variable.
- **Credit card rate.** `TERMCBCCALLNS` is labelled monthly but observed only in February, May, August
  and November (one per quarter), so each quarter takes its single observation.
- **Durables spending** starts in 2007; that robustness check has a shorter sample than the main one.
- **The debt burden tracks time.** The household debt-service ratio fell from 15.9 percent (2007Q4) to
  about 12 percent by 2012 and has stayed between roughly 10.5 and 12.2 percent since, apart from the
  pandemic dip. Split into terciles, the high-burden quarters are all in 2006-2012 and the low-burden
  quarters all in 2015-2026, so a threshold in the burden level cannot be told apart from the
  financial-crisis period. The specification pre-commits two checks, a detrended burden gap and a
  sample that drops 2007Q4-2012Q4 (`threshold.identification` in `spec/main_spec.yaml`).
- **Smoothing.** The NY Fed flows are four-quarter moving sums, so adjacent quarters share three
  quarters of information and the series are strongly serially correlated by construction. Lead-lag
  tests and standard errors in H3 must account for this.
- **Student loans.** Student loan flows swing sharply in 2025-26 (loan-type table, student column),
  consistent with the end of the pandemic-era reporting pause. The all-loans age tables include
  student loans and cannot be adjusted by age, so credit cards (which exclude them) are the cleaner
  outcome for age comparisons. Student loans by age use a 50+ band and stay a separate table.
- **Income groups are short.** The quartile file covers credit cards only and 43 quarters, including
  the pandemic. It has no balances, so group weights for a leave-one-out aggregate are not available.
- **No group-level spending or debt-service data.** Public quarterly data exist only for aggregate
  spending and the aggregate debt-service ratio. H1 and H2 are aggregate; H3 tests group
  delinquency.
- **Revisions.** FRED and the NY Fed revise past values. Compare manifests before comparing results
  across dates.

## Checks that run on every rebuild

`make clean-data` and `make test` verify: a continuous quarterly index starting 2005Q1; no gaps inside
any core series; the pandemic indicator marks five quarters; real credit is positive; every NY Fed
table covers the sample and ends in the same quarter; rates fall between 0 and 40 percent; the
loan-type and age tables agree where they overlap (correlation above 0.99); the all-debt rate
rebuilds within tolerance; the income file has no gaps or blank cells; and 2026Q3 total household
debt is about 19.1 trillion dollars.

## Unit roots and cointegration (step 7)

`make diagnostics` (or `python -m src.models.diagnostics`) writes `outputs/tables/unit_roots.csv`
and `outputs/tables/cointegration.csv`. Rule, fixed before the results: a series is stationary if the
ADF test rejects and KPSS does not (5%), a unit root if the reverse, ambiguous otherwise.

- **Model series are I(1).** Log real spending, log real income, log prices and log real revolving
  and total credit are unit roots in levels and stationary in differences. This matches the
  specification's cumulative-log-change local projections.
- **No cointegration.** Johansen trace tests (2 lagged differences, 87 quarters) find rank 0 for
  spending-income-credit and for spending-credit. No error-correction term is needed. With this
  sample size the test has low power, so read it as no evidence of cointegration.
- **Burden is very persistent.** TDSP and CDSP test as unit roots (stationary in differences). This
  is a statement about persistence in a sample with one large hump, not a claim that the ratio
  wanders without bound. Decision: keep the TDSP level as the main H2 threshold variable and rely on
  the pre-registered detrended and without-crisis checks (`threshold.stationarity` in the spec).
- **Other macro series.** DRTSCLCC and the saving rate are stationary; unemployment and the card
  interest rate are unit roots; the federal funds rate is ambiguous in levels (zero lower bound).
- **Group delinquency is ambiguous.** Card delinquency by age and income quartile is persistent and
  often ambiguous even in differences (four-quarter moving sums, the 2020 break). Decision: H3 lead-lag
  and Granger tests use first differences, with the levels version as a robustness check
  (`h3.series_form` in the spec).
- **Zivot-Andrews.** The estimated break dates cluster in 2010-2012 and 2020, matching the crisis and
  the pandemic; they do not overturn the unit-root calls for the model series.

## State panel for H2b (added 2026-11-29)

`python -m src.fetch --source states` then `python -m src.clean.states` write
`data/processed/state_panel.csv`: 50 states and DC, 2003-2025, one row per state and year.

- **NY Fed State Level Household Debt Statistics** (`area_report_by_year.xlsx`, February 2026
  edition). Fourth quarter of each year, all states and DC, complete for 2003-2025. Puerto Rico has
  gaps from 2017 and is not used. Balances are dollars per consumer with a credit file (a 5% sample;
  student loans a 1% sample, so they are noisier). Delinquency is the share of each loan type's
  balance 90+ days late: a stock, not the flow used in the national work.
- **BEA via FRED, annual:** per capita personal income (`{ST}PCPI`) and per capita consumer
  spending (`{ST}PCEPC`), both per resident and nominal. Year fixed effects absorb national
  inflation, so they are not deflated.
- **Burden** = (total debt minus student loans) per capita / per capita income. The two "per capita"
  bases differ (credit-file holders versus residents), so levels are not strictly comparable across
  states; state fixed effects compare each state with itself, and the threshold test compares levels,
  so that limitation is stated with its results.
- **Not used:** the Fed Board's state debt-to-income file (Enhanced Financial Accounts). It is
  quarterly for all states, but reports only which of ten ranges each state falls in, too coarse
  for a threshold.
- **House prices (post-hoc check):** FHFA all-transactions house price index by state (`{ST}STHPI`,
  quarterly); the fourth-quarter value is used to match the NY Fed's fourth-quarter snapshot.
