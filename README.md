# Credit, Spending, and the Debt-Burden Threshold

> **Status:** in progress. Setup, data download and cleaning are complete; descriptive charts are next.

## Question

Does household credit sustain real consumer spending, and does that support break down once debt-service burdens pass a measurable level? If so, which borrowers reach that limit first?

## Thesis

Credit growth raises real spending in the short run, but the effect weakens and delinquency sensitivity rises beyond a debt-service threshold. Because borrower groups cross that threshold at different times, aggregate measures understate household fragility.

## Hypotheses

| | Hypothesis | Main test |
| --- | --- | --- |
| H1 | Credit growth raises real spending in the short run, and the effect fades over a measurable horizon | Local projections and a VAR, with a supply instrument |
| H2 | Past a debt-service threshold, extra credit yields diminishing returns on spending and rising delinquency | Threshold regression, regime-split projections, debt recursion |
| H3 | Borrower groups cross the threshold at different times, so aggregates understate fragility | Lead–lag tests and parallel analysis by age and neighborhood income |

Kill conditions for each hypothesis are fixed in [`spec/main_spec.yaml`](spec/main_spec.yaml) before estimation.

## Findings

*To be added as each hypothesis is estimated.*

## Reproduce

Requires Python 3.11+ and a free [FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt         # or: conda env create -f environment.yml
cp .env.example .env                    # then add your FRED API key
make test                               # check the setup
make all                                # data → models → figures → note
```

Run `make help` to list every target.

## Repository layout

```
├── Makefile              # pipeline entry point
├── spec/main_spec.yaml   # main specification, frozen before estimation
├── config/sources.yaml   # every data series and where it comes from
├── data/raw/             # downloads, never edited by hand
├── data/processed/       # cleaned analysis data
├── src/
│   ├── fetch/            # FRED, NY Fed quarterly report, NY Fed income file
│   ├── clean/            # quarterly aggregation, deflating, NY Fed tables, data checks
│   ├── models/           # local projections, VAR, IV, threshold, recursion, factors
│   └── figures/
├── docs/DATA_NOTES.md    # every cleaning choice and known data limit
├── tests/
├── note/                 # research note and theory note (Quarto)
└── outputs/              # figures and tables
```

## Data

FRED (BEA, Federal Reserve Board, BLS series), the New York Fed's *Quarterly Report on Household Debt and Credit*, and the New York Fed's chart data on credit card delinquency by zip-code income quartile. Each download is recorded with its date in `data/raw/MANIFEST.json`, so results are tied to a data vintage. Every cleaning choice, series treatment and known limitation is documented in [`docs/DATA_NOTES.md`](docs/DATA_NOTES.md).

## Future work

Bayesian VAR; long-history threshold on the Fed's older debt-service series (1980–2024); a state panel; delinquency-at-risk quantile models; broader income data.

## Background

This project tests and extends the argument in [my article on household debt](LINK-TO-ARTICLE).
