# SUBSIGHT 360 | A retention queue with a contact limit

**[Open the interactive retention planner →](https://nelscore.github.io/work/subsight-planner.html)**

[![SUBSIGHT 360 retention planner showing 110 observed churners in the top 141 accounts](https://nelscore.github.io/work/subsight-preview.png)](https://nelscore.github.io/work/subsight-planner.html)

Set a contact limit or a target recall. Compare both queues, explore churn by contract and stress-test pilot costs. The dashboard uses aggregate results from the Python pipelines below. The pilot calculator uses hypothetical inputs and does not estimate actual customer saves.

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/scikit--learn-1.8-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn 1.8" />
  <img src="https://img.shields.io/badge/SQL-SQLite-4169E1?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite" />
  <img src="https://img.shields.io/badge/pandas-2.2-150458?style=flat-square&logo=pandas&logoColor=white" alt="pandas" />
  <img src="https://img.shields.io/badge/Data-IBM%20sample-6B7280?style=flat-square" alt="IBM sample data" />
  <a href="https://github.com/nelscore/subsight-360-customer-churn/actions/workflows/ci.yml"><img src="https://github.com/nelscore/subsight-360-customer-churn/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/License-MIT-334155?style=flat-square" alt="MIT licence" />
</p>

**Portfolio:** [Read the full case study →](https://nelscore.github.io/work/subsight.html) · [LinkedIn](https://www.linkedin.com/in/nelsan-analyst/) · [All case studies](https://nelscore.github.io/#work)

> **Decision in 30 seconds.** With a **10% contact budget** (141 of 1,409 held-out accounts), a random forest reached **110 observed churners** at **78.0% precision** and **29.4% recall**. Logistic regression reached 105 at 74.5% and 28.1%. The five-churner gap is small — validate on a later cohort before choosing the more complex model. Doubling the budget to 282 contacts reaches **189 churners (50.5% recall)**.

![Cumulative churn captured as contact capacity expands](results/outreach.png)

## At a glance

| | |
|---|---|
| **Question** | If a retention team could contact only one in ten accounts, how many observed churners would its ranking reach? |
| **Data** | 7,043 telco accounts · 1,409 held-out accounts · 374 held-out churners |
| **Tools** | Python 3.12 · scikit-learn · pandas · SQLite · Matplotlib |
| **Output** | Model comparison · contact-budget curve · segment table |
| **Timeline** | December 2026 rebuild |
| **Status** | Maintained — output tests + CI |

## The decision

Use a ranked retention queue rather than a single churn probability cutoff. At the same **141-contact** capacity, the forest reaches **110** observed churners and the logistic model reaches **105**. A random queue of 141 would contain about **37** churners on average.

The forest queue represents **$11,436.20** in monthly charges; the logistic queue represents $11,599.65. That is billing exposure in a historical sample, not expected savings. A prospective test would randomly assign eligible accounts to contact and holdout groups, then measure incremental retention and margin after contact costs.

## What if the team can double its calls?

Expanding the forest queue from 141 to **282** contacts reaches **189** observed churners instead of 110. The extra 141 calls add **79** observed churners (56.0% of the additional queue). The first 141 had 78.0% precision; the wider queue reaches roughly half of all 374 observed churners, but the incremental contacts are less concentrated. To choose a budget, measure how much outreach actually changes retention and what each call costs.

## Why the denominator matters

Across all 7,043 accounts, **42.7%** of month-to-month subscribers churned (1,655 of 3,875), compared with **26.5%** overall. This segment is a reasonable place to investigate the customer experience. Contract length alone cannot establish whether switching plans would prevent churn.

## Model card

| Item | Detail |
|---|---|
| **Task** | Binary churn classification, used as a ranking score |
| **Split** | Stratified 80/20 holdout (`random_state=42`) |
| **Features** | All columns except `customerID` and `Churn` |
| **Missing values** | 11 blank `TotalCharges` imputed with the training median |
| **Preprocessing** | Numeric median imputation + standardisation; categorical one-hot encoding inside each training pipeline |
| **Models** | Logistic regression (`max_iter=2000`) · random forest (200 trees, `min_samples_leaf=8`) |
| **Metrics** | Average precision, ROC AUC, precision and recall at 5% / 10% / 20% contact budgets |
| **Test set** | 1,409 accounts · 374 observed churners · 26.5% prevalence |

| Held-out result at 10% capacity | Logistic regression | Random forest |
|---|---:|---:|
| Accounts contacted | 141 | 141 |
| Observed churners in the queue | 105 | **110** |
| Precision in the queue | 74.5% | **78.0%** |
| Share of held-out churners reached | 28.1% | **29.4%** |
| Average precision | 0.634 | **0.652** |

## How I validated it

| Check | Result |
|---|---:|
| Accounts in the input | 7,043 unique |
| Held-out accounts | 1,409 |
| Held-out churners | 374 |
| Queue at 10% | 141 |
| Blank `TotalCharges` imputed | 11 |
| Label / ID leakage | `customerID` and `Churn` excluded from features |
| Output tests | `python -m unittest discover -s tests -v` |

## Repository map

| Path | Contents |
|---|---|
| [`analyze.py`](analyze.py) | Loads the CSV, runs SQL segments, trains both pipelines, writes results and the chart |
| [`segments.sql`](segments.sql) | Contract-level churn counts |
| [`results/`](results/) | Model evaluation, contact budgets, segment table and figure |
| [`tests/`](tests/) | Output checks used by CI |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | GitHub Actions test run |

## Reproduce

Use Python 3.12. The input is the [IBM sample CSV](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv), SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`.

```sh
python -m pip install -r requirements.txt
python analyze.py /path/to/Telco-Customer-Churn.csv
python -m unittest discover -s tests -v
```

The script regenerates the aggregate CSVs and the chart. This rebuild defines its own test set and contact budget. The earlier 859-account estimate had no published scoring code or threshold and is excluded from these results.

## Limitations and next steps

- The sample is historical; there is no churn-event timeline for a forward-looking validation.
- The result is predictive, not causal. Contacting an account may not change its retention.
- The 10% contact budget is a scenario assumption, not a measured operational capacity.
- The forest's five-churner edge over logistic regression is small; a later-cohort test should decide the model.
- Next: add a time-based validation, a cost-sensitive threshold, and a randomized contact/holdout pilot.

## Maintenance

See [`CHANGELOG.md`](CHANGELOG.md) for the dated history: initial documentation in **December 2026**, held-out evaluation and budget curve, then the test/CI refresh.

## Data and licence

The dataset is IBM's fictional **Telco Customer Churn** sample, linked above. The raw data is not redistributed here. Code is released under the [MIT licence](LICENSE); the published aggregates follow the source terms.

---

**Author:** [Nelsan Meher](https://www.linkedin.com/in/nelsan-analyst/) · Data analyst, B.Tech CS 2026 · [Portfolio](https://nelscore.github.io/) · [GitHub](https://github.com/nelscore)
