# SUBSIGHT 360 | A retention queue with a contact limit

If a retention team could contact only one in ten accounts, how many observed churners would its ranking reach? This study uses IBM's fictional telco sample to compare two rankings at the same outreach capacity.

![Cumulative churn captured as contact capacity expands](results/outreach.png)

| Held-out result | Logistic regression | Random forest |
|---|---:|---:|
| Accounts contacted in a simulated queue | 141 | 141 |
| Observed churners in that queue | 105 | 110 |
| Precision in the queue | 74.5% | 78.0% |
| Share of all held-out churners reached | 28.1% | 29.4% |
| Average precision | 0.634 | 0.652 |

The test set contains 1,409 accounts, including 374 observed churners. A random queue of 141 would contain about 37 churners on average. The forest found five more than logistic regression on this split. That small difference warrants another evaluation on a later cohort before choosing the more complex model.

## What if the team can double its calls?

Expanding the forest queue from 141 to 282 contacts reaches 189 observed churners instead of 110. The extra 141 calls add 79 observed churners (56.0% of the additional queue). The first 141 had 78.0% precision. The wider queue reaches roughly half of all 374 observed churners, but the incremental contacts are less concentrated. To choose a budget, measure how much outreach actually changes retention and what each call costs. [Compare both models at three budgets](results/contact_budgets.csv)

## Why the denominator matters

Across all 7,043 accounts, 42.7% of month-to-month subscribers churned (1,655 of 3,875), compared with 26.5% overall. This segment is a reasonable place to investigate the customer experience. Contract length alone cannot establish whether switching plans would prevent churn.

The forest queue represents $11,436.20 in monthly charges. This is billing exposure in a historical sample. A prospective test would randomly assign eligible accounts to contact and holdout groups, then measure incremental retention and margin after contact costs.

## Model and checks

A fixed stratified 80/20 split keeps the test labels out of training. Customer ID and the churn label are excluded from features. Eleven blank total-charge values are imputed using the training median. Categorical variables are one-hot encoded inside each training pipeline. The contact budget is an explicit scenario assumption. The sample has no churn-event timeline for a forward-looking validation.

[Segmentation SQL](segments.sql) · [Contract-level counts](results/contract_churn.csv) · [Model evaluation](results/evaluation.csv) · [Analysis code](analyze.py)

## Reproduce

Use Python 3.12. The input is the [IBM sample CSV](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv), SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`.

```sh
python -m pip install -r requirements.txt
python analyze.py /path/to/Telco-Customer-Churn.csv
```

The script regenerates the two aggregate CSV files and the chart. This rebuild defines its own test set and contact budget. The earlier 859-account estimate had no published scoring code or threshold and is excluded from these results.
