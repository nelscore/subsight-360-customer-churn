# SUBSIGHT 360 customer churn

Which customer segments had the highest churn, and how much monthly billing was associated with the highest-risk accounts?

## Findings

| Measure | Result |
| --- | ---: |
| Telecom accounts analyzed | 7,043 |
| Overall churn | 26.5% |
| Month-to-month customer churn | 42.7% |
| Accounts in the highest-risk group | 859 |
| Monthly charges across that group | $65,959 |

Month-to-month churn exceeded the overall rate by 16.2 percentage points. The billing figure measures exposure. Actual retained revenue depends on which customers stay after an intervention.

## Approach

I created customer segment views in SQLite, used logistic regression and random forest models in Python to estimate churn risk, and modeled revenue under different retention assumptions.

## Project materials

This repository currently contains the project summary. The original model code, SQL views and evaluation outputs are pending publication.
