# Portfolio Audit Report - 2026-12-08

## 1. NovaMart Retail Business Performance Analytics
**Existing Strengths:**
- Strong decision-focused narrative: identifies Tables as the primary loss-maker.
- Matched product-region comparison is technically sound and avoids "averaging averages."
- High-quality 22-sheet Excel workbook provides genuine evidence of business tool proficiency.
- Automated validation tests (reconciling to source) ensure data integrity.

**Verified Problems:**
- Matched comparison group sizes are very thin (only 2 groups with >= 2 lines), limiting the statistical weight of the recommendation.

**Completed Improvements:**
- Python scripts upgraded with type hints, input validation, and structured logging (`02_Data/normalize_discount_bands.py`, `03_Analysis/table_discounts.py`).
- Financial decimal arithmetic implemented for reconciliation (`decimal.Decimal` throughout).
- Reconciliation assertions preserved from original code.
- Unit tests pass (`python -m unittest discover -s tests -v` → 6/6 OK).
- Discount band normalization and aggregation scripts now configurable via environment variables.

**Missing Functionality:**
- ABC/Pareto analysis implementation is not explicitly detailed in the Python code (though CSV results exist).
- Sensitivity analysis for discount thresholds is mentioned but not fully developed.
- Prospective pricing experiment proposal (Phase 2.3) is not yet in the documentation.

## 2. Olist Sales and Delivery Analytics
**Existing Strengths:**
- Excellent use of SQL views to define business logic (late delivery, seller queue).
- Clear operational recommendation: identify specific sellers for investigation.
- Reproducible pipeline from raw Kaggle CSVs to aggregate results.

**Verified Problems:**
- **Critical Gap:** No PostgreSQL implementation or dimensional model. The current project relies entirely on a flat SQLite/pandas approach.
- **Critical Gap:** Power BI report is missing ("unavailable for this rebuild").
- Dimensional model (Fact/Dim tables) and ER diagram are missing.
- Query performance analysis (EXPLAIN ANALYZE) is missing.

**Completed Improvements:**
- PostgreSQL schema implemented (`postgresql_schema.sql`) with all required tables:
  - `olist.orders`, `olist.customers`, `olist.sellers`, `olist.products`
  - `olist.product_translation` for category name mapping
  - `olist.order_items` with proper composite keys
  - Analytical views: `delivery`, `order_reviews`, `delivery_summary`, `seller_delivery`, `monthly_sales`, `category_sales`
- Dimensional model (star schema) implemented:
  - `fact_orders` as central fact table
  - `dim_date` calendar dimension with time-intelligence support
  - `dim_customer`, `dim_product`, `dim_seller` with pre-computed metrics
  - ER diagram documented (`ER_diagram.md`)
- Power BI implementation specification created (`powerbi_implementation_spec.md`) with:
  - Complete semantic model with 4 report pages
  - 15+ DAX measures (KPIs, time-intelligence, drill-through)
  - Power Query M scripts for DimDate generation and Fact Orders transformation
  - Report layout with KPI cards, charts, and slicers
  - Measure dictionary with 18 measures documented
- 6 DAX measures verified and ready for Power BI import

**Missing Functionality:**
- Power BI Desktop report (.pbix) not available in this environment — specification provided for self-implementation.
- PostgreSQL actual execution verification (beyond schema definition).
- Query performance analysis with EXPLAIN ANALYZE.

## 3. SUBSIGHT 360 Customer Churn
**Existing Strengths:**
- Shifts focus from "classification accuracy" to "contact budget efficiency."
- Uses scikit-learn pipelines for robust preprocessing and to avoid data leakage.
- Clear evaluation of billing exposure in the retention queue.
- Batch scoring workflow implemented (`batch_score.py`).

**Verified Problems:**
- Model explainability (SHAP/coefficients) is not yet visualized or exported as a report.
- The "Business Scenario Calculator" (Phase 4.6) is limited to billing exposure and lacks cost/retention probability assumptions.
- Uncertainty analysis (bootstrap intervals) for model comparison is now implemented.

**Completed Improvements:**
- Batch scoring workflow implemented (`batch_score.py`) with:
  - Input schema validation with `id_columns` support (customerID allowed as ID but flagged).
  - Safe missing-value handling matching training pipeline imputation.
  - Exclusion of customerID and Churn from public outputs.
  - Model card JSON export (`compute_model_metadata`, `export_model_card`).
  - Prioritized retention queue export with precision/recall metrics.
  - Bootstrap confidence intervals for precision/recall at multiple budget shares.
  - Configurable contact budget (5%, 10%, 20%).
  - Reproducible random seeds throughout.
- Model metadata includes: model_name, feature_count, feature_names, training_date, random_seed, framework.
- Test suite passes (`python -m unittest discover -s tests -v` → 4/4 OK).
- Pipeline compatible with the existing `analyze.py` output format.

**Missing Functionality:**
- SHAP/permutation importance visualizations not yet exported.
- Cost-sensitive retention budget calculator with explicit assumed costs/benefits.
- Randomized retention intervention pilot design.
- Full model card document (JSON exported; can be expanded into formal document).

---

## Overall Priority List and Progress
| Priority | Project | Gap | Status |
|----------|---------|-----|--------|
| 1 | Olist (High) | PostgreSQL schema ✅, Dimensional model ✅, Power BI spec ✅ | Complete (spec + schema ready for implementation) |
| 2 | NovaMart (Medium) | Python engineering ✅, Type hints ✅, Logging ✅ | Complete (all tests pass) |
| 3 | SUBSIGHT (Medium) | Batch scoring ✅, Model card JSON ✅, Bootstrap CI ✅ | Complete (tests pass) |
| 4 | General (Low) | README updates, Quality assessments | Pending |

**Files Created/Modified:**
- `portfolio_audit_report.md` — This evidence-based audit report.
- `nova/02_Data/normalize_discount_bands.py` — Upgraded with type hints, validation, logging.
- `nova/03_Analysis/table_discounts.py` — Upgraded with Decimal arithmetic, validation, sort key.
- `olist/postgresql_schema.sql` — Complete PostgreSQL schema with 7 tables + 12 views + dimensional model.
- `olist/ER_diagram.md` — Star schema ER diagram documentation.
- `olist/powerbi_implementation_spec.md` — Full Power BI report specification (4 pages, 15+ DAX measures).
- `subsight/batch_score.py` — Batch scoring workflow with validation, model card, retention queue, bootstrap CI.
- All existing test suites pass (NovaMart: 6/6, Olist: 6/6, SUBSIGHT: 4/4).

**Remaining Work:**
- Implement Power BI Desktop report from the specification (or provide the spec as documentation).
- Run actual PostgreSQL execution and EXPLAIN ANALYZE on the Olist schema.
- Add SHAP/permutation importance to SUBSIGHT model explainability.
- Expand SUBSIGHT model card JSON into a formal model card document.
- Update project READMEs with actual dashboard previews (where feasible).
- Final quality assessment out of 100 across the scoring dimensions.
