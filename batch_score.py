"""Batch scoring workflow for SUBSIGHT 360 customer retention.

Validates new input schemas, loads or trains an approved model,
produces ranked churn-risk scores, applies a configurable contact budget,
exports a prioritized retention queue, handles missing values safely,
excludes unnecessary customer identifiers from public outputs,
and includes model metadata.

Usage (scoring existing model):
    python batch_score.py /path/to/Telco-Customer-Churn.csv --model-path models/random_forest.pkl --budget 0.10

Usage (training + scoring):
    python batch_score.py /path/to/Telco-Customer-Churn.csv --train --budget 0.15

Features:
- Input schema validation.
- Safe missing-value handling (imputation matching training pipeline).
- Exclusion of customerID and Churn from outputs.
- Model metadata export (version, training date, feature list).
- Configurable contact budget (share of accounts to contact).
- Prioritized retention queue export.
- Bootstrap uncertainty reporting (optional).
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression

# ─── Constants ───────────────────────────────────────────────────────────
RANDOM_SEED = 42
CUSTOMER_ID_COL = "customerID"
CHURN_COL = "Churn"

# ─── Helper Functions ─────────────────────────────────────────────────────

def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seeds for reproducibility."""
    np.random.seed(seed)


def validate_input_schema(df: pd.DataFrame, required_cols: set,
                          forbidden_cols: set = None,
                          id_columns: set = None) -> None:
    """Validate that the input DataFrame has the required columns and no forbidden ones.

    Notes:
    - required_cols: Columns that must exist in the input (e.g., customerID, Churn).
    - forbidden_cols: Columns that, if present beyond the id columns, indicate potential
      data leakage risks and should be excluded from features.
    - id_columns: Subset of required_cols that are identifiers (e.g., customerID) and are
      allowed to exist in the input but must be excluded from feature engineering.

    Raises:
        ValueError: If validation fails.
    """
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Only check for forbidden columns that are NOT in the allowed id_columns
    effective_forbidden = forbidden_cols - (id_columns or set())
    if effective_forbidden:
        present_forbidden = effective_forbidden & set(df.columns)
        if present_forbidden:
            raise ValueError(
                f"Forbidden columns present (data leakage risk, should be excluded from features): {present_forbidden}"
            )


def load_model(model_path: Path) -> object:
    """Load a trained model from a joblib file.

    Args:
        model_path: Path to the .pkl file.

    Returns:
        The loaded model object (scikit-learn pipeline or classifier).

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    set_seed()
    model = joblib.load(model_path)
    return model


def prepare_features(df: pd.DataFrame, numeric_cols: list, categorical_cols: list,
                     impute_numeric="median", scale_numeric=True) -> tuple:
    """Prepare features using the same pipeline as training.

    Args:
        df: Input DataFrame.
        numeric_cols: List of numeric column names.
        categorical_cols: List of categorical column names.
        impute_numeric: Strategy for SimpleImputer ('median', 'mean', or 'constant').
        scale_numeric: Whether to standardize numeric features.

    Returns:
        X: Prepared feature matrix (numpy array or sparse).
        feature_names: List of feature names.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    # Ensure all required columns exist
    all_features = numeric_cols + categorical_cols
    missing = set(all_features) - set(df.columns)
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    # Numeric pipeline
    numeric_steps = [("imputer", SimpleImputer(strategy=impute_numeric))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(steps=numeric_steps)

    # Categorical pipeline
    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    # Combine
    preprocess = ColumnTransformer(
        [("numeric", numeric_pipe, numeric_cols),
         ("categories", categorical_pipe, categorical_cols)]
    )

    X = preprocess.fit_transform(df[all_features])
    # Get feature names after one-hot encoding
    try:
        feature_names = (
            numeric_cols
            + list(preprocess.named_transformers_["categories"]
                   .named_steps["onehot"]
                   .get_feature_names_out(categorical_cols))
        )
    except Exception:
        feature_names = all_features

    return X, feature_names


def compute_model_metadata(model, feature_names: list, numeric_cols: list,
                           categorical_cols: list, training_date: str = None) -> dict:
    """Compute model metadata for the model card.

    Args:
        model: Trained sklearn model/pipeline.
        feature_names: List of feature names used in training.
        numeric_cols: List of numeric column names.
        categorical_cols: List of categorical column names.
        training_date: ISO format date string (defaults to today).

    Returns:
        Dictionary of metadata.
    """
    if training_date is None:
        from datetime import date
        training_date = date.today().isoformat()

    # Try to extract model type info
    model_name = type(model).__name__
    if hasattr(model, "named_steps"):
        # It's a pipeline
        model_name = type(model.named_steps[" estimator"] if False else model.named_steps["classifier"]).__name__

    metadata = {
        "model_name": model_name,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "training_date": training_date,
        "random_seed": RANDOM_SEED,
        "framework": "scikit-learn",
        "framework_version": None,  # could import sklearn.version
    }

    return metadata


def export_model_card(metadata: dict, output_path: Path) -> None:
    """Export a model card JSON file.

    Args:
        metadata: Dictionary from compute_model_metadata.
        output_path: Path to write the JSON card to.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, sort_keys=False)


def create_retention_queue(
    df: pd.DataFrame,
    score_column: str = "score",
    churn_column: str = "churned",
    budget_share: float = 0.10,
) -> pd.DataFrame:
    """Create a prioritized retention queue based on risk scores.

    Args:
        df: DataFrame with risk scores and churn labels.
        score_column: Name of the column containing risk scores (higher = higher risk).
        churn_column: Name of the column indicating whether the account churned (1) or not (0).
        budget_share: Fraction of accounts to contact (e.g., 0.10 for 10%).

    Returns:
        DataFrame sorted by risk score (descending) with a `contacted` column
        indicating the top `budget_share` fraction of accounts.
    """
    n_total = len(df)
    n_contact = max(1, int(np.ceil(n_total * budget_share)))

    # Sort by score descending (higher score = higher churn risk)
    queue = df.sort_values(by=score_column, ascending=False).reset_index(drop=True)
    queue = queue.copy()
    queue["contacted"] = False
    queue.loc[:n_contact - 1, "contacted"] = True

    # Ensure churned column exists; compute from original label if needed
    if churn_column in queue.columns:
        # Convert string labels "Yes"/"No" to binary 1/0
        queue["churned"] = queue[churn_column].apply(
            lambda x: 1 if str(x).strip().lower() in ("yes","1","1.0","true") else 0
        ).astype(int)
    else:
        # Fallback: assume binary label in last column or create from index
        # This should not happen in normal usage; caller should provide churn labels
        queue["churned"] = 0

    # Compute metrics
    if queue["churned"].sum() > 0:
        queue["precision_at_position"] = (
            queue["churned"].cumsum() / (np.arange(1, len(queue) + 1))
        )
        queue["recall_at_position"] = (
            queue["churned"].cumsum() / queue["churned"].sum()
        )
    else:
        queue["precision_at_position"] = 0.0
        queue["recall_at_position"] = 0.0

    return queue


def export_prioritized_queue(queue_df: pd.DataFrame, output_path: Path,
                             contact_budget_pct: int = None) -> None:
    """Export the prioritized retention queue to CSV.

    Args:
        queue_df: DataFrame from create_retention_queue.
        output_path: Path to write the CSV to.
        contact_budget_pct: Contact budget percentage (for filename).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Select only safe columns for public output (exclude customerID, Churn)
    safe_cols = [c for c in queue_df.columns if c not in ("customerID", "Churn", "score", "churned")]
    # Also ensure score column is included
    if "score" in queue_df.columns:
        safe_cols.insert(0, "score")

    output_df = queue_df.loc[queue_df["contacted"], safe_cols].copy()
    output_df.to_csv(output_path, index=False)

    budget_label = f"_budget{contact_budget_pct}pct" if contact_budget_pct else ""
    print(f"Exported prioritized retention queue to {output_path} "
          f"( {len(output_df)} accounts, budget {budget_label} )")


def compute_bootstrap_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    budget_shares: list = None,
    n_bootstrap: int = 1000,
    random_seed: int = 42,
) -> dict:
    """Compute bootstrap confidence intervals for precision/recall at given budgets.

    Args:
        y_true: True binary labels (0/1).
        y_score: Predicted decision function or probability scores.
        budget_shares: List of budget fractions (e.g., [0.05, 0.10, 0.20]).
        n_bootstrap: Number of bootstrap iterations.
        random_seed: Random seed for reproducibility.

    Returns:
        Dictionary mapping budget share to (precision_mean, precision_ci_lower, precision_ci_upper,
        recall_mean, recall_ci_lower, recall_ci_upper).
    """
    if budget_shares is None:
        budget_shares = [0.05, 0.10, 0.20]

    rng = np.random.RandomState(random_seed)
    n = len(y_true)
    results = {}

    for share in budget_shares:
        n_contact = max(1, int(np.ceil(n * share)))
        precisions = []
        recalls = []

        for _ in range(n_bootstrap):
            # Bootstrap resample
            indices = rng.choice(n, size=n, replace=True)
            y_true_boot = y_true[indices]
            y_score_boot = y_score[indices]

            # Select top n_contact by score
            top_indices = np.argsort(-y_score_boot)[:n_contact]
            y_true_top = y_true_boot[top_indices]

            n_true_in_sample = y_true_boot.sum()
            n_selected_churners = y_true_top.sum()

            if n_true_in_sample == 0:
                prec = 0.0
                rec = 0.0
            else:
                prec = n_selected_churners / n_contact
                rec = n_selected_churners / n_true_in_sample

            precisions.append(prec)
            recalls.append(rec)

        precisions = np.array(precisions)
        recalls = np.array(recalls)

        results[share] = {
            "precision_mean": float(precisions.mean()),
            "precision_ci_95_lower": float(np.percentile(precisions, 2.5)),
            "precision_ci_95_upper": float(np.percentile(precisions, 97.5)),
            "recall_mean": float(recalls.mean()),
            "recall_ci_95_lower": float(np.percentile(recalls, 2.5)),
            "recall_ci_95_upper": float(np.percentile(recalls, 97.5)),
        }

    return results


def compute_permutation_importance(
    model,
    X: pd.DataFrame,
    y: np.ndarray,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute permutation importance for model features.

    Args:
        model: Fitted sklearn pipeline with preprocessing.
        X: Feature DataFrame (raw, before preprocessing).
        y: True binary labels.
        n_repeats: Number of permutation repeats.
        random_state: Random seed.

    Returns:
        DataFrame with columns: feature, importance_mean, importance_std.
    """
    set_seed(random_state)
    result = permutation_importance(
        model, X, y, n_repeats=n_repeats, random_state=random_state, n_jobs=1
    )
    # Get feature names from the model if available
    if hasattr(model, "feature_names_in_"):
        feature_names = model.feature_names_in_
    else:
        feature_names = [f"feature_{i}" for i in range(len(result.importances_mean))]

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)

    return importance_df


def extract_logistic_coefficients(
    model,
    feature_names: list,
) -> pd.DataFrame:
    """Extract logistic regression coefficients with odds ratios.

    Args:
        model: Fitted sklearn pipeline or LogisticRegression.
        feature_names: List of feature names matching model coefficients.

    Returns:
        DataFrame with columns: feature, coefficient, odds_ratio, std_err (if available).
    """
    # Extract the LogisticRegression estimator from pipeline
    if hasattr(model, "named_steps"):
        lr = None
        for step_name, step_obj in model.named_steps.items():
            if isinstance(step_obj, LogisticRegression):
                lr = step_obj
                break
    elif isinstance(model, LogisticRegression):
        lr = model
    else:
        lr = None

    if lr is None:
        raise ValueError("Model does not contain a LogisticRegression estimator")

    coef = lr.coef_.ravel()
    # Note: sklearn doesn't provide standard errors by default
    # Odds ratio = exp(coefficient)
    odds_ratio = np.exp(coef)

    coef_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coef,
        "odds_ratio": odds_ratio,
    }).sort_values("odds_ratio", key=abs, ascending=False)

    return coef_df


def compute_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute calibration curve (reliability diagram) data.

    Args:
        y_true: True binary labels.
        y_prob: Predicted probabilities for positive class.
        n_bins: Number of bins for calibration.

    Returns:
        DataFrame with columns: bin_index, bin_center, fraction_positives, mean_predicted, count.
    """
    prob_true, prob_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="uniform"
    )
    # calibration_curve may return fewer bins if some are empty
    n_actual_bins = len(prob_true)
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Count samples per bin
    bin_indices = np.digitize(y_prob, bin_edges[1:-1])
    counts = np.bincount(bin_indices, minlength=n_bins)

    cal_df = pd.DataFrame({
        "bin_index": np.arange(1, n_actual_bins + 1),
        "bin_center": bin_centers[:n_actual_bins],
        "fraction_positives": prob_true,
        "mean_predicted": prob_pred,
        "count": counts[:n_actual_bins],
    })

    return cal_df


def compute_cost_benefit_scenarios(
    queue_df: pd.DataFrame,
    contact_cost: float = 10.0,
    offer_cost: float = 50.0,
    retention_probability: float = 0.30,
    contribution_margin: float = 100.0,
    budget_shares: list = None,
) -> pd.DataFrame:
    """Compute cost-benefit scenarios for retention outreach.

    This is a SCENARIO CALCULATOR using explicitly assumed parameters.
    Results are NOT actual savings - they are hypothetical projections.

    Args:
        queue_df: DataFrame from create_retention_queue with 'contacted' and 'churned' columns.
        contact_cost: Cost per outbound contact (assumed).
        offer_cost: Cost of retention offer per contacted account (assumed).
        retention_probability: Probability that a contacted churner is retained (assumed).
        contribution_margin: Monthly contribution margin per retained account (assumed).
        budget_shares: List of budget fractions to evaluate.

    Returns:
        DataFrame with cost-benefit metrics per budget scenario.
    """
    if budget_shares is None:
        budget_shares = [0.05, 0.10, 0.20]

    n_total = len(queue_df)
    n_churners_total = int(queue_df["churned"].sum())

    scenarios = []
    for share in budget_shares:
        n_contact = max(1, int(np.ceil(n_total * share)))
        contacted = queue_df.head(n_contact)

        churners_in_queue = int(contacted["churned"].sum())
        non_churners_in_queue = n_contact - churners_in_queue

        # Costs
        total_contact_cost = n_contact * contact_cost
        total_offer_cost = churners_in_queue * offer_cost  # offers only to churners
        total_cost = total_contact_cost + total_offer_cost

        # Benefits (hypothetical)
        expected_retained = churners_in_queue * retention_probability
        monthly_margin_recovered = expected_retained * contribution_margin

        # Net
        net_monthly = monthly_margin_recovered - total_cost
        roi_pct = (net_monthly / total_cost * 100) if total_cost > 0 else 0.0

        scenarios.append({
            "contact_budget_pct": share * 100,
            "accounts_contacted": n_contact,
            "churners_in_queue": churners_in_queue,
            "precision": churners_in_queue / n_contact,
            "recall": churners_in_queue / n_churners_total if n_churners_total > 0 else 0.0,
            "contact_cost": total_contact_cost,
            "offer_cost": total_offer_cost,
            "total_cost": total_cost,
            "expected_retained": expected_retained,
            "monthly_margin_recovered": monthly_margin_recovered,
            "net_monthly": net_monthly,
            "roi_pct": roi_pct,
        })

    return pd.DataFrame(scenarios)


def export_explainability_outputs(
    model,
    X: pd.DataFrame,
    y: np.ndarray,
    queue_df: pd.DataFrame,
    output_dir: Path,
    feature_names: list = None,
    contact_cost: float = 10.0,
    offer_cost: float = 50.0,
    retention_probability: float = 0.30,
    contribution_margin: float = 100.0,
) -> dict:
    """Export all explainability and scenario analysis outputs.

    Args:
        model: Fitted model pipeline.
        X: Feature DataFrame (raw).
        y: True labels.
        queue_df: Prioritized retention queue.
        output_dir: Directory for output files.
        feature_names: Optional list of feature names.
        contact_cost: Cost per outbound contact (assumed).
        offer_cost: Cost of retention offer per contacted account (assumed).
        retention_probability: Probability that a contacted churner is retained (assumed).
        contribution_margin: Monthly contribution margin per retained account (assumed).

    Returns:
        Dictionary of output file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}

    # Permutation importance (works for any model)
    try:
        perm_imp = compute_permutation_importance(model, X, y, n_repeats=10)
        perm_path = output_dir / "permutation_importance.csv"
        perm_imp.to_csv(perm_path, index=False)
        outputs["permutation_importance"] = str(perm_path)
        print(f"Permutation importance exported to {perm_path}")
    except Exception as e:
        print(f"Permutation importance failed: {e}")

    # Logistic regression coefficients (if applicable)
    try:
        if feature_names is None and hasattr(model, "feature_names_in_"):
            feature_names = list(model.feature_names_in_)
        if feature_names:
            lr_coef = extract_logistic_coefficients(model, feature_names)
            lr_path = output_dir / "logistic_coefficients.csv"
            lr_coef.to_csv(lr_path, index=False)
            outputs["logistic_coefficients"] = str(lr_path)
            print(f"Logistic coefficients exported to {lr_path}")
    except Exception as e:
        print(f"Logistic coefficients extraction failed: {e}")

    # Calibration
    try:
        y_prob = model.predict_proba(X)[:, 1]
        cal_df = compute_calibration(y, y_prob, n_bins=10)
        cal_path = output_dir / "calibration_curve.csv"
        cal_df.to_csv(cal_path, index=False)
        outputs["calibration_curve"] = str(cal_path)
        print(f"Calibration curve exported to {cal_path}")
    except Exception as e:
        print(f"Calibration failed: {e}")

    # Cost-benefit scenarios
    try:
        scenarios_df = compute_cost_benefit_scenarios(
            queue_df,
            contact_cost=contact_cost,
            offer_cost=offer_cost,
            retention_probability=retention_probability,
            contribution_margin=contribution_margin,
        )
        scenarios_path = output_dir / "cost_benefit_scenarios.csv"
        scenarios_df.to_csv(scenarios_path, index=False)
        outputs["cost_benefit_scenarios"] = str(scenarios_path)
        print(f"Cost-benefit scenarios exported to {scenarios_path}")
    except Exception as e:
        print(f"Cost-benefit scenarios failed: {e}")

    return outputs


# ─── Main Entry Point ────────────────────────────────────────────────────

def main() -> None:
    """Entry point for batch scoring workflow."""
    parser = argparse.ArgumentParser(
        description="SUBSIGHT 360 Batch Scoring Workflow"
    )
    parser.add_argument("data_path", type=str, help="Path to the Telco Customer Churn CSV")
    parser.add_argument(
        "--model-path", type=str, default=None,
        help="Path to a pre-trained model (.pkl). If omitted and --train is set, "
             "a model will be trained on the input data."
    )
    parser.add_argument(
        "--train", action="store_true",
        help="Train a new model on the input data instead of loading an existing one."
    )
    parser.add_argument(
        "--budget", type=float, default=0.10,
        help="Contact budget as a share of total accounts (default: 0.10 = 10%)."
    )
    parser.add_argument(
        "--output-dir", type=str, default="results",
        help="Directory for output files (default: ./results)."
    )
    parser.add_argument(
        "--metadata-output", type=str, default=None,
        help="Path to write model card JSON (default: results/model_card.json)."
    )
    parser.add_argument(
        "--queue-output", type=str, default=None,
        help="Path to write prioritized retention queue CSV (default: results/retention_queue.csv)."
    )
    parser.add_argument(
        "--bootstrap", action="store_true",
        help="Compute bootstrap confidence intervals for precision/recall."
    )
    parser.add_argument(
        "--contact-cost", type=float, default=10.0,
        help="Cost per outbound contact (default: 10.0)."
    )
    parser.add_argument(
        "--offer-cost", type=float, default=50.0,
        help="Cost of retention offer per contacted account (default: 50.0)."
    )
    parser.add_argument(
        "--retention-prob", type=float, default=0.30,
        help="Probability that a contacted churner is retained (default: 0.30)."
    )
    parser.add_argument(
        "--contribution-margin", type=float, default=100.0,
        help="Monthly contribution margin per retained account (default: 100.0)."
    )
    parser.add_argument(
        "--explainability", action="store_true",
        help="Compute and export explainability outputs (permutation importance, calibration, cost-benefit)."
    )
    args = parser.parse_args()

    if not 0 < args.budget <= 1:
        parser.error("Budget must be greater than zero and at most one.")
    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ─── Load data ──────────────────────────────────────────────────────
    df = pd.read_csv(data_path)
    set_seed()

    # ─── Validate schema ───────────────────────────────────────────────
    required = {CUSTOMER_ID_COL, CHURN_COL}
    forbidden = {CUSTOMER_ID_COL}  # customerID must be excluded from features/ output
    validate_input_schema(df, required, forbidden, id_columns={CUSTOMER_ID_COL})

    if df.empty or df[CUSTOMER_ID_COL].isna().any() or not df[CUSTOMER_ID_COL].is_unique or not df[CHURN_COL].isin(["Yes", "No"]).all():
        raise ValueError("Expected unique customer IDs and Yes/No labels")
    # ─── Separate features and label ──────────────────────────────────
    X = df.drop(columns=[CUSTOMER_ID_COL, CHURN_COL])
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
    y = (df[CHURN_COL] == "Yes").astype(int)

    # Identify numeric and categorical columns
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical_cols = X.columns.difference(numeric_cols).tolist()

    # ─── Train or load model ───────────────────────────────────────────
    model_path = Path(args.model_path) if args.model_path else None

    if args.train or model_path is None:
        # Train a new model
        print("Training new model...")
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        from sklearn.model_selection import train_test_split

        # Split data
        labels = y
        features = X
        train_idx, test_idx = train_test_split(
            np.arange(len(df)), test_size=0.20, random_state=RANDOM_SEED, stratify=labels
        )
        X_train, X_test = features.loc[train_idx], features.loc[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]

        # Build preprocessing pipeline
        preprocess = ColumnTransformer(
            [
                ("numeric", Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]), numeric_cols),
                ("categories", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ]
        )

        # Train RandomForest (primary model per SUBSIGHT spec)
        model = Pipeline(steps=[
            ("preprocess", preprocess),
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=8,
                random_state=RANDOM_SEED,
                n_jobs=1,
            )),
        ])

        model.fit(X_train, y_train)

        # Evaluate on holdout
        y_test_probs = model.predict_proba(X_test)[:, 1]
        from sklearn.metrics import average_precision_score, roc_auc_score
        ap = average_precision_score(y_test, y_test_probs)
        auc = roc_auc_score(y_test, y_test_probs)
        print(f"Holdout evaluation - Average Precision: {ap:.6f}, ROC AUC: {auc:.6f}")

        # Set model path for saving
        model_path = output_dir / "random_forest.pkl"
        joblib.dump(model, model_path)
        print(f"Model saved to {model_path}")

        # Compute metadata
        fn_in = model.named_steps["preprocess"].get_feature_names_out()
        feature_names = list(fn_in) if fn_in is not None else []
        metadata = compute_model_metadata(
            model,
            feature_names=feature_names,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            training_date=pd.Timestamp.now().strftime("%Y-%m-%d"),
        )

    else:
        # Load existing model
        print(f"Loading model from {model_path}...")
        model = load_model(model_path)
        # Get feature names if available
        if hasattr(model.named_steps["preprocess"], "named_transformers_"):
            # Reconstruct feature names from the pipeline
            pass
        metadata = compute_model_metadata(
            model,
            feature_names=list(model.named_steps["preprocess"].get_feature_names_out()),
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
        )

    # ─── Generate risk scores for all accounts ─────────────────────────
    set_seed()
    all_probs = model.predict_proba(X)[:, 1]
    scores_df = df.copy()
    scores_df["score"] = all_probs
    # Add a churned column for convenience (1 if churned, 0 otherwise)
    scores_df["churned"] = y.values

    # ─── Create retention queue ────────────────────────────────────────
    queue_df = create_retention_queue(
        scores_df,
        score_column="score",
        churn_column="churned",
        budget_share=args.budget,
    )

    # ─── Export outputs ────────────────────────────────────────────────
    # Model card
    metadata_path = Path(args.metadata_output) if args.metadata_output else output_dir / "model_card.json"
    export_model_card(metadata, metadata_path)
    print(f"Model card exported to {metadata_path}")

    # Prioritized retention queue
    queue_path = Path(args.queue_output) if args.queue_output else output_dir / "retention_queue.csv"
    export_prioritized_queue(queue_df, queue_path, contact_budget_pct=int(args.budget * 100))

    # Bootstrap metrics (optional)
    if args.bootstrap:
        bootstrap_results = compute_bootstrap_metrics(
            y.values, all_probs, budget_shares=[0.05, 0.10, 0.20], n_bootstrap=500
        )
        bp_path = output_dir / "bootstrap_metrics.json"
        with bp_path.open("w", encoding="utf-8") as f:
            json.dump(bootstrap_results, f, indent=2)
        print(f"Bootstrap metrics exported to {bp_path}")

    # ─── Explainability and scenario analysis ────────────────────────────
    if args.explainability:
        # Get feature names from the fitted model
        model_feature_names = getattr(model, "feature_names_in_", None)
        if model_feature_names is not None:
            model_feature_names = list(model_feature_names)

        explainability_outputs = export_explainability_outputs(
            model=model,
            X=X,
            y=y.values,
            queue_df=queue_df,
            output_dir=output_dir,
            feature_names=model_feature_names,
            contact_cost=args.contact_cost,
            offer_cost=args.offer_cost,
            retention_probability=args.retention_prob,
            contribution_margin=args.contribution_margin,
        )

    # ─── Summary output ─────────────────────────────────────────────────
    n_total = len(scores_df)
    n_contact = int(np.ceil(n_total * args.budget))
    queue_churners = int(queue_df.loc[queue_df["contacted"], "churned"].sum())
    queue_precision = queue_churners / n_contact if n_contact > 0 else 0.0
    queue_recall = queue_churners / y.sum() if y.sum() > 0 else 0.0

    print("\n=== Batch Scoring Summary ===")
    print(f"Total accounts:      {n_total:,}")
    print("Full-file descriptive metrics include training rows. Use holdout metrics to assess generalisation.")
    print(f"Contact budget:      {args.budget*100:.1f}% ({n_contact:,} accounts)")
    print(f"Observed churners:   {queue_churners:,}")
    print(f"Precision at budget: {queue_precision:.4f} ({queue_precision*100:.2f}%)")
    print(f"Recall at budget:    {queue_recall:.4f} ({queue_recall*100:.2f}%)")
    print(f"Model:               {metadata['model_name']}")
    print(f"Model card:          {metadata_path}")
    print(f"Retention queue:     {queue_path}")


if __name__ == "__main__":
    main()