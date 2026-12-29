"""Run: python analyze.py path/to/Telco-Customer-Churn.csv"""
import hashlib
import sqlite3
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

root = Path(__file__).resolve().parent
out = root / "results"
out.mkdir(exist_ok=True)
source = Path(sys.argv[1])
data = pd.read_csv(source)
assert len(data) == 7043 and data.customerID.is_unique
assert set(data.Churn) == {"Yes", "No"}
data["TotalCharges"] = pd.to_numeric(data.TotalCharges, errors="coerce")
with sqlite3.connect(":memory:") as db:
    data.to_sql("accounts", db, index=False)
    db.executescript((root / "segments.sql").read_text())
    segments = pd.read_sql("SELECT * FROM contract_churn ORDER BY churn_rate DESC", db)
segments.to_csv(out / "contract_churn.csv", index=False)
labels = data.Churn.eq("Yes").astype(int)
features = data.drop(columns=["customerID", "Churn"])
train, test = train_test_split(data.index, test_size=0.20, random_state=42, stratify=labels)
numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
categorical = features.columns.difference(numeric)
metrics = []
rankings = {}
for name, estimator in [
    ("Logistic regression", LogisticRegression(max_iter=2000, random_state=42)),
    ("Random forest", RandomForestClassifier(n_estimators=200, min_samples_leaf=8, random_state=42, n_jobs=1)),
]:
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    model = make_pipeline(preprocess, estimator)
    model.fit(features.loc[train], labels.loc[train])
    if name == "Random forest":
        pd.DataFrame({"feature": model[0].get_feature_names_out(), "importance": estimator.feature_importances_}).sort_values("importance", ascending=False).to_csv(out / "importance.csv", index=False)
    score = model.predict_proba(features.loc[test])[:, 1]
    ranked = pd.DataFrame({"score": score, "churned": labels.loc[test],
                           "monthly_charges": data.loc[test, "MonthlyCharges"]})
    ranked = ranked.sort_values("score", ascending=False, kind="stable")
    rankings[name] = ranked
    capacity = int(np.ceil(len(test) * 0.10))
    queue = ranked.head(capacity)
    metrics.append({"model": name, "test_accounts": len(test), "queue": capacity,
                    "average_precision": average_precision_score(labels.loc[test], score),
                    "roc_auc": roc_auc_score(labels.loc[test], score),
                    "observed_churners_in_queue": int(queue.churned.sum()),
                    "precision_at_capacity": queue.churned.mean(),
                    "recall_at_capacity": queue.churned.sum() / labels.loc[test].sum(),
                    "test_prevalence": labels.loc[test].mean(),
                    "monthly_charges_in_queue": round(queue.monthly_charges.sum(), 2)})
pd.DataFrame(metrics).to_csv(out / "evaluation.csv", index=False, float_format="%.6f")
budgets = []
for name, ranked in rankings.items():
    for share in (0.05, 0.10, 0.20):
        queue = ranked.head(int(np.ceil(share * len(ranked))))
        hits = int(queue.churned.sum())
        budgets.append({"model": name, "contact_share": share, "contacts": len(queue),
                        "observed_churners": hits, "precision": hits/len(queue),
                        "recall": hits/ranked.churned.sum()})
pd.DataFrame(budgets).to_csv(out/"contact_budgets.csv", index=False, float_format="%.6f")
fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
for name, ranked in rankings.items():
    ax.plot(np.arange(1, len(test)+1)/len(test), ranked.churned.cumsum()/ranked.churned.sum(), label=name)
ax.plot([0, 1], [0, 1], "--", color="gray", label="Random targeting")
ax.axvline(.1, color="gray", linewidth=.7)
ax.set(xlabel="Share of test accounts contacted", ylabel="Share of observed churners reached",
       title="How much churn can a limited outreach team reach?", xlim=(0,1), ylim=(0,1))
ax.legend(frameon=False)
fig.savefig(out / "outreach.png", dpi=150)
print("Input SHA-256:", hashlib.sha256(source.read_bytes()).hexdigest())
print("Blank TotalCharges:", data.TotalCharges.isna().sum())
print(pd.DataFrame(metrics).to_string(index=False))
