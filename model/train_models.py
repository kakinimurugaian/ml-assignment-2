"""
BITS Pilani – M.Tech AIML/DSE – ML Assignment 2
Train 5 classifiers on the Adult Census Income dataset,
evaluate 6 metrics each, save models + test_data.csv
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib
import sklearn

warnings.filterwarnings("ignore")

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
)

print(f"scikit-learn {sklearn.__version__}")
os.makedirs("model", exist_ok=True)

# ── 1. Load Dataset ────────────────────────────────────────────────────────────
print("\nFetching Adult Census Income dataset from OpenML …")
bunch = fetch_openml(name="adult", version=2, as_frame=True, parser="auto")
X, y = bunch.data.copy(), bunch.target.copy()

# Binarise target: 1 → income >50K, 0 → ≤50K
y = (y.str.strip() == ">50K").astype(int)

print(f"  Instances : {len(X):,}")
print(f"  Features  : {X.shape[1]}")
print(f"  Class dist: {y.value_counts().to_dict()}")

# ── 2. Column types ────────────────────────────────────────────────────────────
cat_cols = X.select_dtypes(include=["category", "object"]).columns.tolist()
num_cols = X.select_dtypes(include=["number"]).columns.tolist()
print(f"\n  Numerical  ({len(num_cols)}): {num_cols}")
print(f"  Categorical({len(cat_cols)}): {cat_cols}")

# ── 3. Train / Test split ──────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n  Train rows: {len(X_train):,}  |  Test rows: {len(X_test):,}")

# ── 4. Preprocessor ────────────────────────────────────────────────────────────
try:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except TypeError:                          # sklearn < 1.2 uses sparse=
    ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), num_cols),
    ("cat", ohe,              cat_cols),
])

# ── 5. Models ──────────────────────────────────────────────────────────────────
MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=500, random_state=42, C=1.0),
    "Decision Tree"      : DecisionTreeClassifier(max_depth=8, random_state=42),
    "KNN"                : KNeighborsClassifier(n_neighbors=7),
    "Naive Bayes"        : GaussianNB(),
    "Random Forest"      : RandomForestClassifier(
                               n_estimators=100, random_state=42, n_jobs=-1),
}

SAFE = {
    "Logistic Regression": "logistic_regression",
    "Decision Tree"      : "decision_tree",
    "KNN"                : "knn",
    "Naive Bayes"        : "naive_bayes",
    "Random Forest"      : "random_forest",
}

results = {}

for name, clf in MODELS.items():
    print(f"\n{'─'*60}")
    print(f"[Training] {name}")

    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    m = {
        "Accuracy" : round(accuracy_score (y_test, y_pred),                   4),
        "AUC"      : round(roc_auc_score  (y_test, y_prob),                   4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0),  4),
        "Recall"   : round(recall_score   (y_test, y_pred, zero_division=0),  4),
        "F1"       : round(f1_score       (y_test, y_pred, zero_division=0),  4),
        "MCC"      : round(matthews_corrcoef(y_test, y_pred),                  4),
    }
    results[name] = m

    pth = f"model/{SAFE[name]}_pipeline.pkl"
    joblib.dump(pipe, pth)
    print(f"  Saved → {pth}")
    for k, v in m.items():
        print(f"  {k:<10}: {v}")

# ── 6. Comparison table ────────────────────────────────────────────────────────
print("\n" + "=" * 72)
print("MODEL COMPARISON TABLE")
print("=" * 72)
df_res = pd.DataFrame(results).T
df_res.index.name = "Model"
print(df_res.to_string())

df_res.to_csv("model/results.csv")
print("\nResults saved → model/results.csv")

# ── 7. Save test data ──────────────────────────────────────────────────────────
test_df = X_test.reset_index(drop=True).copy()
test_df["income_class"] = y_test.reset_index(drop=True).values
test_df.to_csv("test_data.csv", index=False)
print(f"Test data  → test_data.csv  ({len(test_df):,} rows × {test_df.shape[1]} cols)")
print("\nAll done.")
