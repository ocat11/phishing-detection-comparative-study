
from pathlib import Path
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "html_based" / "results" / "html_features.csv"
OUT = ROOT / "html_based" / "results"

OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("HTML PHISHING MODEL TRAINING - 39 FEATURES")
print("=" * 65)

df = pd.read_csv(DATA)

# Exclude identifiers, labels, domains, and the 3 URL-dependent features
excluded = [
    "rec_id",
    "label",
    "registered_domain",
    "same_host_link_count",
    "different_host_link_count",
    "external_form_action_count"
]

features = [
    column for column in df.columns
    if column not in excluded
]

if len(features) != 39:
    raise ValueError(
        f"Expected 39 features, but found {len(features)}. "
        f"Please check the dataset columns."
    )

X = df[features].apply(pd.to_numeric, errors="raise")
y = df["label"].astype(int)
groups = df["registered_domain"].astype(str)

print(f"Samples: {len(df):,}")
print(f"Features: {len(features)}")
print(f"Domains: {groups.nunique():,}")
print(f"Phishing: {(y == 1).sum():,}")
print(f"Legitimate: {(y == 0).sum():,}")

print("\nExcluded features:")
for column in excluded:
    if column in df.columns:
        print(f"- {column}")

# ============================================================
# CROSS VALIDATION
# ============================================================

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# ============================================================
# MODELS
# ============================================================

models = {

    "RandomForest": RandomForestClassifier(
        n_estimators=120,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=300,
            class_weight="balanced",
            solver="liblinear",
            random_state=42
        ))
    ]),

    "LinearSVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearSVC(
            C=1.0,
            class_weight="balanced",
            dual="auto",
            max_iter=2000,
            random_state=42
        ))
    ])
}

# ============================================================
# TRAINING
# ============================================================

all_results = []
summary_rows = []

for model_name, model in models.items():

    print("\n" + "=" * 65)
    print(f"MODEL: {model_name}")
    print("=" * 65)

    fold_results = []

    total_cm = np.zeros((2, 2), dtype=int)

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups),
        start=1
    ):

        start = time.time()

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # Train
        model.fit(X_train, y_train)

        # Predict
        predictions = model.predict(X_test)

        # Prediction scores for ROC-AUC
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X_test)[:, 1]
        else:
            scores = model.decision_function(X_test)

        # Confusion matrix
        cm = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        total_cm += cm

        # Metrics
        result = {
            "model": model_name,
            "fold": fold,

            "accuracy": accuracy_score(
                y_test,
                predictions
            ),

            "precision_phishing": precision_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0
            ),

            "recall_phishing": recall_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0
            ),

            "f1_phishing": f1_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0
            ),

            "roc_auc": roc_auc_score(
                y_test,
                scores
            ),

            "train_samples": len(train_idx),
            "test_samples": len(test_idx),

            "seconds": round(
                time.time() - start,
                2
            )
        }

        fold_results.append(result)
        all_results.append(result)

        print(
            f"Fold {fold}/5 | "
            f"Accuracy: {result['accuracy']:.4f} | "
            f"Phishing F1: {result['f1_phishing']:.4f} | "
            f"ROC-AUC: {result['roc_auc']:.4f} | "
            f"Time: {result['seconds']}s"
        )

    # ========================================================
    # MODEL SUMMARY
    # ========================================================

    fold_df = pd.DataFrame(fold_results)

    metrics = [
        "accuracy",
        "precision_phishing",
        "recall_phishing",
        "f1_phishing",
        "roc_auc"
    ]

    row = {
        "model": model_name
    }

    for metric in metrics:

        row[metric + "_mean"] = fold_df[metric].mean()

        row[metric + "_std"] = fold_df[metric].std()

    summary_rows.append(row)

    print("\nMean results:")

    for metric in metrics:

        print(
            f"{metric}: "
            f"{fold_df[metric].mean():.4f} "
            f"+/- {fold_df[metric].std():.4f}"
        )

    # ========================================================
    # COMBINED CONFUSION MATRIX
    # ========================================================

    print("\nCombined confusion matrix:")
    print(total_cm)

    print(
        f"TN={total_cm[0, 0]} | "
        f"FP={total_cm[0, 1]} | "
        f"FN={total_cm[1, 0]} | "
        f"TP={total_cm[1, 1]}"
    )

    pd.DataFrame([{
        "TN": int(total_cm[0, 0]),
        "FP": int(total_cm[0, 1]),
        "FN": int(total_cm[1, 0]),
        "TP": int(total_cm[1, 1])
    }]).to_csv(
        OUT / f"{model_name}_confusion_matrix_39.csv",
        index=False
    )

# ============================================================
# SAVE ALL RESULTS
# ============================================================

pd.DataFrame(all_results).to_csv(
    OUT / "html_cv_fold_results_39.csv",
    index=False
)

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUT / "html_cv_summary_39.csv",
    index=False
)

# ============================================================
# FINAL COMPARISON
# ============================================================

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON - 39 FEATURES")
print("=" * 65)

print(
    summary.round(4).to_string(index=False)
)

print("\nSaved files:")

print(OUT / "html_cv_fold_results_39.csv")
print(OUT / "html_cv_summary_39.csv")

print("\nTRAINING COMPLETED.")
