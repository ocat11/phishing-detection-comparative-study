
from pathlib import Path
from urllib.parse import urlsplit
import ipaddress
import warnings

import numpy as np
import pandas as pd
import tldextract

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# =====================================================
# 1. Paths and configuration
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_DIR / "dataset" / "url" / "url_dataset_clean.csv"
RESULTS_DIR = PROJECT_DIR / "url_based" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5

# =====================================================
# 2. Load dataset
# =====================================================

print("=" * 60)
print("URL-BASED INTERNAL EVALUATION")
print("=" * 60)

df = pd.read_csv(DATA_FILE)

print(f"\nDataset shape: {df.shape}")

print("\nClass distribution:")
print(df["ClassLabel"].value_counts().sort_index())

# =====================================================
# 3. Create domain/IP groups
# =====================================================

extractor = tldextract.TLDExtract(suffix_list_urls=())


def get_group(url):
    try:
        parsed = urlsplit(str(url).strip())
        hostname = parsed.hostname

        if not hostname:
            return f"URL:{str(url).strip()}"

        hostname = hostname.rstrip(".").lower()

        try:
            ip = ipaddress.ip_address(hostname)
            return f"IP:{ip.compressed}"

        except ValueError:
            ext = extractor(hostname)

            if ext.domain and ext.suffix:
                return f"DOMAIN:{ext.domain}.{ext.suffix}"

            return f"HOST:{hostname}"

    except Exception:
        return f"URL:{str(url).strip()}"


df["group_id"] = df["URL"].apply(get_group)

groups = df["group_id"]

print(f"\nUnique groups: {groups.nunique()}")
print(f"Total URLs grouped: {len(groups)}")

# =====================================================
# 4. Prepare features and labels
# =====================================================

excluded_columns = ["URL", "ClassLabel", "group_id"]

X = df.drop(columns=excluded_columns)
X = X.apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

y = df["ClassLabel"].astype(int)

print(f"Number of features: {X.shape[1]}")
print(f"Total samples: {len(X)}")

# =====================================================
# 5. Define models
# =====================================================

models = {
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced",
        )),
    ]),

    "SVM": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ]),

    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ]),
}

# =====================================================
# 6. Group-aware cross-validation
# =====================================================

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

results = []

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print(f"Training: {model_name}")
    print("=" * 60)

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups), start=1
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        train_groups = set(groups.iloc[train_idx])
        test_groups = set(groups.iloc[test_idx])

        overlap = train_groups.intersection(test_groups)

        if overlap:
            raise RuntimeError(
                f"Group leakage detected in fold {fold}"
            )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        # Class 0 (Phishing) is the positive class
        probabilities = model.predict_proba(X_test)[:, 0]

        metrics = {
            "Model": model_name,
            "Fold": fold,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, pos_label=0, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, pos_label=0, zero_division=0
            ),
            "F1": f1_score(
                y_test, predictions, pos_label=0, zero_division=0
            ),
            "ROC_AUC": roc_auc_score(
                (y_test == 0).astype(int),
                probabilities,
            ),
            "Train_Rows": len(train_idx),
            "Test_Rows": len(test_idx),
            "Train_Groups": len(train_groups),
            "Test_Groups": len(test_groups),
            "Group_Overlap": len(overlap),
        }

        results.append(metrics)

        print(
            f"Fold {fold}: "
            f"Accuracy={metrics['Accuracy']:.4f} | "
            f"Precision={metrics['Precision']:.4f} | "
            f"Recall={metrics['Recall']:.4f} | "
            f"F1={metrics['F1']:.4f} | "
            f"ROC-AUC={metrics['ROC_AUC']:.4f}"
        )

# =====================================================
# 7. Save results
# =====================================================

results_df = pd.DataFrame(results)

results_file = RESULTS_DIR / "url_internal_cv_results.csv"
results_df.to_csv(results_file, index=False)

summary = (
    results_df.groupby("Model")[
        ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    ]
    .agg(["mean", "std"])
)

summary_file = RESULTS_DIR / "url_internal_cv_summary.csv"
summary.to_csv(summary_file)

# =====================================================
# 8. Display summary
# =====================================================

print("\n" + "=" * 60)
print("INTERNAL EVALUATION SUMMARY")
print("=" * 60)

print(summary.round(4).to_string())

print("\nResults saved:")
print(results_file)
print(summary_file)

print("\nAll models completed successfully.")
