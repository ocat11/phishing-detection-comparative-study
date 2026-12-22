from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

DATA = Path("visual_based/results/visual_features_paired.csv")
OUT = Path("visual_based/results")
df = pd.read_csv(DATA)

excluded = ["image_name", "category", "label", "pair_id"]
features = [c for c in df.columns if c not in excluded]

X = df[features].values
y = df["label"].values
groups = df["pair_id"].values

models = {
    "RandomForest": RandomForestClassifier(
        n_estimators=300, random_state=42,
        class_weight="balanced", n_jobs=-1
    ),
    "LogisticRegression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced")
    ),
    "SVM": make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", probability=True, class_weight="balanced")
    )
}

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

all_results = []
summaries = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    fold_results = []
    total_cm = np.zeros((2, 2), dtype=int)

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups), 1):
        model.fit(X[train_idx], y[train_idx])
        pred = model.predict(X[test_idx])
        prob = model.predict_proba(X[test_idx])[:, 1]

        cm = confusion_matrix(y[test_idx], pred, labels=[0, 1])
        total_cm += cm

        metrics = {
            "model": name,
            "fold": fold,
            "accuracy": accuracy_score(y[test_idx], pred),
            "precision": precision_score(y[test_idx], pred, zero_division=0),
            "recall": recall_score(y[test_idx], pred, zero_division=0),
            "f1": f1_score(y[test_idx], pred, zero_division=0),
            "roc_auc": roc_auc_score(y[test_idx], prob)
        }
        fold_results.append(metrics)
        all_results.append(metrics)

        print(
            f"Fold {fold}: "
            f"Accuracy={metrics['accuracy']:.4f}, "
            f"F1={metrics['f1']:.4f}, "
            f"ROC-AUC={metrics['roc_auc']:.4f}"
        )

    result_df = pd.DataFrame(fold_results)

    summary = {"model": name}
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        summary[f"{metric}_mean"] = result_df[metric].mean()
        summary[f"{metric}_std"] = result_df[metric].std()

    summaries.append(summary)

    pd.DataFrame(
        total_cm,
        index=["Actual_Phishing", "Actual_Legitimate"],
        columns=["Predicted_Phishing", "Predicted_Legitimate"]
    ).to_csv(OUT / f"{name}_confusion_matrix.csv")

pd.DataFrame(all_results).to_csv(
    OUT / "visual_traditional_fold_results.csv", index=False
)
pd.DataFrame(summaries).to_csv(
    OUT / "visual_traditional_summary.csv", index=False
)

print("\n" + "=" * 55)
print("TRADITIONAL VISUAL EVALUATION COMPLETE")
print("=" * 55)
print(pd.DataFrame(summaries).round(4).to_string(index=False))
print("\nResults saved in:", OUT)
