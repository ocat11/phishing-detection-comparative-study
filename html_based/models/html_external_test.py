
from pathlib import Path
import sys
import time

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_html_features import extract_features, FEATURES

TRAIN_DATA = ROOT / "html_based" / "results" / "html_features.csv"
KAGGLE_DIR = ROOT / "dataset" / "html" / "kaggle"
OUT = ROOT / "html_based" / "results"

OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# COMMON FEATURES
# ============================================================

EXCLUDED = {
    "same_host_link_count",
    "different_host_link_count",
    "external_form_action_count"
}

MODEL_FEATURES = [
    feature for feature in FEATURES
    if feature not in EXCLUDED
]

# ============================================================
# CHECK INPUTS
# ============================================================

print("=" * 65)
print("HTML EXTERNAL EVALUATION - THREE MODELS")
print("=" * 65)

if not TRAIN_DATA.exists():
    raise FileNotFoundError(f"Training data not found: {TRAIN_DATA}")

for category in ["phishing", "legitimate"]:
    if not (KAGGLE_DIR / category).is_dir():
        raise FileNotFoundError(
            f"Kaggle folder not found: {KAGGLE_DIR / category}"
        )

# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("\nLoading Mendeley training data...")

train_df = pd.read_csv(TRAIN_DATA)

missing_features = [
    feature for feature in MODEL_FEATURES
    if feature not in train_df.columns
]

if missing_features:
    raise ValueError(f"Missing training features: {missing_features}")

X_train = train_df[MODEL_FEATURES].apply(
    pd.to_numeric,
    errors="raise"
)

y_train = train_df["label"].astype(int)

if X_train.isna().any().any():
    raise ValueError("Training data contains missing feature values.")

print("Training samples:", len(X_train))
print("Features:", len(MODEL_FEATURES))
print("Phishing:", int((y_train == 1).sum()))
print("Legitimate:", int((y_train == 0).sum()))

# ============================================================
# EXTRACT KAGGLE FEATURES
# ============================================================

print("\nExtracting Kaggle HTML features...")

external_rows = []
failed = 0
category_counts = {
    "phishing": 0,
    "legitimate": 0
}

for category, label in [
    ("phishing", 1),
    ("legitimate", 0)
]:

    folder = KAGGLE_DIR / category
    files = list(folder.glob("*.html"))

    print(f"\nProcessing {category}: {len(files)} files")

    for path in files:

        try:
            # Empty page_url is intentional.
            # Three URL-dependent features are excluded above.
            features = extract_features(path, "")

            external_rows.append({
                "filename": path.name,
                **features,
                "label": label
            })

            category_counts[category] += 1

        except Exception:
            failed += 1

        total = len(external_rows)

        if total > 0 and total % 1000 == 0:
            print("Successfully processed:", total)

# ============================================================
# PREPARE EXTERNAL DATA
# ============================================================

external_df = pd.DataFrame(external_rows)

if external_df.empty:
    raise RuntimeError("No Kaggle HTML files were successfully processed.")

X_test = external_df[MODEL_FEATURES].apply(
    pd.to_numeric,
    errors="raise"
)

y_test = external_df["label"].astype(int)

if X_test.isna().any().any():
    raise ValueError("External data contains missing feature values.")

print("\n" + "=" * 65)
print("KAGGLE EXTRACTION REPORT")
print("=" * 65)

print("Successful files:", len(external_df))
print("Failed files:", failed)
print("Phishing:", category_counts["phishing"])
print("Legitimate:", category_counts["legitimate"])
print("Features:", len(MODEL_FEATURES))

# Save extracted external features
external_df.to_csv(
    OUT / "html_kaggle_external_features.csv",
    index=False
)

# ============================================================
# DEFINE THREE MODELS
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
# TRAIN AND EVALUATE
# ============================================================

results = []

predictions_df = external_df[
    ["filename", "label"]
].copy()

for model_name, model in models.items():

    print("\n" + "=" * 65)
    print("MODEL:", model_name)
    print("=" * 65)

    start = time.time()

    # Train on complete Mendeley dataset
    model.fit(X_train, y_train)

    # Predict Kaggle data
    predictions = model.predict(X_test)

    # Obtain scores for ROC-AUC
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

    # Calculate metrics
    result = {
        "model": model_name,
        "training_dataset": "Mendeley",
        "external_dataset": "Kaggle",
        "training_samples": len(X_train),
        "external_samples": len(X_test),
        "features": len(MODEL_FEATURES),

        "accuracy": accuracy_score(
            y_test, predictions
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

        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1]),

        "failed_files": failed,
        "seconds": round(time.time() - start, 2)
    }

    results.append(result)

    # Save individual predictions
    predictions_df[f"{model_name}_prediction"] = predictions
    predictions_df[f"{model_name}_score"] = scores

    # Display results
    print("Accuracy:", round(result["accuracy"], 4))
    print("Precision:", round(result["precision_phishing"], 4))
    print("Recall:", round(result["recall_phishing"], 4))
    print("F1:", round(result["f1_phishing"], 4))
    print("ROC-AUC:", round(result["roc_auc"], 4))

    print("\nConfusion Matrix:")
    print(cm)

    print("Time:", result["seconds"], "seconds")

    # Save confusion matrix
    pd.DataFrame([{
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1])
    }]).to_csv(
        OUT / f"{model_name}_external_confusion_matrix.csv",
        index=False
    )

# ============================================================
# SAVE FINAL RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUT / "html_external_test_results.csv",
    index=False
)

predictions_df.to_csv(
    OUT / "html_external_predictions.csv",
    index=False
)

# ============================================================
# FINAL COMPARISON
# ============================================================

print("\n" + "=" * 65)
print("FINAL EXTERNAL MODEL COMPARISON")
print("=" * 65)

comparison = results_df[
    [
        "model",
        "accuracy",
        "precision_phishing",
        "recall_phishing",
        "f1_phishing",
        "roc_auc"
    ]
].round(4)

print(comparison.to_string(index=False))

print("\nSaved files:")
print(OUT / "html_kaggle_external_features.csv")
print(OUT / "html_external_test_results.csv")
print(OUT / "html_external_predictions.csv")

print("\nEXTERNAL EVALUATION COMPLETED.")
