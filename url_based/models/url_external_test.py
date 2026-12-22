
from pathlib import Path
from urllib.parse import urlsplit, parse_qsl
from collections import Counter
import ipaddress
import math
import re
import warnings

import numpy as np
import pandas as pd
import tldextract

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
TRAIN_FILE = ROOT / "dataset/url/url_dataset_clean.csv"
EXTERNAL_FILE = ROOT / "dataset/url/Zenodo/merged_features_final.xlsx"
RESULT_FILE = ROOT / "url_based/results/url_external_test_results.csv"

FEATURES = [
    "url_length", "has_ip_address", "dot_count", "https_flag",
    "url_entropy", "token_count", "subdomain_count",
    "query_param_count", "tld_length", "path_length",
    "has_hyphen_in_domain", "number_of_digits",
    "tld_popularity", "suspicious_file_extension",
    "domain_name_length", "percentage_numeric_chars"
]

extractor = tldextract.TLDExtract(suffix_list_urls=())

POPULAR_TLDS = {"com", "org", "net"}

SUSPICIOUS_EXTENSIONS = {
    "exe", "scr", "bat", "cmd", "com", "pif",
    "js", "vbs", "sh", "jar", "msi"
}


def parse_url(value):
    raw = str(value).strip()

    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        raw = "//" + raw

    parsed = urlsplit(raw)
    host = (parsed.hostname or "").lower().rstrip(".")

    return raw, parsed, host


def get_group(url):
    try:
        _, _, host = parse_url(url)

        if not host:
            return "URL:" + str(url)

        try:
            return "IP:" + ipaddress.ip_address(host).compressed
        except ValueError:
            ext = extractor(host)

            if ext.domain and ext.suffix:
                return f"DOMAIN:{ext.domain}.{ext.suffix}"

            return "HOST:" + host

    except Exception:
        return "URL:" + str(url)


def extract_features(value):
    raw, parsed, host = parse_url(value)

    digits = sum(c.isdigit() for c in raw)
    length = len(raw)

    try:
        ipaddress.ip_address(host)
        is_ip = 1
    except ValueError:
        is_ip = 0

    ext = extractor(host) if host else None

    if ext and ext.suffix:
        domain = ext.domain
        suffix = ext.suffix
        subdomain = ext.subdomain
    else:
        labels = host.split(".") if host else []
        domain = labels[-2] if len(labels) >= 2 else (labels[0] if labels else "")
        suffix = labels[-1] if labels else ""
        subdomain = ".".join(labels[:-2]) if len(labels) > 2 else ""

    # Shannon character entropy
    counts = Counter(raw)
    entropy = -sum(
        (count / length) * math.log2(count / length)
        for count in counts.values()
    ) if length else 0.0

    # Count alphanumeric tokens
    tokens = re.findall(r"[A-Za-z0-9]+", raw)

    # Number of query parameters; minimum value is 1
    query_count = max(1, len(parse_qsl(parsed.query, keep_blank_values=True)))

    path = parsed.path or ""

    extension = path.rsplit(".", 1)[-1].lower() if "." in path else ""

    return {
        "url_length": length,
        "has_ip_address": is_ip,
        "dot_count": host.count("."),
        "https_flag": int(parsed.scheme.lower() == "https"),
        "url_entropy": entropy,
        "token_count": len(tokens),
        "subdomain_count": len(subdomain.split(".")) if subdomain else 0,
        "query_param_count": query_count,
        "tld_length": len(suffix),
        "path_length": len(path),
        "has_hyphen_in_domain": int("-" in host),
        "number_of_digits": digits,
        "tld_popularity": int(suffix.lower() in POPULAR_TLDS),
        "suspicious_file_extension": int(extension in SUSPICIOUS_EXTENSIONS),
        "domain_name_length": len(domain),
        "percentage_numeric_chars": digits / length * 100 if length else 0.0,
    }


def make_pipeline(name):
    if name == "Random Forest":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                n_jobs=-1,
                class_weight="balanced"
            ))
        ])

    if name == "SVM":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                C=1.0,
                probability=True,
                class_weight="balanced",
                random_state=42
            ))
        ])

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ])


print("=" * 65)
print("URL EXTERNAL EVALUATION")
print("=" * 65)

# Load training data
train = pd.read_csv(TRAIN_FILE)
train["ClassLabel"] = pd.to_numeric(train["ClassLabel"], errors="coerce")
train = train.dropna(subset=["URL", "ClassLabel"]).copy()
train["ClassLabel"] = train["ClassLabel"].astype(int)

# Re-extract all features using the same definitions
print("\nExtracting training URL features...")
train_features = pd.DataFrame(
    [extract_features(u) for u in train["URL"]]
)

X_train = train_features[FEATURES]
y_train = train["ClassLabel"]

train_groups = train["URL"].apply(get_group)

print("Training rows:", len(train))
print("Training groups:", train_groups.nunique())
print("Training features:", X_train.shape[1])

# Load external data
external = pd.read_excel(EXTERNAL_FILE)

external["label"] = (
    external["label"].astype(str).str.strip().str.lower()
)

label_map = {
    "phishing": 0,
    "legitimate": 1,
    "0": 0,
    "1": 1
}

external["target"] = external["label"].map(label_map)

external = external.dropna(subset=["url", "target"]).copy()
external["target"] = external["target"].astype(int)

print("\nExtracting external URL features...")
external_features = pd.DataFrame(
    [extract_features(u) for u in external["url"]]
)

X_external = external_features[FEATURES]
y_external = external["target"]

# Remove external domains also present in training
external_groups = external["url"].apply(get_group)
overlap = set(train_groups).intersection(set(external_groups))

keep = ~external_groups.isin(overlap)

print("\nExternal rows before overlap check:", len(external))
print("Overlapping domain/IP groups:", len(overlap))
print("External rows excluded due to overlap:", int((~keep).sum()))

X_external = X_external.loc[keep].reset_index(drop=True)
y_external = y_external.loc[keep].reset_index(drop=True)

print("Final external rows:", len(X_external))
print("External class distribution:")
print(y_external.value_counts().sort_index())

if len(X_external) == 0:
    raise RuntimeError("No external rows remain after overlap removal.")

if y_external.nunique() != 2:
    raise RuntimeError("External test must contain both classes.")

# Train and internally validate with grouped CV
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

model_names = ["Random Forest", "SVM", "Logistic Regression"]
results = []

for name in model_names:
    print("\n" + "=" * 65)
    print("MODEL:", name)
    print("=" * 65)

    # Internal grouped CV on the newly extracted features
    cv_f1 = []

    for fold, (tr_idx, val_idx) in enumerate(
        cv.split(X_train, y_train, train_groups), start=1
    ):
        model = make_pipeline(name)
        model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])

        pred = model.predict(X_train.iloc[val_idx])

        score = f1_score(
            y_train.iloc[val_idx], pred,
            pos_label=0, zero_division=0
        )
        cv_f1.append(score)

        print(f"Internal fold {fold} phishing F1: {score:.4f}")

    # Fit on all training data and evaluate on external data
    final_model = make_pipeline(name)
    final_model.fit(X_train, y_train)

    predictions = final_model.predict(X_external)
    probabilities = final_model.predict_proba(X_external)[:, 0]

    tn, fp, fn, tp = confusion_matrix(
        (y_external == 0).astype(int),
        (predictions == 0).astype(int),
        labels=[0, 1]
    ).ravel()

    row = {
        "Model": name,
        "Internal_CV_F1_Mean": np.mean(cv_f1),
        "Internal_CV_F1_Std": np.std(cv_f1, ddof=1),
        "External_Accuracy": accuracy_score(y_external, predictions),
        "External_Precision": precision_score(
            y_external, predictions, pos_label=0, zero_division=0
        ),
        "External_Recall": recall_score(
            y_external, predictions, pos_label=0, zero_division=0
        ),
        "External_F1": f1_score(
            y_external, predictions, pos_label=0, zero_division=0
        ),
        "External_ROC_AUC": roc_auc_score(
            (y_external == 0).astype(int), probabilities
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "External_Rows": len(X_external),
        "Excluded_Overlap_Rows": int((~keep).sum())
    }

    results.append(row)

    print("\nExternal results:")
    for key, value in row.items():
        print(f"{key}: {value}")

# Save one result file
RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(results).to_csv(RESULT_FILE, index=False)

print("\n" + "=" * 65)
print("EXTERNAL EVALUATION COMPLETED")
print("=" * 65)
print("Results saved to:", RESULT_FILE)
