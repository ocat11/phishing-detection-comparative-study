from pathlib import Path
import pandas as pd

OUT = Path("visual_based/results")

files = [
    "visual_traditional_fold_results.csv",
    "visual_deep_learning_fold_results.csv"
]

folds = pd.concat(
    [pd.read_csv(OUT / f) for f in files],
    ignore_index=True
)

rows = []

for model in folds["model"].unique():
    data = folds[folds["model"] == model]

    cm = pd.read_csv(
        OUT / f"{model}_confusion_matrix.csv",
        index_col=0
    ).values

    tp = cm[0, 0]  # Phishing correctly detected
    fn = cm[0, 1]  # Phishing missed
    fp = cm[1, 0]  # Legitimate classified as phishing

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    rows.append({
        "Model": model,
        "Accuracy_mean": data["accuracy"].mean(),
        "Accuracy_std": data["accuracy"].std(),
        "Phishing_Precision_pooled": precision,
        "Phishing_Recall_pooled": recall,
        "Phishing_F1_pooled": f1,
        "ROC_AUC_mean": data["roc_auc"].mean(),
        "ROC_AUC_std": data["roc_auc"].std()
    })

result = pd.DataFrame(rows).sort_values(
    "Phishing_F1_pooled", ascending=False
)

result.to_csv(
    OUT / "visual_final_comparison.csv",
    index=False
)

print("\nFINAL VISUAL MODEL COMPARISON")
print(result.round(4).to_string(index=False))
print("\nSaved: visual_based/results/visual_final_comparison.csv")
