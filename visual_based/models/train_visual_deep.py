from pathlib import Path
import random
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
SEED = 42
EPOCHS = 6
BATCH_SIZE = 16
IMAGE_SIZE = 224

BASE = Path("dataset/visual")
CSV = Path("visual_based/results/visual_features_paired.csv")
OUT = Path("visual_based/results")

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.set_num_threads(4)

DEVICE = torch.device("cpu")

# --------------------------------------------------
# DATASET
# --------------------------------------------------
class VisualDataset(Dataset):
    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        path = BASE / row["category"] / row["image_name"]

        image = Image.open(path).convert("RGB")
        image = ImageOps.pad(
            image,
            (IMAGE_SIZE, IMAGE_SIZE),
            method=Image.Resampling.BILINEAR,
            color=(255, 255, 255)
        )

        image = self.transform(image)
        label = int(row["label"])

        return image, label


# --------------------------------------------------
# CNN FROM SCRATCH
# --------------------------------------------------
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# --------------------------------------------------
# RESNET18 TRANSFER LEARNING
# --------------------------------------------------
def create_resnet():
    model = models.resnet18(
        weights=ResNet18_Weights.DEFAULT
    )

    for param in model.parameters():
        param.requires_grad = False

    for param in model.layer4.parameters():
        param.requires_grad = True

    model.fc = nn.Linear(model.fc.in_features, 2)

    return model


# --------------------------------------------------
# TRAINING
# --------------------------------------------------
def train_model(model, train_loader, model_name):
    model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.001 if model_name == "CNN" else 0.0001,
        weight_decay=0.0001
    )

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(
            f"    Epoch {epoch + 1}/{EPOCHS} "
            f"Loss={running_loss / len(train_loader):.4f}"
        )

    return model


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------
def evaluate(model, loader):
    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(DEVICE))
            probabilities = torch.softmax(outputs, dim=1)

            predictions = torch.argmax(probabilities, dim=1)

            y_true.extend(labels.numpy())
            y_pred.extend(predictions.cpu().numpy())
            y_prob.extend(probabilities[:, 1].cpu().numpy())

    return np.array(y_true), np.array(y_pred), np.array(y_prob)


# --------------------------------------------------
# MAIN
# --------------------------------------------------
df = pd.read_csv(CSV)

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

X = np.arange(len(df))
y = df["label"].values
groups = df["pair_id"].values

all_results = []
model_names = ["CNN", "ResNet18"]

for model_name in model_names:
    print("\n" + "=" * 55)
    print("MODEL:", model_name)
    print("=" * 55)

    fold_cms = np.zeros((2, 2), dtype=int)

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups), 1
    ):
        print(f"\nFold {fold}/5")

        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]

        train_loader = DataLoader(
            VisualDataset(train_df),
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0
        )

        test_loader = DataLoader(
            VisualDataset(test_df),
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )

        if model_name == "CNN":
            model = SmallCNN()
        else:
            model = create_resnet()

        model = train_model(model, train_loader, model_name)

        true, pred, prob = evaluate(model, test_loader)

        cm = confusion_matrix(true, pred, labels=[0, 1])
        fold_cms += cm

        metrics = {
            "model": model_name,
            "fold": fold,
            "accuracy": accuracy_score(true, pred),
            "precision": precision_score(
                true, pred, zero_division=0
            ),
            "recall": recall_score(
                true, pred, zero_division=0
            ),
            "f1": f1_score(true, pred, zero_division=0),
            "roc_auc": roc_auc_score(true, prob)
        }

        all_results.append(metrics)

        print(
            f"  Accuracy={metrics['accuracy']:.4f} "
            f"F1={metrics['f1']:.4f} "
            f"ROC-AUC={metrics['roc_auc']:.4f}"
        )

        del model, train_loader, test_loader
        if DEVICE.type == "cpu":
            import gc
            gc.collect()

    pd.DataFrame(
        fold_cms,
        index=["Actual_Phishing", "Actual_Legitimate"],
        columns=["Predicted_Phishing", "Predicted_Legitimate"]
    ).to_csv(OUT / f"{model_name}_confusion_matrix.csv")

results = pd.DataFrame(all_results)
results.to_csv(
    OUT / "visual_deep_learning_fold_results.csv",
    index=False
)

summary = results.groupby("model").agg(
    accuracy_mean=("accuracy", "mean"),
    accuracy_std=("accuracy", "std"),
    precision_mean=("precision", "mean"),
    precision_std=("precision", "std"),
    recall_mean=("recall", "mean"),
    recall_std=("recall", "std"),
    f1_mean=("f1", "mean"),
    f1_std=("f1", "std"),
    roc_auc_mean=("roc_auc", "mean"),
    roc_auc_std=("roc_auc", "std")
).reset_index()

summary.to_csv(
    OUT / "visual_deep_learning_summary.csv",
    index=False
)

print("\n" + "=" * 55)
print("DEEP LEARNING EVALUATION COMPLETE")
print("=" * 55)
print(summary.round(4).to_string(index=False))
print("\nResults saved in:", OUT)
