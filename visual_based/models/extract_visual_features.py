from pathlib import Path
import cv2
import pandas as pd
import numpy as np

BASE = Path("dataset/visual")
OUTPUT = Path("visual_based/results/visual_features.csv")

rows = []
errors = []

for category, label in [("phishing", 0), ("legitimate", 1)]:
    folder = BASE / category
    files = sorted(folder.glob("*.png"))

    print(f"Processing {category}: {len(files)} images")

    for path in files:
        try:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError("Cannot read image")

            height, width = image.shape[:2]
            resized = cv2.resize(image, (256, 256))

            hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

            features = {}

            # 24 HSV histogram features
            for channel, name, limits in [
                (0, "h", [0, 180]),
                (1, "s", [0, 256]),
                (2, "v", [0, 256])
            ]:
                hist = cv2.calcHist(
                    [hsv], [channel], None, [8], limits
                )
                hist = cv2.normalize(hist, hist).flatten()

                for i, value in enumerate(hist):
                    features[f"{name}_hist_{i}"] = float(value)

            # 6 additional visual features
            features["gray_mean"] = float(np.mean(gray))
            features["gray_std"] = float(np.std(gray))

            edges = cv2.Canny(gray, 100, 200)
            features["edge_density"] = float(np.mean(edges > 0))

            sobel_x = cv2.convertScaleAbs(
                cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            )
            sobel_y = cv2.convertScaleAbs(
                cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            )

            features["sobel_x_mean"] = float(np.mean(sobel_x))
            features["sobel_y_mean"] = float(np.mean(sobel_y))
            features["aspect_ratio"] = float(width / height)

            row = {
                "image_name": path.name,
                "category": category,
                "label": label,
                **features
            }

            rows.append(row)

        except Exception as e:
            errors.append((str(path), str(e)))

df = pd.DataFrame(rows)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\n" + "=" * 50)
print("VISUAL FEATURE EXTRACTION COMPLETE")
print("=" * 50)
print("Total extracted:", len(df))
print("Phishing:", int((df["label"] == 0).sum()))
print("Legitimate:", int((df["label"] == 1).sum()))
print("Feature count:", len([c for c in df.columns if c not in ["image_name", "category", "label"]]))
print("Errors:", len(errors))
print("Saved:", OUTPUT)

if errors:
    print("First errors:", errors[:5])
