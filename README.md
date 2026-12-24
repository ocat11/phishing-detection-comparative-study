# Phishing Website Detection: A Comparative Study

## Overview

A comparative study of phishing website detection using three approaches: Visual, URL, and HTML analysis. The project evaluates machine learning and deep learning models to distinguish phishing websites from legitimate ones.

## Detection Approaches

- **Visual-Based:** Analyzes website screenshots using traditional machine learning and deep learning.
- **URL-Based:** Extracts 15 lexical and structural features from URLs.
- **HTML-Based:** Analyzes HTML structure and content using extracted features.

## Datasets

| Approach | Training Samples | Phishing | Legitimate |
|---|---:|---:|---:|
| Visual | 146 | 73 | 73 |
| URL | 99,564 | 62,184 | 37,380 |
| HTML | 60,610 | 12,964 | 47,646 |

External test datasets were also used for URL-based and HTML-based evaluation.

## Models

- Random Forest
- Support Vector Machine (SVM)
- Logistic Regression
- Convolutional Neural Network (CNN)
- ResNet18 (Transfer Learning)

## Experimental Results

| Approach | Best Model | Evaluation | Accuracy | Phishing F1 |
|---|---|---|---:|---:|
| Visual | ResNet18 | Internal | 77.33% | 79.52% |
| URL | Random Forest | External | 97.49% | 96.60% |
| HTML | Random Forest | Internal | 94.03% | 86.21% |

*Results use different datasets and evaluation settings and should not be interpreted as a direct comparison.*

## Project Structure

```text
phishing-detection-comparative-study/
│
├── datasets/
│   ├── visual/
│   ├── url/
│   └── html/
│
├── visual_based/
│   ├── models/
│   └── results/
│
├── url_based/
│   ├── models/
│   └── results/
│
├── html_based/
│   ├── models/
│   ├── reports/
│   └── results/
│
├── README.md
├── Research_Paper.pdf
└── .gitignore
```

## Technologies

Python, Pandas, NumPy, Scikit-learn, PyTorch, OpenCV, BeautifulSoup, Matplotlib.

## Resources

- **Dataset:** [Download from Zenodo](https://zenodo.org/records/25540022)
- **Research Paper:** [Read the Full Research Paper](Research_Paper.pdf)

## Author
OSAMA KHALID 欧默尔 109
**China West Normal University**  
School of Computer Science  
Software Engineering
