# phishing-detection-comparative-study
A comparative study of phishing website detection using visual features, URL-based analysis, HTML features, and machine learning and deep learning models.
# Phishing Website Detection: A Comparative Study Using Visual, URL, and HTML Features

## Overview

This project presents a comparative experimental study of phishing website detection using three different website representations: visual screenshots, URLs, and HTML source code.

The study evaluates traditional machine learning algorithms and deep learning models to investigate their effectiveness in identifying phishing websites and distinguishing them from legitimate websites.

The experiments are conducted using separate datasets and preprocessing pipelines for each detection approach.

## Research Objectives

The main objectives of this project are:

- To investigate visual-, URL-, and HTML-based phishing detection approaches.
- To compare traditional machine learning classifiers across different feature representations.
- To evaluate the effectiveness of deep learning models for visual-based detection.
- To examine model generalization using independent external datasets where available.
- To analyze the impact of dataset characteristics and feature representation on detection performance.

## Detection Approaches

### 1. Visual-Based Detection

Website screenshots are used to identify visual differences between phishing and legitimate websites.

**Dataset:**
- 146 screenshots.
- 73 phishing screenshots.
- 73 legitimate screenshots.
- 73 paired website groups.

**Models:**
- Random Forest
- Support Vector Machine (SVM)
- Logistic Regression
- Convolutional Neural Network (CNN)
- ResNet18 with transfer learning

### 2. URL-Based Detection

This approach analyzes lexical and structural characteristics of website URLs using 15 extracted features.

**Training Dataset:**
- Source: LegitPhish.
- 99,564 samples.
- 62,184 phishing URLs.
- 37,380 legitimate URLs.

**External Test Dataset:**
- Source: Zenodo.
- 43,432 samples.
- 16,594 phishing URLs.
- 26,838 legitimate URLs.

**Models:**
- Random Forest
- Support Vector Machine (SVM)
- Logistic Regression

### 3. HTML-Based Detection

This approach extracts structural and content-related features from webpage HTML source code.

**Training Dataset:**
- Source: Mendeley.
- 60,610 samples.
- 12,964 phishing webpages.
- 47,646 legitimate webpages.

A total of 42 features are extracted for internal evaluation. A compatible subset of 38 features is used for external evaluation.

**External Test Dataset:**
- Source: Kaggle.
- 11,152 HTML files.
- 3,600 phishing files.
- 7,552 legitimate files.

**Models:**
- Random Forest
- Support Vector Machine (SVM)
- Logistic Regression

## Experimental Results

The following table summarizes selected results from the experiments.

| Approach | Best Model | Evaluation | Accuracy | Phishing F1-score |
|---|---|---|---:|---:|
| Visual | ResNet18 | Internal | 77.33% | 79.52% |
| URL | Random Forest | External | 97.49% | 96.60% |
| HTML | Random Forest | Internal | 94.03% | 86.21% |

**Note:** The three approaches use different datasets and evaluation conditions. Their results should not be interpreted as a direct comparison under identical experimental conditions.

## Evaluation Metrics

The models are evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC (for URL external evaluation)

Particular attention is given to the phishing-class Precision, Recall, and F1-score.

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
└── .gitignore
```

*Note: The structure above summarizes the main project directories. Some intermediate files and local dataset files may not be included in the public repository.*

## Technologies Used

- Python
- Scikit-learn
- PyTorch
- Torchvision
- OpenCV
- Pandas
- NumPy
- BeautifulSoup

## Dataset Availability

The datasets used in this research are available on Zenodo.

You can access and download the datasets here:

**[Download the Dataset from Zenodo](https://zenodo.org/records/25540022)**

The dataset includes the prepared data used for visual-, URL-, and HTML-based phishing website detection.


## Code Availability

The source code for this research project is available in this GitHub repository.

## Limitations

- The visual dataset is relatively small compared with the URL and HTML datasets.
- Independent external evaluation was conducted for URL and HTML detection, but not for visual detection.
- The three approaches use different datasets and feature representations.
- Model performance may vary when evaluated on datasets from different sources.

## Research Conclusion

The experimental findings demonstrate that phishing detection performance depends on the representation of website information, dataset characteristics, and evaluation conditions.

Random Forest achieved strong external performance in URL-based detection, while ResNet18 performed best in the visual experiment. HTML-based detection also achieved strong internal results, although external evaluation presents additional generalization challenges.

## Author

**Osama Khalid**

China West Normal University  
School of Computer Science

## Acknowledgment

This project was conducted as an academic research study under the supervision of **Dr. Ahmed Awais**.

