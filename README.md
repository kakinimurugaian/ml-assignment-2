# ML Assignment 2 – Classification Models with Streamlit

**BITS Pilani · Work Integrated Learning Programmes Division**
**M.Tech (AIML/DSE) – Machine Learning**

---

## a. Problem Statement

Predict whether an individual's annual income exceeds **$50,000** based on demographic and employment attributes from the US Census. This is a **binary classification** problem (0 = income ≤ $50K, 1 = income > $50K). Accurate income prediction supports socio-economic research, targeted policy design, and financial product personalisation.

---

## b. Dataset Description

| Attribute         | Value                                        |
|-------------------|----------------------------------------------|
| **Name**          | Adult Census Income (UCI / OpenML)           |
| **Source**        | https://www.openml.org/d/1590                |
| **Instances**     | 48,842                                       |
| **Features**      | 14 (6 numerical, 8 categorical)              |
| **Target**        | `income_class` — Binary (0 = ≤50K, 1 = >50K)|
| **Class balance** | 76% ≤50K · 24% >50K (imbalanced)            |
| **Train/Test**    | 80% / 20% stratified split                   |

**Numerical features:** age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week

**Categorical features:** workclass, education, marital-status, occupation, relationship, race, sex, native-country

---

## c. GitHub Repository Link

> *(Replace with your actual GitHub link after pushing)*
> `https://github.com/<your-username>/ml_assignment_2`

**Repository structure:**
```
ml_assignment_2/
├── app.py                # Streamlit application
├── requirements.txt      # Python dependencies
├── README.md             # This file
├── test_data.csv         # Held-out test set (9,769 rows)
└── model/
    ├── train_models.py                     # Training + evaluation script
    ├── results.csv                         # Pre-computed metrics table
    ├── logistic_regression_pipeline.pkl
    ├── decision_tree_pipeline.pkl
    ├── knn_pipeline.pkl
    ├── naive_bayes_pipeline.pkl
    └── random_forest_pipeline.pkl
```

---

## d. Models Used

### Comparison Table — All 6 Metrics (Test Set: 9,769 rows)

| ML Model Name        | Accuracy | AUC    | Precision | Recall | F1     | MCC    |
|----------------------|----------|--------|-----------|--------|--------|--------|
| Logistic Regression  | 0.8543   | 0.9057 | 0.7427    | 0.5988 | 0.6630 | 0.5769 |
| Decision Tree        | 0.8576   | 0.9022 | 0.7910    | 0.5505 | 0.6492 | 0.5780 |
| KNN                  | 0.8390   | 0.8701 | 0.6836    | 0.6091 | 0.6442 | 0.5421 |
| Naive Bayes          | 0.6240   | 0.8268 | 0.3817    | 0.9209 | 0.5397 | 0.3900 |
| Random Forest        | 0.8564   | 0.9044 | 0.7343    | 0.6266 | 0.6762 | 0.5877 |

*Dataset: Adult Census Income (UCI) · Train/Test: 80/20 stratified · random_state=42*

---

### Observations on Model Performance

| ML Model Name            | Observation about model performance |
|--------------------------|--------------------------------------|
| **Logistic Regression**  | Strong baseline — highest AUC (0.9057) among all models, indicating excellent probability calibration and ranking ability. Accuracy 85.4% with balanced precision/recall trade-off (F1=0.663). Works well because the income boundary is approximately linear in the feature space after encoding. MCC of 0.577 confirms reliable discrimination on this imbalanced dataset. |
| **Decision Tree**         | Highest accuracy (85.8%) and highest precision (0.791) — meaning when it predicts >50K it is correct 79% of the time. However, it sacrifices recall (0.55), missing ~45% of actual high-earners. The tree tends to over-prune on the minority class due to Gini impurity. AUC (0.902) is competitive but the model benefits from max_depth=8 regularisation to avoid overfitting. |
| **KNN**                  | Moderate overall performance (Accuracy=83.9%, AUC=0.870). Recall is relatively higher (0.609) compared to Decision Tree, suggesting KNN captures more true positives. The main weakness is sensitivity to the high-dimensional one-hot encoded space — curse of dimensionality affects distance metrics. Slower at inference due to brute-force distance computations at n=7. |
| **Naive Bayes**           | Extreme recall (0.921) but very poor precision (0.382) — it classifies most instances as >50K, generating many false positives. Accuracy drops to 62.4%. This is a consequence of the strong conditional independence assumption violated by correlated census features (e.g. education and occupation are correlated). AUC (0.827) shows it still has reasonable probabilistic ranking ability despite poor hard-threshold decisions. |
| **Random Forest**         | Best overall balanced performer — highest F1 (0.676) and highest MCC (0.588), which are the most informative metrics for imbalanced data. Achieves 85.6% accuracy and 0.904 AUC through ensemble averaging of 100 trees. Reduces individual tree variance while maintaining high recall (0.627). The recommended model for deployment on this dataset. |
| **Overall Winner**        | **Random Forest** — highest F1 (0.6762) and MCC (0.5877), making it the most reliable model for this imbalanced binary classification task. Logistic Regression is the runner-up with the best AUC (0.9057). |

---

## Streamlit App Features

- **CSV Upload** — Upload `test_data.csv` for live evaluation
- **Model Selector** — Dropdown to switch between all 5 classifiers
- **Metrics Panel** — 6-tile display: Accuracy, AUC, Precision, Recall, F1, MCC
- **Confusion Matrix** — Heatmap with class labels
- **Classification Report** — Precision / Recall / F1 per class
- **Pre-computed Comparison Table** — All models side-by-side with max-value highlighting

---

## Setup & Run Locally

```bash
pip install -r requirements.txt
python model/train_models.py   # downloads dataset, trains models, saves test_data.csv
streamlit run app.py
```
