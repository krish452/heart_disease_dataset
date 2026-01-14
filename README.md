# Heart Disease Prediction using Logistic Regression

## Objective
Build a clean, leakage-safe machine learning pipeline to predict the presence of heart disease using clinical and diagnostic attributes.

This project focuses on **correct ML decision-making** (encoding, scaling, evaluation), not on complex models.

---

## Dataset
- **Source**: UCI Heart Disease Dataset
- **Target**: `target`
  - `0` → No heart disease
  - `1` → Heart disease present

### Features (high level)
- Demographic: `age`, `sex`
- Clinical: `trestbps`, `chol`, `fbs`
- Diagnostic: `cp`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`

---

## Key Data Understanding
- Zero values are **valid categories or measurements** in this dataset  
  (unlike some medical datasets where `0` implies missing).
- No implicit missing-value replacement was performed without verifying feature semantics.
- Feature meaning was validated using value inspection and EDA.

---

## Feature Engineering & Preprocessing

### Categorical Features (One-Hot Encoded)
Nominal categorical variables with **no inherent ordering**:
- `cp` (chest pain type)
- `restecg` (resting ECG)
- `thal` (thalassemia)
- `slope` (treated conservatively as categorical)

### Binary Features (Left as 0/1)
- `sex`
- `fbs`
- `exang`

### Numeric Features (Scaled)
- `age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca`

### Preprocessing Design
- Used **ColumnTransformer** to:
  - One-hot encode categorical features
  - Standardise numeric features
- Transformer was **fit on training data only** and applied to test data to prevent leakage.

---

## Model
- **Logistic Regression**
- Chosen because:
  - Appropriate for binary classification
  - Interpretable coefficients
  - Strong baseline for structured medical data

---

## Evaluation

### Metric
- **ROC–AUC**
- Chosen because:
  - Threshold-independent
  - Robust to class imbalance
  - Evaluates ranking quality using probabilities

### Result
- **ROC–AUC ≈ 0.93** on the test set

This indicates strong class separation for a linear model.

---

## Exploratory Data Analysis (EDA)
EDA was used selectively to understand feature–target relationships:
- `cp` (chest pain type) showed strong association with heart disease
- `oldpeak` showed overlapping distributions, reinforcing the need for ML rather than rules
- Correlation matrix was intentionally omitted as it did not add actionable insight

---

## What This Project Demonstrates
- Dataset-specific reasoning (no blind preprocessing)
- Correct handling of categorical vs numeric features
- Leakage-safe preprocessing design
- Appropriate model and metric selection
- Ability to interpret EDA without overfitting conclusions
- End-to-end ML pipeline implementation in script form

---

## Limitations
- Trained and evaluated on a single dataset
- Not intended for clinical diagnosis
- Real-world deployment would require:
  - External validation
  - Larger datasets
  - Domain and ethical review

---

## How to Run
```bash
python src/train_model.py
