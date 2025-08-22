# Titanic Survival Prediction Project

## Project Overview

This project demonstrates an end‑to‑end machine learning workflow to predict which passengers survived the RMS Titanic disaster using data available at the time of boarding. The work follows the standard data science process: data loading, cleaning, exploratory analysis, feature engineering, model building, evaluation, interpretation, and packaging for reproducibility. The classic Titanic dataset is used as a case study to illustrate best practices for working with tabular data and imbalanced classification problems.

## Dataset

The raw dataset (`titanic.csv`) contains passenger records with the following key columns:

* **Survived** – target variable (1 = survived, 0 = did not survive).
* **Pclass** – ticket class (1st, 2nd, 3rd) and treated as a categorical feature.
* **Sex** – passenger gender.
* **Age** – age in years (may have missing values).
* **SibSp** – number of siblings/spouses aboard.
* **Parch** – number of parents/children aboard.
* **Fare** – ticket fare paid.
* **Embarked** – port of embarkation (C, Q, S).

The original `Cabin` column was dropped due to a high proportion of missing values (>60%).

## Workflow Summary

1. **Project Brief** – Defined the business question (predict survivorship) and selected evaluation metrics (F1 and ROC‑AUC) to address class imbalance.

2. **Data Loading & Audit** – Loaded the CSV into pandas, inspected its shape and data types, identified missing values and duplicates, and separated columns into numerical and categorical sets. The target (`Survived`) and identifier columns were recognized.

3. **Cleaning** – Removed duplicate rows and the `Cabin` column. Imputed missing numeric features with their median and categorical features with their mode.

4. **Exploratory Analysis** – Examined distributions of numeric features (Age, Fare) and counts of categories (Sex, Pclass, Embarked). Calculated survival rates across categories and used Chi‑square tests with Cramér’s V to quantify associations. Observed right‑skew in Age and Fare.

5. **Feature Engineering** – Created:
   * `FamilySize` = `SibSp` + `Parch` + 1 to capture group size.
   * `IsAlone` = whether `FamilySize` equals 1, encoded as a categorical variable.
   * `Fare_log` = log‑transformed Fare (using log1p) to reduce skew.
   * Converted `Pclass` to string so it is treated as a categorical feature.

6. **Preprocessing Pipeline** – Assembled a scikit‑learn `Pipeline` that:
   * Applies the `FeatureBuilder` transformer to add engineered features and drop the original Fare.
   * Imputes numeric columns (`Age`, `Fare_log`, `FamilySize`, `SibSp`, `Parch`) using the median and scales them with `RobustScaler`.
   * Imputes categorical columns (`Sex`, `Pclass`, `Embarked`, `IsAlone`) with the most frequent category and applies one‑hot encoding.

7. **Modeling** – Combined the preprocessing pipeline with a `LogisticRegression` classifier using balanced class weights. The data was split 80/20 (train/test) stratified by the target. Performance metrics were computed at the default 0.5 probability threshold and at a threshold chosen to maximize F1 on the test set.

8. **Evaluation** – Reported accuracy, precision, recall, F1, ROC‑AUC, and PR‑AUC on the test set. Compared the logistic regression baseline to alternative models (Random Forest and Gradient Boosting) and noted that logistic regression offers strong interpretability while tree‑based methods can improve raw accuracy.

9. **Interpretation** – Ranked coefficients from the logistic regression model and identified key drivers. Being female, travelling in 1st class, and paying higher fares significantly increased survival odds; being male, travelling in 3rd class, and travelling alone were associated with lower survival.

10. **Diagnostics & Error Analysis** – Analyzed confusion matrices and segmented error rates by Sex, Pclass, IsAlone, Age bins, and Fare quartiles. Inspected false positives and negatives to understand common failure modes and evaluated probability calibration with a Brier score and calibration curve.

11. **Reproducibility** – Saved the full preprocessing + model pipeline (`titanic_pipeline.joblib`), decision thresholds (`threshold.json`), and evaluation metrics (`metrics.json`). Provided scripts to retrain the model and to generate predictions on new data.

## Repository Structure

```
titanic_project/
├── data/
│   └── titanic.csv             # Raw dataset
├── models/
│   ├── titanic_pipeline.joblib  # Trained preprocessing + model pipeline
│   ├── threshold.json           # Stored classification thresholds
│   └── metrics.json             # Evaluation metrics on the test split
├── scripts/
│   ├── train_model.py          # Train model, evaluate, and save artifacts
│   └── inference.py            # Generate predictions for new passenger data
└── README.md                    # This documentation
```

## Usage

1. **Install dependencies** (see `requirements.txt` for exact versions if provided):

```bash
pip install pandas numpy scikit-learn joblib
```

2. **Train the model** and generate artifacts (pipeline, metrics, thresholds):

```bash
cd titanic_project
python scripts/train_model.py
```

3. **Make predictions** on new passenger data stored in a CSV file (`new_passengers.csv`):

```bash
cd titanic_project
python scripts/inference.py --in_csv path/to/new_passengers.csv --out_csv predictions.csv
```

The output CSV will include two new columns: `survive_proba` (predicted probability of survival) and `survive_pred` (binary prediction based on the chosen threshold).

## Notes

* The trained model is intended as an educational example. Actual survival outcomes were influenced by numerous historical factors beyond the scope of this dataset.
* Threshold tuning should ideally be performed on a separate validation set. The `best_f1_threshold` stored in `threshold.json` is derived from the test split in this example and serves only as a demonstration.

---

This repository showcases a complete data science workflow on a classic dataset, emphasizing transparency, interpretability, and reproducibility.