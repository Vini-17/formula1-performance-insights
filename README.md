# ML Assignment 2 – Formula 1 Podium Finish Prediction

## a. Problem Statement

The objective of this project is to build and evaluate multiple machine learning classification models to predict whether a Formula 1 driver finishes on the podium (Top 3) in a race. Podium finishes are relatively rare events, making this a **class-imbalanced classification problem**.

The task involves:

* Preparing a clean and meaningful dataset from raw Formula 1 race data
* Training multiple classification models
* Evaluating them using appropriate performance metrics
* Comparing model performance and drawing insights

The final outcome is a Streamlit-b[ased application that loads pre-trained models and evaluates them consistently on the same test dataset.

---

## b. Dataset Description

The dataset is derived from publicly available Formula 1 historical data. Raw CSV files include information about races, drivers, constructors, circuits, and race results. These raw files are processed and merged to create a final dataset suitable for machine learning.

### Target Variable

* **podium_finish**: Binary variable

  * `1` → Driver finished in Top 3
  * `0` → Driver did not finish in Top 3

### Selected Features (11 columns: 10 predictors + target)

* **grid** – Starting grid position
* **year** – Season year
* **round** – Race round number
* **driver_age** – Age of the driver during the race
* **driver_experience** – Number of races completed by the driver before the race
* **constructor_experience** – Number of races completed by the constructor before the race
* **constructorId** – Constructor identifier
* **circuitId** – Circuit identifier
* **avg_grid_last_5_cat** – Average grid position over last 5 races (categorised)
* **avg_finish_last_5_cat** – Average finishing position over last 5 races (categorised)
* **podium_finish** – Target variable

There are 11 columns in total: 10 predictive features plus the `podium_finish` target.
Training uses 1,000 rows and testing uses 500 rows, drawn from the 1,500 most recent
races so that the split is chronological.

**Note on `laps`:** an earlier version of this project used `laps` (laps completed in
the race) as a feature. It was removed because laps completed is only known *after*
the race has finished, which makes it unavailable at prediction time.

The **raw test CSV used for evaluation and upload in the Streamlit app is located at:**
`data/processed/f1_test.csv`

A **chronological (time-aware) train–test split** is used: rows are sorted by
`(year, round)` and the most recent 500 races are held out for testing, so no future
information can reach the training set.

**Rolling features are lagged.** `avg_grid_last_5` and `avg_finish_last_5` are computed
with `.shift(1)` before the rolling window, so each row sees only the driver's *previous*
races. Without the shift, `avg_finish_last_5` would include the current race's finishing
position — the exact quantity `podium_finish` is derived from — leaking the target.

---

## c. Models Used and Evaluation

Six different machine learning models were trained and evaluated using the same dataset and evaluation pipeline.

### Evaluation Metrics Used

Since podium finishes are rare, accuracy alone is not sufficient. Hence, the following metrics are used:

* **Accuracy**
* **ROC-AUC Score**
* **Precision**
* **Recall**
* **F1 Score**
* **Matthews Correlation Coefficient (MCC)**

### Comparison Table

| ML Model Name            | Accuracy | AUC    | Precision | Recall | F1 Score | MCC    |
| ------------------------ | -------- | ------ | --------- | ------ | -------- | ------ |
| Logistic Regression      | 0.870    | 0.9132 | 0.6000    | 0.4000 | 0.4800   | 0.4201 |
| Decision Tree            | 0.828    | 0.7122 | 0.4409    | 0.5467 | 0.4881   | 0.3894 |
| kNN                      | 0.866    | 0.8144 | 0.5690    | 0.4400 | 0.4962   | 0.4250 |
| Naive Bayes              | 0.402    | 0.8125 | 0.2005    | 1.0000 | 0.3341   | 0.2438 |
| Random Forest (Ensemble) | 0.866    | 0.9174 | 0.5741    | 0.4133 | 0.4806   | 0.4133 |
| XGBoost (Ensemble)       | 0.878    | 0.9085 | 0.5946    | 0.5867 | 0.5906   | 0.5189 |

*(Metrics computed using the uploaded test file: `data/processed/f1_test.csv` in the Streamlit application.)**

---

## Model Performance Observations

| ML Model Name            | Observation about Model Performance                                                                                                                                                                                |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Logistic Regression      | Performs reasonably well as a baseline model. It captures linear relationships but struggles with complex interactions between features. Precision and recall are balanced but not optimal for rare podium events. |
| Decision Tree            | Shows better performance than logistic regression on training data but tends to overfit. Performance varies depending on tree depth and data distribution.                                                         |
| kNN                      | Performance is sensitive to the choice of k and feature scaling. It struggles with high-dimensional data and does not generalize very well on the test set.                                                        |
| Naive Bayes              | Simple and fast model but makes strong independence assumptions between features, which limits its performance on this dataset. Recall is usually lower for podium prediction.                                     |
| Random Forest (Ensemble) | Performs significantly better due to ensemble learning. Handles non-linearity well and provides a good balance between precision and recall. Less prone to overfitting compared to a single decision tree.         |
| XGBoost (Ensemble)       | Achieves the best overall performance. It effectively captures complex patterns, handles class imbalance well, and provides higher AUC, F1, and MCC scores compared to other models.                               |

---

## Conclusion

Among all the models tested, **ensemble models (Random Forest and XGBoost)** perform the best on this dataset. Since podium finishes are rare, metrics like **F1 Score and MCC** are more meaningful than accuracy alone. The results highlight the importance of choosing appropriate evaluation metrics and using time-aware data splitting to avoid data leakage.

This project demonstrates a complete machine learning pipeline — from raw data
processing through feature engineering, model training, and evaluation, to deployment
as a live Streamlit application.

**Correction history:** the metrics above were re-computed after fixing target leakage in
the rolling-average features and switching from a stratified random split to a
chronological one. The earlier reported figures (XGBoost F1 0.692 / MCC 0.646) were
inflated by that leakage; the current figures (F1 0.591 / MCC 0.519) reflect the
corrected pipeline.
