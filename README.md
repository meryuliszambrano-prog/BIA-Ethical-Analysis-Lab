# Lesson 14 Lab – Ethical Analysis and Explainability

**Fairness (Fairlearn) and Explainability (SHAP and LIME) of a Diabetes Prediction Model**

Student: Meryulis Zambrano | Diploma in Business Intelligence Analyst (BIA) – Willis College
Course: Introduction to AI – Lesson 14

---

## Project Description

This lab builds a logistic regression model that predicts diabetes and then checks two things beyond accuracy:

- **Fairness:** does the model perform equally well for every age group? (Fairlearn)
- **Explainability:** which features drive each prediction? (SHAP and LIME)

## Dataset

| | |
|---|---|
| Name | Pima Indians Diabetes dataset |
| Source | Public CSV in the `jbrownlee/Datasets` GitHub repository (loaded automatically) |
| Size | 768 patients, 8 health features, target `outcome` (1 = diabetic) |
| Sensitive feature | Age group: 21-30, 31-40, 41-50, 51-60, 61+ |

## Tasks Covered

1. **Install libraries:** fairlearn, shap, lime, imbalanced-learn
2. **Load and prepare the data:** features (X), target (y) and sensitive feature (age group); stratified 80/20 split; SMOTE to balance the training set
3. **Train the model:** logistic regression; accuracy, classification report and confusion matrix
4. **Fairness analysis with Fairlearn:** `MetricFrame` with accuracy, selection rate, false positive rate and true positive rate by age group; demographic parity and equalized odds differences
5. **Explainability:**
   - **SHAP:** global feature importance (bar plot), beeswarm plot and waterfall plot for one patient
   - **LIME:** local explanation of the same patient (HTML view, chart and table)
6. **Save the model** with joblib (`fairness_model_v1.pkl`)

## Improvements Beyond the Lab

- Impossible zeros (glucose, blood pressure, skin thickness, insulin, BMI) treated as missing values and replaced with training medians
- Clear age-group labels (21-30 instead of 20-30) and group sizes (`count`) in the fairness table
- Fairness charts as one panel per metric with the overall value as a reference line; summary fairness metrics added
- Note: the Fairlearn Dashboard was removed from the `fairlearn` library, so the `MetricFrame` results are plotted instead
- SHAP now explains the model's score (log-odds) instead of only the 0/1 label; beeswarm and waterfall plots added
- **Bug fixed:** LIME `explain_instance` raised `KeyError: 0` with current pandas; it now receives a NumPy array
- **Bug fixed:** `exp.show_in_notebook()` fails with new IPython versions; the HTML is shown with `IPython.display`
- Check that the saved model loads and gives the same predictions

## Key Findings

- Accuracy is about 0.71 on the test set, with a recall of 0.67 for diabetic patients.
- Error rates are not equal across age groups: patients aged 31–60 get more false positives, and diabetic patients aged 21–30 are detected less often. Groups over 50 are small, so their results are uncertain.
- SHAP and LIME agree that **glucose** and **BMI** are the strongest drivers of the prediction.

## Repository Contents

| File | Description |
|---|---|
| `Lesson_14_Lab_Ethical_Analysis.ipynb` | Colab notebook with code, comments and outputs |
| `Lesson_14_Lab_Ethical_Analysis.pdf` | PDF copy of the notebook with outputs |
| `README.md` | Project description and instructions |

## How to Run

1. Open `Lesson_14_Lab_Ethical_Analysis.ipynb` in **Google Colab** (or Jupyter).
2. Select **Runtime → Run all**. The first cell installs the libraries and the dataset loads from its public URL.
3. A GPU is not needed.

## Technologies

Python · Google Colab · pandas · NumPy · scikit-learn · imbalanced-learn · Fairlearn · SHAP · LIME · Matplotlib · Git/GitHub

---

*AI tools (Claude) were used to support code development, code review, visualizations and report writing.*
