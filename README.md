# Titanic-Survival-Prediction

A statistical machine learning project investigating model generalisation, feature engineering and ensemble learning through the Kaggle Titanic survival prediction challenge with Python.

## 1. Project Overview

This project extends the Titanic survival prediction task from Kaggle, aiming to predict passenger survival through statistical analysis and machine learning. The project implements an end-to-end machine learning workflow, including exploratory data analysis, data preprocessing, feature engineering, model comparison, ensemble learning, ablation studies and cross-validation.

Beyond predictive accuracy, the project investigates the generalisation performance of different classification algorithms and how model selection and ensemble composition influence predictive performance.

## 2. Methodology

### Exploratory Data Analysis (EDA)

- Examined the relationships between passenger characteristics and survival probabilities.
- Analysed the influence of gender, passenger class, age, family structure and cabin information on survival.
- Visualised statistical patterns using Matplotlib and Seaborn.

### Data Preprocessing and Feature Engineering

- Handled missing values through mode imputation and group-specific imputation.
- Extracted passenger titles to estimate missing age categories.
- Constructed new features, including family size, travelling alone, age group and cabin availability.
- Applied numerical encoding to categorical variables.

### Model Development

Implemented and compared six classification algorithms:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM

### Ensemble Learning and Ablation Studies

Constructed soft-voting ensembles by aggregating predicted probabilities from different classifiers. Conducted ablation experiments across six model combinations to investigate the contribution of individual classifiers and the influence of ensemble composition on predictive performance.

### Model Evaluation and Generalisation

Evaluated models using three complementary metrics:

- **Accuracy:** Classification performance.
- **ROC-AUC:** Discriminative ability.
- **Log Loss:** Quality of probabilistic predictions.

Implemented five-fold stratified cross-validation to assess generalisation performance and model stability, comparing both mean predictive performance and variability across folds.

## 3. Results

| Model | Validation Accuracy | ROC-AUC | Log Loss |
|---|---:|---:|---:|
| Logistic Regression | 78.17% | 0.8657 | 0.4232 |
| Decision Tree | 80.71% | 0.7784 | 6.6276 |
| Random Forest | 84.26% | 0.8963 | 0.8810 |
| Gradient Boosting | 81.73% | 0.9078 | 0.3675 |
| XGBoost | 85.28% | 0.9094 | 0.3555 |
| LightGBM | 82.74% | 0.9098 | 0.3560 |
| Soft Voting (All Models) | **85.79%** | 0.9045 | 0.3631 |
| Soft Voting (Without DT) | 84.77% | 0.9078 | 0.3614 |

The experiments demonstrated that including more classifiers does not necessarily improve every aspect of predictive performance. In particular, removing the Decision Tree from the ensemble improved ROC-AUC and Log Loss, despite a slight decrease in validation accuracy.

The final five-model soft-voting ensemble achieved:

- **Kaggle public leaderboard accuracy: 78.468%**
- **Mean cross-validation accuracy: 82.56%**
- **Cross-validation ROC-AUC: 0.8656**
- **Cross-validation accuracy standard deviation: 3.29 percentage points**

## 4. Key Findings

- Model selection should consider multiple evaluation metrics rather than relying solely on classification accuracy.
- Individual model performance does not necessarily translate into a positive contribution to ensemble performance.
- Ensemble composition influences both discriminative ability and the quality of probabilistic predictions.
- Cross-validation provides a more comprehensive assessment of model generalisation and stability than a single validation split.

## 5. Technologies Used

Python · NumPy · Pandas · Matplotlib · Seaborn · Scikit-learn · XGBoost · LightGBM · Jupyter Notebook

## 6. Future Improvements

- Systematic hyperparameter optimisation.
- More comprehensive feature engineering to extract more information, including numerical encoding and one-hot encoding.
- Investigation of model diversity and prediction-error correlations.
- Probability calibration and uncertainty quantification.
- Weighted voting and stacking-based ensemble methods.

## 7. Reproducibility

### Dataset

The dataset is available from the [Kaggle Titanic Competition](https://www.kaggle.com/competitions/titanic/data).

### Instructions

1. Clone this repository.
2. Download `train.csv` and `test.csv` from Kaggle.
3. Place both files in a folder named `data`.
4. Install the required dependencies using `pip install -r requirements.txt`.
5. Open `titanic-survival-prediction.ipynb` and execute all cells.

