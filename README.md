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

### Cross-Validation Results

To further evaluate model generalisation and predictive stability, five-fold stratified cross-validation was performed on the training subset, using Accuracy, ROC-AUC and Log Loss as evaluation metrics. The standard deviation of accuracy across folds was also calculated to assess performance variability.

| Model | Mean CV Accuracy (%) | Accuracy SD (pp) | CV ROC-AUC | CV Log Loss |
|---|---:|---:|---:|---:|
| Logistic Regression | 81.5483 | 2.8558 | 0.8582 | 0.4422 |
| Decision Tree | 77.0837 | 2.7233 | 0.7465 | 7.5871 |
| Random Forest | 79.5246 | 5.2823 | 0.8381 | 1.2942 |
| Gradient Boosting | 81.6891 | 3.9245 | 0.8581 | 0.4373 |
| XGBoost | **82.6984** | 3.9533 | 0.8643 | 0.4300 |
| LightGBM | 82.1239 | 3.3862 | 0.8576 | 0.4388 |
| Voting: All Six | 81.8351 | 3.6284 | 0.8611 | 0.4404 |
| Voting: Without DT | 82.5566 | 3.2883 | **0.8656** | 0.4272 |
| Voting: Without LR | 81.2574 | 3.9571 | 0.8575 | 0.4543 |
| Voting: Without DT & LR | 82.4096 | 4.0777 | 0.8634 | 0.4352 |
| Voting: Boosting Only | 82.4096 | 4.0777 | 0.8631 | 0.4308 |
| Voting: LR + Boosting | 82.5566 | 3.1270 | 0.8649 | **0.4256** |

### Analysis and Discussion

- **Predictive accuracy:** XGBoost achieved the highest mean cross-validation accuracy of 82.70%.
- **Discriminative performance:** Removing the Decision Tree from the soft-voting ensemble resulted in the highest ROC-AUC of 0.8656.
- **Probabilistic performance:** Combining Logistic Regression with boosting-based classifiers achieved the lowest Log Loss of 0.4256.
- **Predictive stability:** Selected ensembles exhibited lower accuracy variability across folds than XGBoost.

These experimental results suggest that increasing the number of classifiers in an ensemble does not necessarily improve its generalisation performance. Ensemble composition influences the trade-off between classification accuracy, discriminative ability, probabilistic predictive performance and stability.

Considering these evaluation metrics, the soft-voting ensemble excluding the Decision Tree was selected for the final submission, achieving a Kaggle public leaderboard accuracy of **78.468%**.

However, the relatively small differences between the leading models do not establish statistically significant superiority. Further investigation through repeated cross-validation and statistical comparison would be beneficial.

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

