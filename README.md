# Customer Churn Prediction System

## Problem Statement
Predict whether a telecom customer will churn (leave the service)
based on historical customer data using Machine Learning.

## Dataset
Source: IBM Telco Customer Churn Dataset
Rows: 7,043 customers
Features: 21 columns
Target: Churn (Yes / No)

## Steps Performed
1. Data Loading and Exploration (EDA)
2. Missing Value Handling using Median Imputation
3. Data Cleaning (Duplicates, Outliers, Whitespace)
4. Label Encoding on binary columns
5. One-Hot Encoding on categorical columns
6. Feature Scaling using StandardScaler
7. Model Training: Logistic Regression and KNN
8. Evaluation: Accuracy, Precision, Recall, F1-Score,
   Confusion Matrix, ROC-AUC, Precision-Recall Curve
9. Overfitting vs Underfitting Analysis with Learning Curves

## Results

| Model               | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---------------------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.82     | 0.68      | 0.60   | 0.64     | 0.85    |
| KNN (best K)        | 0.77     | 0.57      | 0.52   | 0.54     | 0.78    |

Best Model: Logistic Regression


## Visualizations

### EDA Visualizations
![EDA](images/eda_visualizations.png)

### Confusion Matrices
![Confusion Matrix](images/confusion_matrices.png)

### ROC Curves
![ROC Curve](images/roc_curves.png)

### Precision-Recall Curves
![PR Curve](images/precision_recall_curves.png)

### Learning Curves
![Learning Curves](images/learning_curves.png)

### Model Comparison
![Model Comparison](images/model_comparison.png)

## Key Findings
- Month-to-month contract customers churn the most
- Higher monthly charges increase churn probability
- Short tenure customers (under 12 months) are highest risk
- Logistic Regression outperforms KNN across all metrics

## Project Structure
customer-churn-prediction/
│
├── Customer_Churn_Prediction.ipynb
├── README.md
│
└── images/
    ├── eda_visualizations.png
    ├── boxplots_outliers.png
    ├── knn_k_selection.png
    ├── confusion_matrices.png
    ├── roc_curves.png
    ├── precision_recall_curves.png
    ├── learning_curves.png
    └── model_comparison.png

## Libraries Used

| Library | Purpose |
|---------|---------|
| Pandas | Data loading and manipulation |
| NumPy | Numerical computations |
| Matplotlib | Data visualizations |
| Seaborn | Statistical visualizations |
| Scikit-learn | ML models and evaluation |

## How to Run
1. Open notebook in Google Colab
2. Run all cells in order
3. Runtime → Run All

## Author
Muhammad Mohsin
LinkedIn: www.linkedin.com/in/muhammad-mohsin-5a1bb9365
GitHub: https://github.com/muhammadmohsin-ml
