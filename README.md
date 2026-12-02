# Hotel Booking Cancellation Prediction

## 1. Project Overview
This project addresses high hotel booking cancellation rates that disrupt revenue management, pricing, and resource allocation. Using historical reservation data, we build and evaluate machine learning classification models to predict booking cancellations and identify key behavioral drivers (such as lead time, special requests, and room price) to support data-driven overbooking and deposit policies.

## 2. Dataset
- **Data source:** Hotel Booking Cancellation dataset (Kaggle)
- **Number of observations:** 36,285 raw records (33,312 records after outlier removal and preprocessing)
- **Number of features:** 17 original variables (30 features after engineering; top 20 selected via ANOVA F-test)
- **Target variable:** `booking_status` (Binary: `1` = Canceled, `0` = Not Canceled)

## 3. Methodology
- **Exploratory Data Analysis (EDA):** Univariate, bivariate, and Pearson correlation analyses across booking timing, pricing, market segments, and customer engagement.
- **Data Preprocessing:** Removed non-predictive identifiers (`Booking_ID`), verified missing values, and removed extreme outliers using the Interquartile Range (IQR) method.
- **Feature Engineering & Selection:** Encoded target labels, decomposed reservation dates into `Day`, `Month`, and `Year`, applied One-Hot Encoding (`pd.get_dummies()`), and selected the top 20 features using `SelectKBest` (`f_classif`).
- **Machine Learning Models:** Trained four classifiers using an 80/20 stratified train-test split, followed by hyperparameter tuning (`RandomizedSearchCV` with 3-fold CV) on the best-performing model.
- **Model Evaluation:** Evaluated using Confusion Matrix, Accuracy, Precision, Recall, F1-Score, ROC-AUC, and feature importance scores.

## 4. Models
- Logistic Regression (Test Accuracy: `76.77%`)
- K-Nearest Neighbors (KNN) (Test Accuracy: `85.04%`)
- Decision Tree (Test Accuracy: `85.82%`)
- Random Forest (Baseline Test Accuracy: `89.75%`; Tuned Test Accuracy: `88.97%`)

## 5. Results
Performance of the **Tuned Random Forest** model (`n_estimators=200`, `max_depth=20`, `min_samples_split=5`, `min_samples_leaf=2`) on the test set:

| Metric | Not Canceled (0) | Canceled (1) | Overall |
| :--- | :---: | :---: | :---: |
| **Accuracy** | - | - | **88.97%** |
| **Precision** | 0.92 | 0.82 | - |
| **Recall** | 0.92 | 0.83 | - |
| **F1-Score** | 0.92 | 0.82 | - |
| **ROC-AUC** | - | - | **0.9485** |

**Key Predictors (Feature Importance):** `Lead time` (0.3399), `Special requests` (0.1524), `Average room price` (0.1346), and `Booking month` (0.0974).

## 6. Technologies
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn.

## 7. How to Run
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Luke-2105/Hotel-Booking-Cancellation-Prediction.git](https://github.com/Luke-2105/Hotel-Booking-Cancellation-Prediction.git)
   cd Hotel-Booking-Cancellation-Prediction
