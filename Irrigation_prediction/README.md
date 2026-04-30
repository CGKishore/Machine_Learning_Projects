# Irrigation Prediction using Machine Learning & Deep Learning

This project predicts irrigation requirements based on soil, weather, and crop-related data using Machine Learning and Deep Learning techniques.

The goal is to optimize water usage in agriculture by providing data-driven irrigation decisions.

---

## Features

- End-to-end ML pipeline using scikit-learn
- Feature engineering based on domain knowledge
- Multiple model comparison:
  - Logistic Regression
  - Random Forest
  - XGBoost
  - Artificial Neural Network (ANN)
- Cross-validation using Stratified K-Fold
- Hyperparameter tuning
- Model explainability using SHAP
- Attention-based Neural Network (Advanced)

---

## Dataset

The dataset contains environmental and agricultural parameters such as:

- Soil properties (pH, moisture, organic carbon)
- Weather conditions (temperature, humidity, rainfall)
- Crop details (type, growth stage)
- Irrigation and water source details

### Target Variable
- `Irrigation_Need` → Predicts irrigation requirement (multiclass)

---

##  Data Preprocessing

- Numerical features scaled using `StandardScaler`
- Categorical features encoded using `OneHotEncoder`
- Combined using `ColumnTransformer`
- Pipeline used to ensure consistency and prevent data leakage

---

##  Feature Engineering

Additional features created:

- `Water_Deficit` = Temperature × Sunlight − Rainfall
- `Moisture_Ratio` = Soil Moisture / Humidity
- `Irrigation_Intensity` = Previous Irrigation / Field Area

These features help capture hidden relationships in the data.

---

##  Model Training

Models were trained using a pipeline:

- Logistic Regression
- Random Forest
- XGBoost

Evaluation performed using:

- Stratified K-Fold Cross Validation
- Accuracy Score

---

##  Deep Learning Model (ANN)

An Artificial Neural Network was implemented with:

- Dense layers
- Dropout for regularization
- Batch normalization
- Softmax output for multiclass classification

Early stopping was used to prevent overfitting.

---

##  Attention-Based Model

An attention mechanism was introduced to:

- Learn feature importance dynamically
- Improve interpretability
- Enhance model performance

---

##  Model Evaluation

Models were evaluated using:

- Accuracy
- Cross-validation scores
- Confusion matrix

Comparison helped identify the best-performing model.

---

##  Explainability (SHAP)

SHAP (SHapley Additive exPlanations) was used to interpret model predictions.

### What SHAP provides:
- Global feature importance
- Local explanation for individual predictions
- Feature impact direction (positive/negative)

### Key Insights:
- Temperature and sunlight increase irrigation need
- Rainfall and soil moisture reduce irrigation requirement

TreeExplainer was used for efficient explanation of XGBoost.

---

## 💾 Model Saving

The entire pipeline (preprocessing + model) is saved using `joblib`:

```python
joblib.dump(pipeline, "irrigation_pipeline.pkl")
