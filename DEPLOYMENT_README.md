
# Heart Disease Prediction Model Deployment

## Model Information
- Model Type: Logistic Regression (tuned)
- Features Used: ['oldpeak', 'sex', 'ca', 'age', 'exang', 'chol', 'thalach', 'fbs', 'trestbps', 'cp_4.0']
- Target Variable: num (heart disease severity 0-4)
- Pipeline Includes: Feature selection, imputation, scaling, and model

## How to Use

1. Load the pipeline:
```python
import joblib
pipeline = joblib.load('heart_disease_pipeline.pkl')
Prepare input data as a DataFrame with these columns:
['age', 'sex', 'trestbps', 'chol', 'fbs', 'thalach', 'exang', 'oldpeak', 'ca', 'cp_2.0', 'cp_3.0', 'cp_4.0', 'restecg_1.0', 'restecg_2.0', 'slope_2.0', 'slope_3.0', 'thal_6.0', 'thal_7.0']

Make predictions:

python
predictions = pipeline.predict(input_data)
probabilities = pipeline.predict_proba(input_data)
Input Data Requirements
All columns from the original dataset must be present

Missing values will be imputed with median (numerical features)

Features will be automatically selected and scaled

Output
predictions: Array of predicted classes (0-4)

probabilities: Array of probability estimates for each class
