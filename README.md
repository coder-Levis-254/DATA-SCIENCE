# Accident Severity Prediction Model

This repository contains a machine learning model that predicts accident severity based on various factors such as vehicle speed, weather conditions, and driver characteristics.

## Project Structure

- `Assignment_2.ipynb`: Main notebook containing the accident severity prediction model
- `outputs/accident_model_outputs/`: Directory containing model outputs
  - `accident_severity_pipeline.joblib`: Trained model pipeline
  - `synthetic_accidents.csv`: Generated synthetic dataset
  - `actual_vs_predicted.png`: Visualization of model predictions
  - `top_coefficients.png`: Feature importance visualization

## Requirements

- Python 3.x
- Required packages:
  - numpy
  - pandas
  - scikit-learn
  - joblib
  - matplotlib

## Usage

Open and run the `Assignment_2.ipynb` notebook to:
1. Generate synthetic accident data
2. Train the prediction model
3. Evaluate model performance
4. Make predictions on new cases
5. Generate visualizations

## Model Details

The model uses a Linear Regression pipeline with:
- Standard scaling for numeric features
- One-hot encoding for categorical features
- Feature importance analysis
- Performance metrics (R², MAE, RMSE)