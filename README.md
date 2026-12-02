
# Diabetes Prediction Application

## Project Description
This project was developed for BDA700 Health Analytics.
It uses machine learning to predict diabetes outcomes
based on clinical and demographic information.

## Dataset
Pima Indians Diabetes Dataset, containing 768 records
and eight predictor variables.

## Methodology
- Data exploration and cleaning
- Handling invalid zero values
- Median imputation
- Feature scaling
- 80/20 training and testing split
- Logistic Regression classification
- Model evaluation using accuracy, precision,
  recall, F1-score and confusion matrix

## How to Run the Application

Install the required libraries:

    pip install -r requirements.txt

Run the application:

    streamlit run classification_app.py

## Limitations
The model was trained on a specific population and
may not generalize to other populations.

This application is for educational purposes only
and is not intended for medical diagnosis.
