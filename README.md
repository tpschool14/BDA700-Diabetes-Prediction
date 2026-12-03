
# Diabetes Prediction Application

## Project Description
This project uses ML to predict Diabetes outcomes based on clinical and demographic data. 2 models (Logistic Regression and Random Forest classifier) were evaluated to determine the approach that was most effective in predicting diabetes outcomes. The selected classification model was then integrated into an interactive Streamlit application in which users can enter their data through a step by step questionnaire to receive a prediction and an estimated probability of having the disease.

## Dataset
Pima Indians Diabetes Dataset contains 768 records and 8 predictor variables. It contains clinical and demographic data of women of Pima Indian background aged 21 and older. The dataset has 1 binary target variable, where 0 represents a no/negative diabetes result and 1 indicates a positive diabetes result. While examining the dataset, a class imbalance was found in which 568 patients of the 768 records were negative and only 268 were positive; this issue has been addressed throughout our modeling. Additionally, the original dataset did not contain header cols; the headers were added during preprocessing. 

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
The model was trained on a specific population and may not generalize to other populations. This application is for educational purposes only and is not intended for medical diagnosis.
