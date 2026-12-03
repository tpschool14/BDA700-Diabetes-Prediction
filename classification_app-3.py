!pip install -q streamlit
import streamlit as st
import pandas as pd
import numpy as np
import joblib

#initial configuration: makes the layout and title centered
st.set_page_config(page_title="Diabetes Prediction", layout="centered")

#load our trained model to be used in application.
#We cache to avoid repeated loads whenever someone uses the model
@st.cache_resource
def load_model():
    return joblib.load("classification_model.joblib")
model= load_model()

#keep track of current page + stores answers
if "page" not in st.session_state:
  st.session_state.page = 0
  st.session_state.answers = {}

#welcome page
if st.session_state.page == 0: #if the current page is 0 or the first page, then will write a quick breif of the application for end users to review
  st.title("Welcome to the Interactive Diabetes Prediction Application")
  st.write("This application uses machine learning to predict diabetes outcomes based on clinical information.")
  st.write("You will be asked eight questions. If you do not know a clinical measurement, select 'I don't know'.")
  st.caption("This model was trained on women of Pima Indian heritage aged 21 or older. Please use fictional patient information.")

  st.subheader("Please select your sex")
  if st.button("Female"):
    st.session_state.page = 1
    st.rerun()

  if st.button("Male"):
    st.session_state.page = -1
    st.rerun()

  if st.button("Other / Prefer not to disclose"):
    st.session_state.page = -1
    st.rerun()

elif st.session_state.page == -1:
  st.title("Before You Continue")
  st.warning("This model was trained exclusively on women of Pima Indian heritage aged 21 or older. Predictions may not be accurate for other populations.")
  st.write("Please acknowledge this limitation before continuing with the questionnaire.")

  if st.button("I Understand"):
    st.session_state.page = 1
    st.rerun()

  if st.button("Go Back"):
    st.session_state.page = 0
    st.rerun()

#questionnaire pages. If the current page number is less than 8, will go through the questions needed to obtain feature values
#Features as previously defined are: Age, # of pregnancies, Glucose level, Blood pressure, skin thickness, insulin levels, BMI and diabetes pedigree function score
#this will create a list that contains each features name (per the df), question and unit of measuring
elif 1<= st.session_state.page <= 8:
  questions= [("age", "What is your age?", "Years"), #page 1
  ("pregnancies", "How many times have you been pregnant?", "Number of pregnancies"),#page 2
  ("glucose", "What is your two-hour blood glucose level?", "mg/dL"),#page 3
  ("blood_pressure", "What is your diastolic blood pressure?", "mmHg, bottom number of blood pressure"),#page 4
  ("skin_thickness", "What is your triceps skinfold thickness?", "mm"),#page 5
  ("insulin", "What is your two-hour insulin level?", "µU/mL"),#page 6
  ("bmi", "What is your BMI?", "kg/m²"),#page 7
  ("diabetes_pedigree_function", "What is your diabetes pedigree function score?", "Family-history-related score")]#page 8

  #get current page number and retreives the list (feature name, question and unit of measuring) associated with that page number
  #numbering starts from 0, so page 1 will be questions[0] and so on
  page= st.session_state.page
  feature, question, unit = questions[page - 1]
  #create a progress bar, how much percent has the user finished the questionnaire
  #end user feature, know how many questions are left before prediction
  st.progress((page - 1) / 8)
  st.caption(f"Question {page} of 8")
  st.header(question)

  #handling unknown values: some values like glucose or skin thickness end users would not know readily
  #this allows users to check off and skip features they do not know
  #Skipped responses are stored as missing values which our pipeline handles (imputation with median)
  unknown = False
  if feature != "age": #age will remain madnitory as users would know their age
    unknown = st.checkbox("I don't know", key=f"unknown_{feature}")
  if unknown:
    value= np.nan
    st.info("The missing value will be handled using median imputation.")
  #Age and preganancies have simple input
  elif feature== "age":
    value= st.number_input(unit, min_value=21, value=None) #min age is 21 as the dataset only contains women aged 21 and older
  elif feature== "pregnancies":
    value= st.number_input(unit, min_value=0, value=None)
  #some people may not know their BMI
  #we have added a simple calculator that calculates this based on their height and weight
  elif feature== "bmi":
    calculate= st.checkbox("Help me calculate my BMI")
    if calculate: #if checked, will calculate using height and weigth input
      height= st.number_input("Height (cm)", min_value=1.0, value=None)
      weight= st.number_input("Weight (kg)", min_value=1.0, value=None)
      value= None
      if height is not None and weight is not None:
        value= weight/ (height/ 100) ** 2
        st.write(f"Your BMI: {value:.2f}")
    #if not checked, takes in a value
    else:
      value = st.number_input(unit, min_value=1.0, value=None)
  elif feature== "diabetes_pedigree_function":
    value= st.number_input(unit, min_value=0.0, value=None, format="%.3f")
  #All other features will have simple
  else:
    value= st.number_input(unit, min_value=1.0, value=None, key=feature)

  #save answer and move to the next question
  if st.button("Next" if page < 8 else "Get Prediction"):
    if value is None:
        st.warning("Please enter a value or select I don't know.")
    else:
        st.session_state.answers[feature] = value
        st.session_state.page += 1
        st.rerun()

#prediction
else:
  st.title("Your Prediction Results")
  features= ["pregnancies", "glucose", "blood_pressure","skin_thickness", "insulin", "bmi","diabetes_pedigree_function", "age"]

  patient= pd.DataFrame([st.session_state.answers], columns=features)
  missing= patient.isna().sum().sum()

  #get prediction
  prediction= model.predict(patient)[0]
  probability= model.predict_proba(patient)[0][1]

  #show prediction
  if prediction== 1:
      st.warning("Predicted outcome: Diabetes")
  else:
      st.info("Predicted outcome: No Diabetes")
  #show models probability
  st.metric("Model estimated probability of diabetes", f"{probability:.1%}")
  #show number of measurements filled out- gives more context into how many features take a median
  st.subheader("Assessment Summary")
  st.write(f"Measurements provided: {8 - missing} of 8")
  st.write(f"Missing measurements: {missing}")

  #alerts: if any responses are missing will throw an informational message, same for if greater than 4 of the 8 responses are given
  if missing > 0:
    st.info("Missing measurements were handled using median imputation and may affect prediction reliability.")
  if missing > 4:
    st.warning("Fewer than four features were provided. The prediction may be less informative as it relies heavily on imputed values.")

  #restart questionnaire
  if st.button("Start New Assessment"):
    st.session_state.page = 0
    st.session_state.answers = {}
    st.rerun()

#footer for the application
st.divider()
st.caption("For educational purposes only. Predictions do not confirm or rule out diabetes and are not a medical diagnosis.")
st.caption("BDA700 | Health Analytics | Milestone 2")
