from pathlib import Path

import pandas as pd
import streamlit as st


# let's create a simple ui 


st.title("GEC Ramnagra")
st.caption("Welcome to the GEC Ramnagra app!")
# create simple ui for ml model to predict the student performance based on the input features

st.subheader("Student Performance Prediction")
st.info("Please enter the following details to predict the student's performance.")

# create input fields for the student's details
age = st.number_input("Age", min_value=0, max_value=100)
gender = st.selectbox("Gender", ["Male", "Female"])
parental_education = st.selectbox("Parental Education", ["High School", "Bachelor's", "Master's"])
study_hours_per_week = st.number_input("Study Hours per Week", min_value=0, max_value=20)
attendance_rate = st.slider("Attendance Rate", min_value=0.0, max_value=1.0, step=0.1)



