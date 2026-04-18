import streamlit as st
import pandas as pd
import joblib

model = joblib.load("KNN_HEART.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

st.title("Heart Diease Predictionnnnn❤️")
st.markdown("provide the following details...")

age = st.slider("Age",18,100,40)
Sex = st.selectbox("SEX",["M","F"])
chest_Pain = st.selectbox("chest pain type",["ATA","NAP","TA","ASY"])
resting_BP = st.number_input("Resting Blood Pressure (mm Hg)",80,200,120)
cholesterol = st.number_input("Cholesterol (mg/dl)",100,600,200)
fasting_BS = st.selectbox("Fasting Blood Sugar > 120 mg/dl",[0,1])
resting_ECG = st.selectbox("Resting ECG",["Normal", "ST","LVH"])
max_hr = st.slider("Max heart rate",60,220,150)
Exercise_Angina = st.selectbox("Exercise_Angina",["Y","N"])
oldpeak = st.slider("Oldpeak",0.0,6.0,1.0)
ST_Slope = st.selectbox("ST_slope",["Up","Flat","Down"])

if st.button("predict"):
    raw_input = {
        "Age":age,
        "RestingBP":resting_BP,
        "Cholesterol":cholesterol,
        "FastingBS":fasting_BS,
        "MaxHR":max_hr,
        "Oldpeak":oldpeak,
        "Sex_" + Sex:1,
        "ChestPainType_"+ chest_Pain:1,
        "RestingECG_" + resting_ECG:1,
        "ExerciseAngina_"+ Exercise_Angina:1,
        "ST_Slope_"+ST_Slope:1
    }

    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    
    input_df = input_df[expected_columns]

    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    if prediction==1:
        st.error("🚭High Risk of Heart Disease")
    else:
        st.success("🙌Low Risk Of Heart Disease")



