import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Turbomachinery Maintenance", layout="centered")
model = joblib.load("maintenance_model.pkl")

st.title("Turbomachinery Predictive Maintenance")
st.write("Enter real-time sensor readings to check failure risk and crew dispatch.")

col1, col2 = st.columns(2)
with col1:
    temp = st.number_input("Temperature", value=75.0)
    vib = st.number_input("Vibration", value=50.0)
    hum = st.number_input("Humidity", value=55.0)
with col2:
    press = st.number_input("Pressure", value=3.0)
    energy = st.number_input("Energy Consumption", value=2.75)

if st.button("Predict Maintenance"):
    input_df = pd.DataFrame(
        [[temp, vib, hum, press, energy]],
        columns=['temperature', 'vibration', 'humidity', 'pressure', 'energy_consumption']
    )
    prob = model.predict_proba(input_df)[0, 1]

    if prob >= 0.50:
        st.error(f"RED ALERT — Maintenance Required (Failure Probability: {prob:.1%})")
        if temp > 90 and vib > 80:
            st.warning("**Work Order:** Dispatch Multi-Discipline Emergency Crew (Heat + Vibration)")
        elif temp > 90:
            st.warning("**Work Order:** Dispatch Heat Exchanger & Lubrication Crew")
        elif vib > 80:
            st.warning("**Work Order:** Dispatch Bearing & Dynamic Balance Team")
        else:
            st.warning("**Work Order:** Dispatch General Diagnostic Team")
    else:
        st.success(f"GREEN — Normal Operation (Failure Probability: {prob:.1%})")
        st.info("**Work Order:** No Action Required")