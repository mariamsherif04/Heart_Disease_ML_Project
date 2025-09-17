import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 📌 Load trained model
model = joblib.load("models/final_model.pkl")

# 📌 Load feature names
sample_df = pd.read_csv("data/heart_disease_selected.csv")
features = sample_df.drop(columns="target").columns

st.title("❤️ Heart Disease Prediction App")
st.markdown("This app uses a trained Random Forest model to predict the presence of heart disease.")

# 📌 Collect user input
user_input = {}

st.sidebar.header("Input Features")
for feature in features:
    col_data = sample_df[feature]
    if col_data.dtype == float or col_data.nunique() > 10:
        user_input[feature] = st.sidebar.slider(f"{feature}", float(col_data.min()), float(col_data.max()), float(col_data.mean()))
    else:
        user_input[feature] = st.sidebar.selectbox(f"{feature}", sorted(col_data.unique()))

# 📌 Convert to DataFrame
input_df = pd.DataFrame([user_input])

# 📌 Predict
if st.button("Predict"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    st.subheader("🧠 Prediction Result")
    if prediction == 1:
        st.error(f"⚠️ The model predicts presence of heart disease with a probability of {probability:.2f}")
    else:
        st.success(f"✅ The model predicts no heart disease with a probability of {1 - probability:.2f}")
