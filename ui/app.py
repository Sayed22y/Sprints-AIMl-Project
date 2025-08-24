
import streamlit as st
import pandas as pd
from pathlib import Path
import numpy as np
import joblib

st.set_page_config(page_title="Heart Disease Risk Predictor", page_icon="❤️", layout="centered")
st.title("Heart Disease Risk Predictor")

BASE_DIR = Path(__file__).resolve().parent.parent  
pre = joblib.load(BASE_DIR / "models" / "preprocessor.pkl")
model = joblib.load(BASE_DIR / "models" / "final_model.pkl")


st.subheader("Input Features")
uploaded = st.file_uploader("Upload CSV with a single record", type=["csv"])
manual = st.checkbox("Enter values manually")

def predict_df(df):
    X = pre.transform(df)
    y = model.predict_proba(X)[:,1] if hasattr(model, "predict_proba") else model.decision_function(X)
    return y

if uploaded is not None:
    df = pd.read_csv(uploaded)
    preds = predict_df(df)
    st.write({"risk_probability": float(preds[0]) if len(preds)==1 else preds.tolist()})
elif manual:
    st.info("Enter feature names exactly as in the training data.")
    sample_cols = st.text_input("Comma-separated feature names")
    sample_vals = st.text_input("Comma-separated values")
    if st.button("Predict"):
        cols = [c.strip() for c in sample_cols.split(",") if c.strip()]
        vals = [v.strip() for v in sample_vals.split(",") if v.strip()]
        df = pd.DataFrame([vals], columns=cols)
        preds = predict_df(df)
        st.write({"risk_probability": float(preds[0])})
else:
    st.write("Upload a CSV or enter values manually.")
