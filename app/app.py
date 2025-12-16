import os
import streamlit as st
import pandas as pd
import joblib

# ----------------------------
# Load trained model & metadata
# ----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "random_forest_model.pkl1"))
feature_names = joblib.load(os.path.join(BASE_DIR, "feature_names.pkl1"))

# ----------------------------
# Prepare input template
# ----------------------------
def prepare_input():
    return pd.DataFrame(
        data=[[0] * len(feature_names)],
        columns=feature_names
    )

# ----------------------------
# App UI
# ----------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="centered"
)

st.title("Customer Churn Prediction App")
st.write(
    "This app predicts whether a telecom customer is likely to churn "
    "based on their service and billing details."
)

st.divider()

# ----------------------------
# User Inputs
# ----------------------------
st.subheader("Enter Customer Details")

tenure = st.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
total_charges = st.number_input("Total Charges", min_value=0.0, value=2000.0)

contract = st.selectbox(
    "Contract Type",
    ["Month-to-month", "One year", "Two year"]
)

internet_service = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

payment_method = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

st.divider()

# ----------------------------
# Build model input
# ----------------------------
input_df = prepare_input()

# Numeric features
input_df.loc[0, "tenure"] = tenure
input_df.loc[0, "MonthlyCharges"] = monthly_charges
input_df.loc[0, "TotalCharges"] = total_charges

# Contract encoding
if contract == "Month-to-month":
    input_df.loc[0, "Contract_Month-to-month"] = 1
elif contract == "One year":
    input_df.loc[0, "Contract_One year"] = 1
else:
    input_df.loc[0, "Contract_Two year"] = 1

# Internet service encoding
if internet_service == "DSL":
    input_df.loc[0, "InternetService_DSL"] = 1
elif internet_service == "Fiber optic":
    input_df.loc[0, "InternetService_Fiber optic"] = 1
else:
    input_df.loc[0, "InternetService_No"] = 1

# Payment method encoding
if payment_method == "Electronic check":
    input_df.loc[0, "PaymentMethod_Electronic check"] = 1
elif payment_method == "Mailed check":
    input_df.loc[0, "PaymentMethod_Mailed check"] = 1
elif payment_method == "Bank transfer (automatic)":
    input_df.loc[0, "PaymentMethod_Bank transfer (automatic)"] = 1
else:
    input_df.loc[0, "PaymentMethod_Credit card (automatic)"] = 1

# ----------------------------
# Prediction
# ----------------------------
if st.button("Predict Churn"):
    # Ensure feature alignment
    input_df = input_df[feature_names]

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"High Risk of Churn ({probability*100:.2f}%)")
        st.write("Recommended action: apply retention or contract upgrade strategy.")
    else:
        st.success(f"Low Risk of Churn ({(1 - probability)*100:.2f}%)")
        st.write("Customer is likely to stay.")
