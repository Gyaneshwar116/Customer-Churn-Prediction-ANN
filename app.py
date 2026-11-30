
import streamlit as st
import numpy as np
import pandas as pd
import joblib

from tensorflow.keras.models import load_model

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# Load trained model and preprocessor
@st.cache_resource
def load_artifacts():
    model = load_model("tuned_ann.keras")
    preprocessor = joblib.load("churn_preprocessor.pkl")
    return model, preprocessor


model, preprocessor = load_artifacts()

# Application title
st.title("📊 Customer Churn Prediction")
st.write("Predict whether a bank customer is likely to leave.")

st.divider()

# Customer information form
with st.form("customer_form"):

    st.subheader("Customer Information")

    col1, col2 = st.columns(2)

    with col1:
        credit_score = st.number_input(
            "Credit Score", 300, 900, 600
        )

        geography = st.selectbox(
            "Geography", ["France", "Germany", "Spain"]
        )

        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        age = st.number_input(
            "Age", 18, 100, 35
        )

        tenure = st.number_input(
            "Tenure (Years)", 0, 10, 5
        )

    with col2:
        balance = st.number_input(
            "Balance", min_value=0.0, value=5000.0
        )

        products = st.selectbox(
            "Number of Products", [1, 2, 3, 4]
        )

        credit_card = st.selectbox(
            "Has Credit Card", ["Yes", "No"]
        )

        active_member = st.selectbox(
            "Is Active Member", ["Yes", "No"]
        )

        salary = st.number_input(
            "Estimated Salary", min_value=0.0, value=50000.0
        )

    predict = st.form_submit_button(
        "Predict Churn", use_container_width=True
    )


# Prediction
if predict:

    input_data = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": products,
        "HasCrCard": 1 if credit_card == "Yes" else 0,
        "IsActiveMember": 1 if active_member == "Yes" else 0,
        "EstimatedSalary": salary
    }])

    # Apply saved preprocessing
    processed_data = preprocessor.transform(input_data)

    if hasattr(processed_data, "toarray"):
        processed_data = processed_data.toarray()

    processed_data = np.asarray(
        processed_data, dtype=np.float32
    )

    # Get churn probability
    probability = float(
        np.ravel(model.predict(processed_data, verbose=0))[0]
    )

    # Display results
    st.divider()
    st.subheader("Prediction Result")

    st.metric(
        "Churn Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(np.clip(probability, 0, 1)))

    if probability >= 0.5:
        st.error("⚠️ Customer is likely to EXIT")

        st.write(
            "The model predicts that this customer is more "
            "likely to leave the bank."
        )

    else:
        st.success("✅ Customer is likely to STAY")

        st.write(
            "The model predicts that this customer is more "
            "likely to continue using the bank's services."
        )

    #st.caption(
   #      "Prediction is based on the ANN model using a "
   #     "classification threshold of 0.50."
    #)

