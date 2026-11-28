
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# Application configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Wellness Tourism Package Prediction",
    page_icon="✈️",
    layout="wide"
)

# --------------------------------------------------
# Load trained model
# --------------------------------------------------

MODEL_PATH = Path(__file__).parent / "best_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# --------------------------------------------------
# Application title and description
# --------------------------------------------------

st.title("Wellness Tourism Package Prediction")

st.write(
    "Enter the customer details below to predict whether "
    "the customer is likely to purchase the Wellness Tourism Package."
)

st.divider()

# --------------------------------------------------
# Customer input form
# --------------------------------------------------

with st.form("customer_prediction_form"):

    st.subheader("Customer Details")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age",
            min_value=18.0,
            max_value=61.0,
            value=35.0,
            step=1.0
        )

        contact = st.selectbox(
            "Type of Contact",
            ["Self Enquiry", "Company Invited"]
        )

        city_tier = st.selectbox(
            "City Tier",
            [1, 2, 3]
        )

        occupation = st.selectbox(
            "Occupation",
            ["Salaried", "Small Business", "Large Business", "Free Lancer"]
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        persons_visiting = st.number_input(
            "Number of Persons Visiting",
            min_value=1,
            max_value=5,
            value=3,
            step=1
        )

        marital_status = st.selectbox(
            "Marital Status",
            ["Married", "Single", "Divorced"]
        )

        number_of_trips = st.number_input(
            "Number of Trips",
            min_value=1.0,
            max_value=22.0,
            value=3.0,
            step=1.0
        )

        passport = st.selectbox(
            "Does the customer have a passport?",
            ["Yes", "No"]
        )

    with col2:
        duration = st.number_input(
            "Duration of Pitch",
            min_value=5.0,
            max_value=127.0,
            value=15.0,
            step=1.0
        )

        followups = st.number_input(
            "Number of Follow-ups",
            min_value=1.0,
            max_value=6.0,
            value=4.0,
            step=1.0
        )

        product_pitched = st.selectbox(
            "Product Pitched",
            ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"]
        )

        property_star = st.selectbox(
            "Preferred Property Star",
            [3, 4, 5]
        )

        pitch_satisfaction = st.selectbox(
            "Pitch Satisfaction Score",
            [1, 2, 3, 4, 5]
        )

        own_car = st.selectbox(
            "Does the customer own a car?",
            ["Yes", "No"]
        )

        children_visiting = st.number_input(
            "Number of Children Visiting",
            min_value=0.0,
            max_value=3.0,
            value=0.0,
            step=1.0
        )

        designation = st.selectbox(
            "Designation",
            ["Executive", "Manager", "Senior Manager", "AVP", "VP"]
        )

        monthly_income = st.number_input(
            "Monthly Income",
            min_value=1000.0,
            max_value=98678.0,
            value=25000.0,
            step=500.0
        )

    st.divider()

    submitted = st.form_submit_button(
        "Predict Purchase",
        use_container_width=True
    )

# --------------------------------------------------
# Generate prediction
# --------------------------------------------------

if submitted:

    input_data = {
        "Age": age,
        "TypeofContact": contact,
        "CityTier": city_tier,
        "DurationOfPitch": duration,
        "Occupation": occupation,
        "Gender": gender,
        "NumberOfPersonVisiting": persons_visiting,
        "NumberOfFollowups": followups,
        "ProductPitched": product_pitched,
        "PreferredPropertyStar": property_star,
        "MaritalStatus": marital_status,
        "NumberOfTrips": number_of_trips,
        "Passport": 1 if passport == "Yes" else 0,
        "PitchSatisfactionScore": pitch_satisfaction,
        "OwnCar": 1 if own_car == "Yes" else 0,
        "NumberOfChildrenVisiting": children_visiting,
        "Designation": designation,
        "MonthlyIncome": monthly_income
    }

    # Create input DataFrame in training feature order
    input_df = pd.DataFrame([input_data])

    # Generate prediction
    prediction = model.predict(input_df)[0]

    # Generate purchase probability
    probability = model.predict_proba(input_df)[0][1]

    st.subheader("Prediction Result")

    st.metric(
        label="Predicted Purchase Probability",
        value=f"{probability:.2%}"
    )

    if prediction == 1:
        st.success(
            "The customer is predicted to purchase the Wellness Tourism Package."
        )
    else:
        st.info(
            "The customer is predicted not to purchase the Wellness Tourism Package."
        )

    st.caption(
        "The prediction is based on the trained machine learning model "
        "and should be used as a decision-support input."
    )
