import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="AI Customer Intelligence",
    page_icon="📊",
    layout="wide"
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "customers.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
COLUMNS_PATH = BASE_DIR / "models" / "model_columns.pkl"

st.title("📊 AI Customer Intelligence")
st.subheader("Customer Churn Prediction & Retention Dashboard")

# Load dataset
try:
    data = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    st.error("customers.csv not found inside the data folder.")
    st.stop()

# Load trained model
try:
    model = joblib.load(MODEL_PATH)
    model_columns = joblib.load(COLUMNS_PATH)
except FileNotFoundError:
    st.error("Model files not found. Check your models folder.")
    st.stop()
# Customer risk analysis
def calculate_risk(customer):
    risk_score = 0

    if customer["tenure"] <= 6:
        risk_score += 2

    if customer["contract"] == "Month-to-month":
        risk_score += 2

    if customer["monthly_charges"] >= 75:
        risk_score += 1

    if risk_score >= 4:
        return "High Risk"
    elif risk_score >= 2:
        return "Medium Risk"
    else:
        return "Low Risk"

data["risk_level"] = data.apply(calculate_risk, axis=1)

def recommend_action(customer):

    if customer["risk_level"] == "High Risk":
        if customer["tech_support"] == "No":
            return "Provide priority technical support"
        elif customer["contract"] == "Month-to-month":
            return "Offer a long-term contract discount"
        else:
            return "Offer a personalized retention discount"

    elif customer["risk_level"] == "Medium Risk":
        if customer["monthly_charges"] >= 75:
            return "Offer a suitable lower-cost plan"
        else:
            return "Schedule a customer satisfaction check-in"

    else:
        return "Maintain engagement and reward loyalty"


data["recommended_action"] = data.apply(recommend_action, axis=1)

# ---------------- DASHBOARD ----------------
st.header("📈 Business Overview")

total_customers = len(data)
churned_customers = (data["churn"] == "Yes").sum()
retained_customers = (data["churn"] == "No").sum()

churn_rate = (
    churned_customers / total_customers * 100
    if total_customers > 0 else 0
)

average_monthly_charges = data["monthly_charges"].mean()
high_risk = (data["risk_level"] == "High Risk").sum()
medium_risk = (data["risk_level"] == "Medium Risk").sum()
low_risk = (data["risk_level"] == "Low Risk").sum()
# Dashboard metrics
col1, col2, col3, col4 = st.columns(4)
st.subheader("Customer Risk Analysis")

risk_col1, risk_col2, risk_col3 = st.columns(3)

risk_col1.metric("High Risk", int(high_risk))
risk_col2.metric("Medium Risk", int(medium_risk))
risk_col3.metric("Low Risk", int(low_risk))
col1.metric("Total Customers", total_customers)
col2.metric("Churned Customers", int(churned_customers))
col3.metric("Churn Rate", f"{churn_rate:.1f}%")
col4.metric("Average Monthly Charges", f"${average_monthly_charges:.2f}")

st.divider()

# Charts
left_col, right_col = st.columns(2)

with left_col:
    st.subheader("Customer Churn Overview")

    churn_data = pd.Series({
        "Retained": retained_customers,
        "Churned": churned_customers
    })

    st.bar_chart(churn_data)

with right_col:
    st.subheader("Customer Age Distribution")

    age_groups = pd.cut(
        data["age"],
        bins=[0, 20, 30, 40, 50, 60, 100],
        labels=["Under 20", "20–30", "31–40", "41–50", "51–60", "Above 60"]
    )

    age_counts = age_groups.value_counts(sort=False)

    st.bar_chart(age_counts)

# Customer records

st.subheader("🔎 Filter Customers by Risk")

risk_filter = st.multiselect(
    "Select Risk Categories",
    ["High Risk", "Medium Risk", "Low Risk"],
    default=["High Risk", "Medium Risk"]
)

filtered_customers = data[
    data["risk_level"].isin(risk_filter)
]

st.dataframe(
    filtered_customers,
    use_container_width=True
)

csv_report = filtered_customers.to_csv(index=False).encode("utf-8")

st.download_button(
    label="📥 Download Customer Risk Report",
    data=csv_report,
    file_name="customer_risk_report.csv",
    mime="text/csv"
)

st.subheader("💡 AI Customer Retention Recommendations")

recommendation_data = data[
    data["risk_level"].isin(["High Risk", "Medium Risk"])
]

st.dataframe(
    recommendation_data[
        [
            "customer_id",
            "risk_level",
            "monthly_charges",
            "contract",
            "recommended_action"
        ]
    ],
    use_container_width=True
)
st.subheader("Customers Who Have Churned")

churned_data = data[data["churn"] == "Yes"]

if not churned_data.empty:
    st.dataframe(churned_data, use_container_width=True)
else:
    st.info("No churned customers found.")

with st.expander("View All Customer Records"):
    st.dataframe(data, use_container_width=True)

st.divider()

# ---------------- CHURN PREDICTION ----------------

st.header("🤖 Predict Customer Churn")

st.write("Enter customer details to estimate whether the customer may leave.")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Customer Age", 18, 100, 30)
    tenure = st.number_input("Tenure (Months)", 0, 120, 12)
    monthly_charges = st.number_input(
        "Monthly Charges", 0.0, 500.0, 70.0
    )
    total_charges = st.number_input(
        "Total Charges", 0.0, 50000.0, 840.0
    )

with col2:
    gender = st.selectbox("Gender", ["Male", "Female"])

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic"]
    )

    tech_support = st.selectbox("Tech Support", ["Yes", "No"])

if st.button("Predict Customer Churn", type="primary"):

    customer = pd.DataFrame([{
        "age": age,
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "gender": gender,
        "contract": contract,
        "internet_service": internet_service,
        "tech_support": tech_support
    }])

    # Convert categorical values into numerical columns
    customer = pd.get_dummies(customer)

    # Match the columns used during model training
    customer = customer.reindex(
        columns=model_columns,
        fill_value=0
    )

    prediction = model.predict(customer)[0]

    if prediction == 1:
        st.error("Prediction: Customer may leave the company.")
        st.warning("Consider reviewing this customer's retention needs.")
    else:
        st.success("Prediction: Customer may stay with the company.")

# Disclaimer
st.caption(
    "Note: This is a beginner portfolio project using a small practice dataset. "
    "Predictions are for demonstration and are not reliable business forecasts."
)