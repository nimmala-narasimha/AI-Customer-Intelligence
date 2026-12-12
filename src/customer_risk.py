
import pandas as pd

# Load customer data
data = pd.read_csv("data/customers.csv")

# Identify customers who may need attention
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


# Apply risk analysis
data["risk_level"] = data.apply(calculate_risk, axis=1)

# Display results
print("\nCUSTOMER RETENTION INSIGHTS")
print("---------------------------")

print(data[["customer_id", "tenure", "contract",
            "monthly_charges", "risk_level"]])

print("\nRisk Level Summary:")
print(data["risk_level"].value_counts())