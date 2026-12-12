
import pandas as pd

# Load IBM dataset
data = pd.read_csv("data/raw/Telco-Customer-Churn.csv")

# Remove customer ID because it is not a useful prediction feature
data = data.drop(columns=["customerID"])

# Convert TotalCharges into numeric format
data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"],
    errors="coerce"
)

# Check missing values
print("Missing values before cleaning:")
print(data.isnull().sum())

# Remove rows with missing TotalCharges
data = data.dropna()

# Save cleaned dataset
data.to_csv("data/ibm_customers_cleaned.csv", index=False)

print("\nCleaned dataset shape:", data.shape)

print("\nChurn distribution:")
print(data["Churn"].value_counts())

print("\nData preparation completed!")
print("\nALL CLEANED DATASET COLUMNS:")
print(data.columns.tolist())

print("\nDATASET SHAPE:")
print(data.shape)