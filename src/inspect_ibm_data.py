
import pandas as pd

# Load IBM dataset
data = pd.read_csv("data/raw/Telco-Customer-Churn.csv")

# Display basic information
print("\nDATASET SHAPE")
print(data.shape)

print("\nFIRST 5 CUSTOMERS")
print(data.head())

print("\nCOLUMN NAMES")
print(data.columns.tolist())

print("\nDATA TYPES")
print(data.info())

print("\nMISSING VALUES")
print(data.isnull().sum())

print("\nCHURN DISTRIBUTION")
print(data["Churn"].value_counts())
print("\nIBM DATASET COLUMNS:")
print(data.columns.tolist())

print("\nFIRST CUSTOMER RECORD:")
print(data.iloc[0])