import pandas as pd

# Step 1: Load customer dataset
data = pd.read_csv("data/customers.csv")

# Step 2: Total customers
total_customers = len(data)

# Step 3: Gender analysis
gender_count = data["gender"].value_counts()

# Step 4: Churn analysis
churn_count = data["churn"].value_counts()

# Step 5: Average monthly charges
average_charges = data["monthly_charges"].mean()

# Step 6: Calculate churn percentage
churned_customers = (data["churn"] == "Yes").sum()
churn_percentage = (churned_customers / total_customers) * 100

# Display results
print("===== CUSTOMER INTELLIGENCE REPORT =====")

print("\nTotal Customers:", total_customers)

print("\nGender Distribution:")
print(gender_count)

print("\nChurn Distribution:")
print(churn_count)

print("\nAverage Monthly Charges:", round(average_charges, 2))

print("\nCustomers Who Left:", churned_customers)
print("Churn Percentage:", round(churn_percentage, 2), "%")
# Find average customer age
average_age = data["age"].mean()
print("\nAverage Customer Age:", round(average_age, 2))
# Identify customers who left the company
churned_data = data[data["churn"] == "Yes"]

print("\n===== CUSTOMERS WHO LEFT =====")
print(churned_data[["customer_id", "age", "tenure", "monthly_charges"]])