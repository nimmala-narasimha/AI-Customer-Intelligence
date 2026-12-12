
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load customer dataset
data = pd.read_csv("data/customers.csv")

# 2. Convert text columns into numbers
data = pd.get_dummies(data, columns=[
    "gender",
    "contract",
    "internet_service",
    "tech_support"
])

# 3. Separate input features and target
X = data.drop(["customer_id", "churn"], axis=1)
y = data["churn"].map({"No": 0, "Yes": 1})

# 4. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 5. Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

# 6. Train the model
model.fit(X_train, y_train)

# 7. Make predictions
predictions = model.predict(X_test)

# 8. Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("===== CUSTOMER CHURN MODEL =====")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Stayed", "Churned"],
    zero_division=0
))
import joblib
import os

# Create models folder if needed
os.makedirs("models", exist_ok=True)

# Save trained model
joblib.dump(model, "models/churn_model.pkl")

# Save feature columns for future predictions
joblib.dump(X.columns.tolist(), "models/model_columns.pkl")

print("\nModel saved successfully!")