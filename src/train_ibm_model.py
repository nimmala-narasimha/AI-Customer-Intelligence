
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load cleaned IBM dataset
data = pd.read_csv("data/ibm_customers_cleaned.csv")

# Separate input features and target
X = data.drop(columns=["Churn"])
y = data["Churn"].map({"No": 0, "Yes": 1})

# Convert categorical columns into numerical columns
X = pd.get_dummies(X, drop_first=True)

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Train model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
print("\nMODEL ACCURACY")
print(accuracy_score(y_test, predictions))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    target_names=["Retained", "Churned"]
))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, predictions))

# Save model and feature columns
Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/ibm_churn_model.pkl")
joblib.dump(X.columns.tolist(), "models/ibm_model_columns.pkl")

print("\nIBM MODEL TRAINED AND SAVED SUCCESSFULLY!")
