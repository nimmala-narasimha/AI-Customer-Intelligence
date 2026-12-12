
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Load IBM dataset
data = pd.read_csv("data/ibm_customers_cleaned.csv")

# Separate features and target
X = data.drop(columns=["Churn"])
y = data["Churn"].map({"No": 0, "Yes": 1})

# Match original training preprocessing
X = pd.get_dummies(X, drop_first=True)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train Logistic Regression
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Get churn probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# Test different thresholds
thresholds = [0.50, 0.45, 0.40, 0.35, 0.30]

results = []

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1 Score": f1_score(y_test, predictions)
    })

results_df = pd.DataFrame(results)

print("\nLOGISTIC REGRESSION THRESHOLD ANALYSIS")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "logistic_threshold_results.csv",
    index=False
)

print("\nThreshold analysis completed!")
