
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

# ---------------------------------------
# 1. LOAD DATASET
# ---------------------------------------

df = pd.read_csv("data/ibm_customers_cleaned.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# ---------------------------------------
# 2. PREPARE FEATURES AND TARGET
# ---------------------------------------

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

X = df.drop(columns=["Churn"])

# Convert categorical columns
X = pd.get_dummies(X, drop_first=True)

# ---------------------------------------
# 3. LOAD SAVED MODEL AND COLUMNS
# ---------------------------------------

model = joblib.load("models/ibm_churn_model.pkl")

model_columns = joblib.load(
    "models/ibm_model_columns.pkl"
)

X = X.reindex(
    columns=model_columns,
    fill_value=0
)

# ---------------------------------------
# 4. SPLIT DATA
# ---------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ---------------------------------------
# 5. MAKE PREDICTIONS
# ---------------------------------------

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]

# ---------------------------------------
# 6. MODEL EVALUATION
# ---------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(
    y_test, y_probability
)

print("\n========== IBM MODEL PERFORMANCE ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

# ---------------------------------------
# 7. CLASSIFICATION REPORT
# ---------------------------------------

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["No Churn", "Churn"],
        zero_division=0
    )
)

# ---------------------------------------
# 8. CONFUSION MATRIX
# ---------------------------------------

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["No Churn", "Churn"],
    cmap="Blues"
)

plt.title("IBM Churn - Confusion Matrix")
plt.tight_layout()
plt.show()

# ---------------------------------------
# 9. ROC CURVE
# ---------------------------------------

RocCurveDisplay.from_predictions(
    y_test,
    y_probability
)

plt.title("IBM Churn - ROC Curve")
plt.tight_layout()
plt.show()

print("\nIBM MODEL EVALUATION COMPLETED!")