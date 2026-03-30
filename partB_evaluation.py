import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix


# Load data
df = pd.read_csv("suv_data.csv")

# Encode
df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})

X = df[["Age", "EstimatedSalary"]]
y = df["Purchased"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------
# Train Model
# -------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# -------------------------
# Prediction
# -------------------------
y_pred = model.predict(X_test)

# -------------------------
# Metrics
# -------------------------
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("Accuracy:", acc)
print("Confusion Matrix:\n", cm)


# -------------------------
# Interpretation (IMPORTANT)
# -------------------------
print("\nInterpretation:")
print("Model predicts whether a customer will purchase SUV.")
print("Accuracy shows overall correctness.")
print("Confusion matrix shows TP, TN, FP, FN.")


# -------------------------
# Compare splits (IMPROVEMENT)
# -------------------------
for size in [0.3, 0.25]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=size, random_state=42
    )

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print(f"\nTest size {size} Accuracy:", accuracy_score(y_test, pred))