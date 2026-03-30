# Q1 — What is Logistic Regression?

Logistic Regression is a supervised learning algorithm used for classification problems.

Despite its name, it is not used for regression but for predicting probabilities of categorical outcomes.

It uses the sigmoid function to map values between 0 and 1.

---

# Q2 — Train-Test Split & Scaling Code

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Q3 — Confusion Matrix

A confusion matrix is used to evaluate classification models.

It contains:

True Positive (TP)
True Negative (TN)
False Positive (FP)
False Negative (FN)

It helps understand model errors beyond accuracy.
