import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# -------------------------
# 1. Load Data
# -------------------------
df = pd.read_csv("suv_data.csv")

print("First 5 rows:\n", df.head())
print("\nShape:", df.shape)
print("\nColumns:", df.columns)

print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())


# -------------------------
# 2. Preprocessing
# -------------------------

# Encode Gender (if present)
if "Gender" in df.columns:
    df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})

# Select features
X = df[["Age", "EstimatedSalary"]]
y = df["Purchased"]

# Handle missing (safe fallback)
X = X.fillna(X.mean())


# -------------------------
# 3. Train-Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# -------------------------
# 4. Feature Scaling
# -------------------------
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nData preprocessing complete.")