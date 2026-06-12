import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

# ===============================
# Load Dataset
# ===============================
BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "pest_dataset.csv")

df = pd.read_csv(DATA_PATH)

# ===============================
# Feature Engineering
# ===============================
df["temp_humidity"] = df["temperature"] * df["humidity"]
df["rain_humidity"] = df["rainfall"] * df["humidity"]

cat_cols = ["crop", "state", "growth_stage"]
num_cols = [
    "temperature", "humidity", "rainfall",
    "wind_speed", "soil_moisture",
    "temp_humidity", "rain_humidity"
]

# Encoding
ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
X_cat = ohe.fit_transform(df[cat_cols])
X_num = df[num_cols].values
X = np.hstack([X_cat, X_num])

y = df["pest_attack"]

# ===============================
# Train-Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ===============================
# Scaling (for LR & SVM)
# ===============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ===============================
# Models
# ===============================

# 🔥 Random Forest (fast)
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

# Logistic Regression
lr = LogisticRegression(max_iter=1000, class_weight="balanced")
lr.fit(X_train_scaled, y_train)

# ⚡ Fast SVM (linear)
svm = SVC(kernel='linear', class_weight="balanced")
svm.fit(X_train_scaled, y_train)

# ===============================
# Accuracy Calculation
# ===============================

# RF
rf_train = accuracy_score(y_train, rf.predict(X_train))
rf_test = accuracy_score(y_test, rf.predict(X_test))

# LR
lr_train = accuracy_score(y_train, lr.predict(X_train_scaled))
lr_test = accuracy_score(y_test, lr.predict(X_test_scaled))

# SVM
svm_train = accuracy_score(y_train, svm.predict(X_train_scaled))
svm_test = accuracy_score(y_test, svm.predict(X_test_scaled))

# ===============================
# Output (Clean Table)
# ===============================
print("\n" + "="*55)
print("STAGE 1: MODEL COMPARISON (FAST)")
print("="*55)

print(f"Random Forest         | Train: {rf_train:.4f} | Test: {rf_test:.4f}")
print(f"Logistic Regression   | Train: {lr_train:.4f} | Test: {lr_test:.4f}")
print(f"SVM (Linear)          | Train: {svm_train:.4f} | Test: {svm_test:.4f}")

print("="*55)