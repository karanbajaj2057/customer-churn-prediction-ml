# =====================================================
# CUSTOMER CHURN PREDICTION - FULL ROBUST PROJECT
# =====================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# =====================================================
# CREATE REQUIRED FOLDERS
# =====================================================

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

# =====================================================
# STEP 1: CREATE DATASET IF NOT EXISTS
# =====================================================

file_path = "data/customers.csv"

if not os.path.exists(file_path):
    print("Dataset not found. Creating synthetic dataset...")

    np.random.seed(42)
    size = 500

    df = pd.DataFrame({
        "gender": np.random.choice(["Male", "Female"], size),
        "tenure": np.random.randint(1, 72, size),
        "MonthlyCharges": np.random.uniform(20, 120, size),
        "TotalCharges": np.random.uniform(100, 8000, size),
        "Contract": np.random.choice(["Month-to-month", "One year", "Two year"], size),
        "InternetService": np.random.choice(["DSL", "Fiber optic"], size),
        "TechSupport": np.random.choice(["Yes", "No"], size),
    })

    # Create realistic churn logic
    df["Churn"] = (
        (df["tenure"] < 12) &
        (df["MonthlyCharges"] > 70)
    ).astype(int)

    df.to_csv(file_path, index=False)
    print("Dataset created!")

# =====================================================
# STEP 2: LOAD DATA
# =====================================================

print("\nLoading dataset...")
df = pd.read_csv(file_path)

print("Dataset Shape:", df.shape)
print(df.head())

# =====================================================
# STEP 3: CLEAN DATA
# =====================================================

df.dropna(inplace=True)

# =====================================================
# STEP 4: ENCODE CATEGORICAL DATA
# =====================================================

le_dict = {}

for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# =====================================================
# STEP 5: SPLIT FEATURES & TARGET
# =====================================================

X = df.drop("Churn", axis=1)
y = df["Churn"]

# =====================================================
# STEP 6: TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =====================================================
# STEP 7: MODEL TRAINING
# =====================================================

print("\nTraining model...")
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# =====================================================
# STEP 8: PREDICTIONS
# =====================================================

y_pred = model.predict(X_test)

# =====================================================
# STEP 9: EVALUATION
# =====================================================

print("\nModel Evaluation")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# =====================================================
# STEP 10: CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("outputs/confusion_matrix.png")
plt.close()

# =====================================================
# STEP 11: FEATURE IMPORTANCE
# =====================================================

importances = model.feature_importances_
features = X.columns

feat_df = pd.DataFrame({
    "Feature": features,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(8,5))
sns.barplot(x="Importance", y="Feature", data=feat_df)
plt.title("Feature Importance")
plt.savefig("outputs/feature_importance.png")
plt.close()

# =====================================================
# STEP 12: SAVE MODEL
# =====================================================

joblib.dump(model, "models/model.pkl")

# =====================================================
# STEP 13: SAMPLE PREDICTION
# =====================================================

sample = X_test.iloc[[0]]
prediction = model.predict(sample)[0]

print("\nSample Prediction:",
      "Churn" if prediction == 1 else "No Churn")

# =====================================================
# DONE
# =====================================================

print("\n✅ Project executed successfully!")