import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
import os

# Load dataset
df = pd.read_csv("networkintrusion.csv")
df.columns = df.columns.str.strip()

print("✅ Dataset loaded successfully")
print("Columns:\n", df.columns)

# Encode categorical columns
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = LabelEncoder().fit_transform(df[col])

X = df.drop("class", axis=1)
y = df["class"]

# Handle missing values
imputer = SimpleImputer(strategy="mean")
X = imputer.fit_transform(X)

# Scaling (required for SVM)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train models
print("⏳ Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X, y)

print("⏳ Training SVM...")
svm = SVC(kernel="rbf")
svm.fit(X_scaled, y)

print("⏳ Training XGBoost...")
xgb = XGBClassifier(use_label_encoder=False, eval_metric="logloss")
xgb.fit(X, y)

# Create model directory
os.makedirs("model", exist_ok=True)

# Save models
pickle.dump(rf, open("model/rf_model.pkl", "wb"))
pickle.dump(svm, open("model/svm_model.pkl", "wb"))
pickle.dump(xgb, open("model/xgb_model.pkl", "wb"))
pickle.dump(scaler, open("model/scaler.pkl", "wb"))
pickle.dump(imputer, open("model/imputer.pkl", "wb"))

print("✅ All models saved successfully in model/ folder")
