import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
import joblib
import os

# Create model folder if not exists
os.makedirs("model", exist_ok=True)

# Load dataset
data = pd.read_csv("networkintrusion.csv")

# Remove label column if exists
if "class" in data.columns:
    data = data.drop("class", axis=1)

# Encode categorical columns
categorical_cols = ['protocol_type', 'service', 'flag']

for col in categorical_cols:
    if col in data.columns:
        data[col] = data[col].astype('category').cat.codes

# -----------------------
# HANDLE MISSING VALUES
# -----------------------
imputer = SimpleImputer(strategy="mean")
data_imputed = imputer.fit_transform(data)

# Save imputer for later use
joblib.dump(imputer, "model/iso_imputer.pkl")

# -----------------------
# TRAIN ISOLATION FOREST
# -----------------------
iso_model = IsolationForest(
    n_estimators=100,
    contamination=0.1,
    random_state=42
)

iso_model.fit(data_imputed)

# Save model
joblib.dump(iso_model, "model/isolation_model.pkl")

print("Isolation Forest model saved successfully!")