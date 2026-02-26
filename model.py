import pandas as pd
import os

# ML & preprocessing
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

# Models
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

# Evaluation
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -------------------------------
# Load Dataset
# -------------------------------
file_path = "networkintrusion.csv"

if not os.path.exists(file_path):
    print("❌ Dataset not found!")
    print("Files in directory:", os.listdir())
    exit()

data = pd.read_csv(file_path)
data.columns = data.columns.str.strip()

print("✅ Dataset loaded successfully")
print("Columns found:\n", data.columns)

# -------------------------------
# Target Column
# -------------------------------
target_col = "class"

# -------------------------------
# Encode target labels
# -------------------------------
label_encoder = LabelEncoder()
data[target_col] = label_encoder.fit_transform(data[target_col])

# -------------------------------
# Separate features and target
# -------------------------------
X = data.drop(target_col, axis=1)
y = data[target_col]

# -------------------------------
# Encode categorical features
# -------------------------------
for col in X.select_dtypes(include=["object"]).columns:
    X[col] = LabelEncoder().fit_transform(X[col])

# -------------------------------
# Handle missing values (NaN)
# -------------------------------
imputer = SimpleImputer(strategy="mean")
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

print("✅ Data preprocessing completed")

# -------------------------------
# Train-test split (for Random Forest & XGBoost)
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# RANDOM FOREST
# -------------------------------
print("\n🌲 Training Random Forest...")

rf_model = RandomForestClassifier(
    n_estimators=50,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

print("\n✅ Random Forest Results")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print(classification_report(y_test, rf_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, rf_pred))

# -------------------------------
# SVM (Requires Scaling)
# -------------------------------
print("\n📈 Training SVM...")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train_scaled, X_test_scaled, y_train_svm, y_test_svm = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

svm_model = SVC(kernel="rbf", C=1.0, gamma="scale")
svm_model.fit(X_train_scaled, y_train_svm)

svm_pred = svm_model.predict(X_test_scaled)

print("\n✅ SVM Results")
print("Accuracy:", accuracy_score(y_test_svm, svm_pred))
print(classification_report(y_test_svm, svm_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test_svm, svm_pred))

# -------------------------------
# XGBOOST
# -------------------------------
print("\n🚀 Training XGBoost...")

xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42
)

xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)

print("\n✅ XGBoost Results")
print("Accuracy:", accuracy_score(y_test, xgb_pred))
print(classification_report(y_test, xgb_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, xgb_pred))
