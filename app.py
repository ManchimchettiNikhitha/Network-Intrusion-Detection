from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
import joblib
import os
import json

app = Flask(__name__)
app.secret_key = "supersecretkey"

# ----------------------------
# DATABASE CONFIG
# ----------------------------
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# ----------------------------
# USER MODEL
# ----------------------------
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(200), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)

with app.app_context():
    db.create_all()

# ----------------------------
# LOAD MODELS
# ----------------------------
rf_model = joblib.load("model/rf_model.pkl")
svm_model = joblib.load("model/svm_model.pkl")
xgb_model = joblib.load("model/xgb_model.pkl")
imputer = joblib.load("model/imputer.pkl")
scaler = joblib.load("model/scaler.pkl")
iso_model = joblib.load("model/isolation_model.pkl")
iso_imputer = joblib.load("model/iso_imputer.pkl")

# Required Features
REQUIRED_COLUMNS = [
    'duration',
    'protocol_type',
    'service',
    'flag',
    'src_bytes',
    'dst_bytes'
]

# ----------------------------
# FILE CONVERSION FUNCTION
# ----------------------------
def convert_to_dataframe(file, filename):

    extension = filename.split('.')[-1].lower()

    try:
        if extension == "csv":
            return pd.read_csv(file)

        elif extension in ["xlsx", "xls"]:
            return pd.read_excel(file)

        elif extension == "json":
            return pd.read_json(file)

        elif extension == "tsv":
            return pd.read_csv(file, sep="\t")

        elif extension == "txt":
            # Try comma-separated first
            return pd.read_csv(file)

        else:
            return None

    except Exception as e:
        print("File conversion error:", e)
        return None

# ----------------------------
# ROOT → LOGIN
# ----------------------------
@app.route('/')
def root():
    return redirect(url_for('login'))

# ----------------------------
# DASHBOARD
# ----------------------------
@app.route('/dashboard', methods=['GET', 'POST'])
def dashboard():

    if 'user_id' not in session:
        return redirect(url_for('login'))

    dataset_info = None
    results = None
    error = None
    uploaded_filename = None

    if request.method == 'POST':

        file = request.files.get('file')

        if not file or file.filename == "":
            flash("No file selected")
            return redirect(url_for('dashboard'))

        uploaded_filename = file.filename

        # Convert uploaded file to DataFrame
        data = convert_to_dataframe(file, uploaded_filename)

        if data is None:
            return render_template(
                "index.html",
                error="Unsupported file format. Upload CSV, Excel, JSON, TSV, or TXT file.",
                uploaded_filename=uploaded_filename
            )

        # ----------------------------
        # DATASET ANALYSIS
        # ----------------------------
        dataset_info = {
            "rows": data.shape[0],
            "columns": data.shape[1],
            "missing_values": int(data.isnull().sum().sum()),
            "categorical_columns": list(
                data.select_dtypes(include=['object']).columns
            )
        }

        # ----------------------------
        # SCHEMA VALIDATION
        # ----------------------------
        missing_required = [
            col for col in REQUIRED_COLUMNS
            if col not in data.columns
        ]

        if missing_required:
            error = f"Dataset structure unsupported. Missing columns: {missing_required}"
            return render_template(
                "index.html",
                dataset_info=dataset_info,
                error=error,
                uploaded_filename=uploaded_filename
            )

        # Remove label column if exists
        if "class" in data.columns:
            data = data.drop("class", axis=1)

        # Encode categorical columns
        categorical_cols = ['protocol_type', 'service', 'flag']
        for col in categorical_cols:
            if col in data.columns:
                data[col] = data[col].astype('category').cat.codes

        # Ensure same number of features as trained model
        expected_features = rf_model.n_features_in_

        if data.shape[1] < expected_features:
            for i in range(expected_features - data.shape[1]):
                data[f"extra_{i}"] = 0

        data = data.iloc[:, :expected_features]

        # ----------------------------
        # PREPROCESSING
        # ----------------------------
        data_processed = imputer.transform(data)
        data_scaled = scaler.transform(data_processed)

        # ----------------------------
        # SUPERVISED MODELS
        # ----------------------------
        rf_pred = rf_model.predict(data_scaled)
        svm_pred = svm_model.predict(data_scaled)
        xgb_pred = xgb_model.predict(data_scaled)

        # ----------------------------
        # ISOLATION FOREST
        # ----------------------------
        data_iso = iso_imputer.transform(data)
        iso_pred = iso_model.predict(data_iso)

        total = len(data)

        rf_intrusions = int(sum(rf_pred))
        svm_intrusions = int(sum(svm_pred))
        xgb_intrusions = int(sum(xgb_pred))
        iso_intrusions = int(sum(iso_pred == -1))

        # ----------------------------
        # FINAL DECISION
        # ----------------------------
        if (
            rf_intrusions > 0 or
            svm_intrusions > 0 or
            xgb_intrusions > 0 or
            iso_intrusions > 0
        ):
            final_result = "⚠ Intrusion Detected"
        else:
            final_result = "✅ No Intrusion Detected"

        confidence = (
            rf_intrusions +
            svm_intrusions +
            xgb_intrusions +
            iso_intrusions
        ) / (4 * total) * 100

        results = {
            "rf": f"{rf_intrusions}/{total}",
            "svm": f"{svm_intrusions}/{total}",
            "xgb": f"{xgb_intrusions}/{total}",
            "iso": f"{iso_intrusions}/{total}",
            "final": final_result,
            "confidence": f"{confidence:.2f}%"
        }

    return render_template(
        "index.html",
        dataset_info=dataset_info,
        results=results,
        error=error,
        uploaded_filename=uploaded_filename
    )

# ----------------------------
# SIGNUP
# ----------------------------
@app.route('/signup', methods=['GET', 'POST'])
def signup():

    if request.method == 'POST':

        email = request.form['email'].strip().lower()
        password = request.form['password']

        if User.query.filter_by(email=email).first():
            flash("Email already registered")
            return redirect(url_for('signup'))

        hashed_password = generate_password_hash(password)

        new_user = User(
            email=email,
            password=hashed_password
        )

        db.session.add(new_user)
        db.session.commit()

        flash("Account created successfully!")
        return redirect(url_for('login'))

    return render_template("signup.html")

# ----------------------------
# LOGIN
# ----------------------------
@app.route('/login', methods=['GET', 'POST'])
def login():

    if request.method == 'POST':

        email = request.form['email'].strip().lower()
        password = request.form['password']

        user = User.query.filter_by(email=email).first()

        if user and check_password_hash(user.password, password):
            session['user_id'] = user.id
            return redirect(url_for('dashboard'))
        else:
            flash("Invalid email or password")

    return render_template("login.html")

# ----------------------------
# LOGOUT
# ----------------------------
@app.route('/logout')
def logout():
    session.pop('user_id', None)
    return redirect(url_for('login'))

# ----------------------------
# RUN APP
# ----------------------------
if __name__ == "__main__":
    app.run(debug=True)