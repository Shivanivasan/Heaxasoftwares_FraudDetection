import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- Load dataset ---
data_file = "creditcard.csv"
if not os.path.exists(data_file):
    print(f"Error: '{data_file}' not found in the project folder!")
    exit()

data = pd.read_csv(data_file)
print("\n✅ Dataset loaded successfully!\n")

# --- Show where Python is saving files ---
print("Python current working directory:", os.getcwd())

# --- EDA: Fraud vs Non-Fraud ---
plt.figure(figsize=(6,4))
sns.countplot(x="Class", data=data)
plt.title("Fraud (1) vs Non-Fraud (0)")
plt.show(block=True)  # ensures plot appears

# --- Features & Labels ---
X = data.drop("Class", axis=1)
y = data["Class"]

# --- Scale Features ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- Train-Test Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)
print(f"✅ Training samples: {len(X_train)}, Test samples: {len(X_test)}\n")

# --- Train Model with class_weight to handle imbalance ---
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)
print("✅ Model trained successfully!\n")

# --- Evaluate Model ---
y_pred = model.predict(X_test)
print("📊 Classification Report:\n")
print(classification_report(y_test, y_pred))

# --- Sample Prediction ---
sample = X_test[0].reshape(1, -1)
pred = model.predict(sample)[0]
prob = model.predict_proba(sample)[0][1]
print("🔮 Sample Prediction →", "Fraud" if pred == 1 else "Not Fraud", "| Probability:", round(prob, 4))

# --- Save Model & Scaler in script folder ---
script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, "fraud_model.pkl")
scaler_path = os.path.join(script_dir, "scaler.pkl")

joblib.dump(model, model_path)
joblib.dump(scaler, scaler_path)

print("\n✅ Model saved at:", model_path)
print("✅ Scaler saved at:", scaler_path)
