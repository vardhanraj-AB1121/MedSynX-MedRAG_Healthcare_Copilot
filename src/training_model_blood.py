import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("🔍 Loading blood dataset...")

# Load dataset
df = pd.read_csv("data/processed/blood_reports_clean.csv")

# Check columns
print("\n📌 Dataset Columns:", df.columns.tolist())

# Features & target
X = df.drop(["disease", "disease_label"], axis=1)
y = df["disease_label"]

# Train-validation split
print("\n📚 Splitting dataset...")
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Define model
print("\n🌲 Training RandomForest model...")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Predict on validation
y_pred = model.predict(X_val)

# Evaluation
print("\n🎯 Accuracy:", accuracy_score(y_val, y_pred))
print("\n📊 Classification Report:\n")
print(classification_report(y_val, y_pred, digits=3))

# Ensure models directory exists
models_dir = Path("models")
models_dir.mkdir(exist_ok=True)

# Save model
save_path = models_dir / "blood_model.pkl"
print("Saving model of type:", type(model))
joblib.dump(model, save_path)

print(f"\n💾 Model saved successfully at: {save_path}")