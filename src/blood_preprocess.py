# src/preprocess_blood.py
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

# Paths
train_path = Path("data/raw/blood_samples_dataset_balanced.csv")
test_path = Path("data/raw/blood_samples_dataset_test.csv")

# 1️⃣ Load datasets
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)

# 2️⃣ Combine both for unified cleaning
df = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)

# 3️⃣ Clean column names
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

# 4️⃣ Handle missing values (if any)
df = df.dropna()

# 5️⃣ Encode target labels
le = LabelEncoder()
df["disease_label"] = le.fit_transform(df["disease"])

print("Classes found:", list(le.classes_))

# 🧮 Round numeric values to 4 decimals
num_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
df[num_cols] = df[num_cols].round(4)

# 6️⃣ Save clean dataset
out_dir = Path("data/processed")
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "blood_reports_clean.csv"
df.to_csv(out_path, index=False)

print(f"\n✅ Cleaned dataset saved to: {out_path}")
print(df.head())
