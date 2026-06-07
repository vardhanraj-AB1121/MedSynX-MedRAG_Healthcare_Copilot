import pandas as pd
import json

df = pd.read_csv("data/processed/blood_reports_clean.csv")

min_vals = df.min(numeric_only=True)
max_vals = df.max(numeric_only=True)

# Drop non-feature columns
for col in ["disease", "disease_label"]:
    min_vals = min_vals.drop(col, errors="ignore")
    max_vals = max_vals.drop(col, errors="ignore")

# Save JSON
min_vals.to_json("data/processed/blood_min.json")
max_vals.to_json("data/processed/blood_max.json")

print("Min–max values saved successfully:")
print(min_vals)
print(max_vals)