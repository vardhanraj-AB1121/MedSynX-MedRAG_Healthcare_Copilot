import pandas as pd
from pathlib import Path

root = Path(__file__).resolve().parents[1]   # MedRAG/ folder
data_path = root / "data" / "processed" / "ddxplus_clean.csv"

print("Loading:", data_path)

df = pd.read_csv(data_path)

df_small = df.sample(50000, random_state=42)

df_small.to_csv(root / "data" / "processed" / "ddxplus_50k.csv", index=False)

print("Saved:", root / "data" / "processed" / "ddxplus_50k.csv")