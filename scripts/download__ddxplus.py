# medrag/scripts/download_ddxplus.py
from datasets import load_dataset
from pathlib import Path
import json

# create output folder
out = Path("data/raw")
out.mkdir(parents=True, exist_ok=True)

print("📥 Downloading DDXPlus dataset from Hugging Face...")
dataset = load_dataset("aai530-group6/ddxplus")

# save each split as JSON
for split in dataset.keys():
    data = dataset[split]
    out_file = out / f"release_{split}_patients.json"
    data.to_json(str(out_file))
    print(f"✅ Saved {split} data to {out_file}")

print("\nAll dataset splits downloaded successfully into data/raw/")
