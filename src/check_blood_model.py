import pickle
from pathlib import Path

path = Path("models/blood_model.pkl")
with open(path, "rb") as f:
    obj = pickle.load(f)

print("Loaded type:", type(obj))