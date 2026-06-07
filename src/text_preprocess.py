# src/preprocess.py
import json
import ast
import re
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# ---------- Paths ----------
root = Path(__file__).resolve().parents[1]
raw_dir = root / "data" / "raw"
out_dir = root / "data" / "processed"
out_dir.mkdir(parents=True, exist_ok=True)

# ---------- Helper Functions ----------
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()

def load_json_lines(path):
    """Reads JSONL or JSON array file."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        first = f.readline().strip()
        f.seek(0)
        if first.startswith("{") and not first.startswith("["):
            # JSONL format
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data.append(json.loads(line))
                except Exception:
                    pass
        else:
            data = json.load(f)
    return data

# ---------- Load Mapping ----------
def load_evidence_map():
    path = raw_dir / "release_evidences.json"
    with open(path, "r", encoding="utf-8") as f:
        evidences = json.load(f)
    evidence_map = {}
    for evid_id, info in evidences.items():
        question = info.get("question_en") or info.get("name") or evid_id
        evidence_map[evid_id] = clean_text(question)
    print(f"📘 Loaded {len(evidence_map)} evidence mappings")
    return evidence_map

# ---------- Main ----------
def main():
    evidence_map = load_evidence_map()

    splits = {
        "train": raw_dir / "release_train_patients.json",
        "validation": raw_dir / "release_validate_patients.json",
        "test": raw_dir / "release_test_patients.json",
    }

    rows = []

    for split, path in splits.items():
        if not path.exists():
            print(f"⚠️ Missing file: {path}")
            continue

        print(f"📄 Loading {split} data from {path.name} ...")
        data = load_json_lines(path)
        print(f"   → {len(data)} patient cases")

        for record in tqdm(data, desc=f"Processing {split}", ncols=100):
            evidences_raw = record.get("EVIDENCES", "[]")
            try:
                evid_list = ast.literal_eval(evidences_raw)
            except Exception:
                evid_list = []

            # extract symptom IDs only (e.g. 'E_55' from 'E_55_@_V_167')
            evid_clean = [e.split("_@_")[0] for e in evid_list if isinstance(e, str)]

            # map evidence IDs to symptom questions
            symptoms = [evidence_map.get(e, e) for e in evid_clean]
            symptoms_text = ", ".join(symptoms)

            # diagnosis and other info
            diagnosis = record.get("PATHOLOGY", "")
            diff_diag = record.get("DIFFERENTIAL_DIAGNOSIS", "")
            age = record.get("AGE", "")
            sex = record.get("SEX", "")

            rows.append({
                "split": split,
                "age": age,
                "sex": sex,
                "symptoms": clean_text(symptoms_text),
                "diagnosis": clean_text(diagnosis),
                "differential_diagnosis": diff_diag
            })

    # ---------- Save ----------
    df = pd.DataFrame(rows)
    print(f"\n✅ Combined rows: {len(df)}")
    out_path = out_dir / "ddxplus_clean.csv"
    df.to_csv(out_path, index=False)
    print(f"💾 Saved cleaned dataset to {out_path}")

    print("\n🔹 Preview:")
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
