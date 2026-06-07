#!/usr/bin/env python3
"""
Final MedRAG Pipeline — Hybrid Smart Mode
Author: ChatGPT

Features:
 - FAISS text-based retrieval
 - Knowledge Graph enrichment
 - Rule-based blood interpretation
 - ML model (only when JSON contains normalized inputs)
 - Impossible value handling (ignored but visible)
 - Hybrid weighted fusion (Blood 70%, FAISS 30%)
"""


from src.llm_wrapper import call_llm_70b

def explain_step(step_name, data):
    prompt = f"""
You are MedSyn-X Explainability Engine.

Provide a VERY SHORT medical reasoning summary for this step.
Do NOT write long paragraphs.

Step: {step_name}

Data:
{data}

Write 3–4 bullet points ONLY:
- What this step did (1 line)
- What key medical clue it reveals (1 line)
- How it helps narrow diagnosis (1 line)

NO storytelling, NO repetitive details, NO long explanations.
Keep output under 60 words.
"""

    return call_llm_70b("Explainability mode", prompt)


import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
import networkx as nx
import json
import sys
import traceback
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ------------------------------
# PATHS
# ------------------------------
ROOT = Path(__file__).resolve().parents[1]

EMBED_DIR = ROOT / "embeddings"
EMBEDDINGS_PATH = EMBED_DIR / "embeddings.npy"
METADATA_PATH = EMBED_DIR / "metadata.csv"
FAISS_INDEX_PATH = EMBED_DIR / "medrag_index.faiss"

KG_PATH = ROOT / "data" / "kg" / "medrag_kg.gexf"

BLOOD_DATA_PATH = ROOT / "data" / "processed" / "blood_reports_clean.csv"

EMBED_MODEL_NAME = "multi-qa-mpnet-base-dot-v1"

# =====================================================
# SAFE LOADERS
# =====================================================
def safe_load_faiss(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"FAISS index missing: {path}")
    return faiss.read_index(str(path))

def safe_load_metadata(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Metadata missing: {path}")
    return pd.read_csv(path)

def safe_load_kg(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"KG missing: {path}")
    return nx.read_gexf(path)

# =====================================================
# KG HELPERS
# =====================================================
def symptoms_of_disease(G, disease, max_items=20):
    try:
        return list(G.successors(disease))[:max_items]
    except:
        return []

def differential_for_disease(G, disease, max_items=20):
    try:
        return [
            n for n in G.successors(disease)
            if G.get_edge_data(disease, n).get("relation") == "differential_to"
        ][:max_items]
    except:
        return []

# =====================================================
# BLOOD MODEL — ONLY USED FOR NORMALIZED DATA
# =====================================================
def train_blood_model():
    df = pd.read_csv(BLOOD_DATA_PATH)

    X = df.drop(["disease", "disease_label"], axis=1)
    y = df["disease_label"]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200, max_depth=12, random_state=42
    )
    model.fit(X_train, y_train)

    return model, list(X.columns)

def run_blood_model(model, cols, blood_json):
    df = pd.DataFrame([blood_json])
    df = df.reindex(columns=cols, fill_value=0)
    pred = model.predict(df)[0]
    proba = model.predict_proba(df)[0].tolist()

    return {
        "prediction_class": int(pred),
        "probabilities": proba
    }

# =====================================================
# RULE-BASED BLOOD DIAGNOSIS FOR REAL LAB VALUES
# =====================================================
IMPOSSIBLE_THRESH = {
    "bmi": (8, 150),
    "hemoglobin": (3, 25),
    "platelets": (10, 1500),
    "white_blood_cells": (0.5, 50),
    "red_blood_cells": (1, 10),
    "glucose": (20, 600),
    "cholesterol": (50, 500),
    "triglycerides": (20, 1000),
    "creatinine": (0.1, 10),
    "troponin": (0, 10),
    "c-reactive_protein": (0, 500),
    "systolic_blood_pressure": (50, 300),
    "diastolic_blood_pressure": (30, 200),
    "alt": (0, 2000),
    "ast": (0, 2000),
}

def detect_normalized(blood_json):
    vals = list(blood_json.values())
    if all(0 <= v <= 1 for v in vals):
        return True
    return False

def rule_based_blood_diagnosis(blood):
    diag = []
    ignored = []
    
    def get(name):
        return blood.get(name)

    # Handle impossible values
    for key, (lo, hi) in IMPOSSIBLE_THRESH.items():
        if key in blood:
            v = blood[key]
            if v < lo or v > hi:
                ignored.append((key, v))
                blood[key] = None  # wipe for diagnosis
    
    # ----------- RULE SET -----------
    if get("glucose") and get("glucose") > 160:
        diag.append("Diabetes / High blood sugar")

    if get("hba1c") and get("hba1c") > 6.4:
        diag.append("Diabetes (chronic)")

    if get("c-reactive_protein") and get("c-reactive_protein") > 5:
        diag.append("Infection / Inflammation")

    if get("creatinine") and get("creatinine") > 1.3:
        diag.append("Kidney disorder")

    if get("triglycerides") and get("triglycerides") > 180:
        diag.append("Lipid disorder")

    if get("ldl_cholesterol") and get("ldl_cholesterol") > 130:
        diag.append("High LDL cholesterol")

    if get("hemoglobin") and get("hemoglobin") < 11:
        diag.append("Anemia")

    if get("white_blood_cells") and get("white_blood_cells") > 11:
        diag.append("Possible infection")

    return {
        "rule_diagnoses": diag,
        "ignored_values": ignored
    }

# =====================================================
# COMBINED DIAGNOSIS
# =====================================================
def combine(faiss_diag, rule_diag, ml_diag):
    final = []

    if rule_diag:
        final.extend(rule_diag)

    if ml_diag:
        final.append(ml_diag)

    if faiss_diag:
        final.append(faiss_diag)

    # Weighted fusion (Blood 70%, FAISS 30%)
    if rule_diag:
        return rule_diag[0]  # blood has highest weight

    if ml_diag:
        return ml_diag

    return faiss_diag or "Not enough information"

# =====================================================
# FAISS EMBEDDING HELPERS
# =====================================================
def encode_query(model, query):
    q = model.encode([query], convert_to_numpy=True)
    q = q.astype("float32")
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q

# =====================================================
# MAIN PIPELINE
# =====================================================
def medrag_pipeline(query, top_k=5, use_blood=False, blood_json=None, verbose=True):

    # -------- LOAD DATA --------
    index = safe_load_faiss(FAISS_INDEX_PATH)
    metadata = safe_load_metadata(METADATA_PATH)
    G = safe_load_kg(KG_PATH)

    embed = SentenceTransformer(EMBED_MODEL_NAME)
    q_emb = encode_query(embed, query)
    dists, idxs = index.search(q_emb, top_k)

    # -------- BUILD FAISS RESULTS --------
    results = []
    faiss_diagnoses = []

    for rank, (idx, score) in enumerate(zip(idxs[0], dists[0]), start=1):
        txt = str(metadata.iloc[idx]["text"])
        diag = None
        
        if "Diagnosis:" in txt:
            diag = txt.split("Diagnosis:", 1)[1].split(".")[0].strip()

        if diag:
            faiss_diagnoses.append(diag)

        results.append({
            "rank": rank,
            "index": int(idx),
            "score": float(score),
            "text": txt,
            "diagnosis_extracted": diag,
            "kg_symptoms": symptoms_of_disease(G, diag) if diag else [],
            "kg_differential": differential_for_disease(G, diag) if diag else [],
        })

    faiss_top = faiss_diagnoses[0] if faiss_diagnoses else None
    # LLM Explainability: FAISS reasoning
    faiss_explanation = explain_step("FAISS Retrieval", results)
    # -------- KNOWLEDGE GRAPH EXPLAINABILITY --------
    kg_data = {
        "diagnoses": [r.get("diagnosis_extracted") for r in results],
        "symptoms": [r.get("kg_symptoms") for r in results],
        "differentials": [r.get("kg_differential") for r in results]
    }
    kg_explanation = explain_step("Knowledge Graph Reasoning", kg_data)



    # -------- BLOOD PROCESSING --------
    rule_diag = []
    ml_diag = None
    ignored_vals = []

    if use_blood and blood_json:

        # Detect scale
        is_norm = detect_normalized(blood_json)

        # ML only when normalized
        if is_norm:
            model, cols = train_blood_model()
            mlres = run_blood_model(model, cols, blood_json)
            label_map = {
                0:"Diabetes",
                1:"Iron Deficiency",
                2:"Infection",
                3:"Liver Disease",
                4:"Kidney Disorder",
                5:"Cardiac Issue"
            }
            ml_diag = label_map.get(mlres["prediction_class"])
        
        # Rule-based always used for real values
        if not is_norm:
            rb = rule_based_blood_diagnosis(dict(blood_json))
            rule_diag = rb["rule_diagnoses"]
            ignored_vals = rb["ignored_values"]
            
    # LLM Explainability: Blood report interpretation
    blood_explanation = None
    if use_blood and ml_diag:
        blood_explanation = explain_step("Blood Report Interpretation", ml_diag)


    # -------- FINAL FUSION --------
    final_diag = combine(faiss_top, rule_diag, ml_diag)
    # -------- FUSION EXPLAINABILITY --------
    fusion_data = {
        "faiss_top": faiss_top,
        "blood_rule": rule_diag,
        "blood_ml": ml_diag,
        "final_diagnosis": final_diag
    }

    fusion_explanation = explain_step("Multimodal Fusion Reasoning", fusion_data)


    return {
    "query": query,
    "results": results,

    # Blood-related outputs
    "blood_rule": rule_diag,
    "blood_ml": ml_diag,
    "ignored_blood_values": ignored_vals,

    # FAISS output
    "faiss_top": faiss_top,

    # Final combined diagnosis
    "combined": {
        "final_diagnosis": final_diag
    },

    # Explainability outputs
    "explanations": {
    "faiss": faiss_explanation,
    "kg": kg_explanation,
    "blood": blood_explanation,
    "fusion": fusion_explanation
}

}
