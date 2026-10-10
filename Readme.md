<div align="center">

<img src="https://img.shields.io/badge/MedSynX-Healthcare%20Copilot-0d9488?style=for-the-badge&logo=heart&logoColor=white" alt="MedSynX" />

# 🩺 MedSynX — MedRAG Healthcare Copilot

**A multimodal AI-powered medical diagnostic assistant combining FAISS vector retrieval, Knowledge Graph reasoning, and blood report analysis to deliver explainable clinical diagnoses.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-0080FF?style=flat-square)](https://github.com/facebookresearch/faiss)
[![Groq](https://img.shields.io/badge/Groq-LLaMA%2070B-F55036?style=flat-square)](https://groq.com/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

</div>

---

## Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Clone the Repository](#clone-the-repository)
  - [Install Dependencies](#install-dependencies)
  - [Environment Setup](#environment-setup)
  - [Run the App](#run-the-app)
- [How It Works](#-how-it-works)
- [Data Pipeline](#-data-pipeline)
- [Explainability Engine](#-explainability-engine)
- [Supported File Formats](#-supported-file-formats)
- [Configuration](#-configuration)
- [Contributing](#-contributing)

---

## Overview

**MedSynX** is an intelligent healthcare copilot that takes **symptom descriptions** and/or **blood report files** from a patient and returns an **explainable, grounded diagnosis** — not a guess. It fuses three independent AI systems:

| Module | Role |
|---|---|
| **FAISS RAG** | Retrieves the top-K most similar past clinical cases from 50K+ embedded records |
| **Knowledge Graph** | Enriches results with symptom–disease–differential relationships |
| **Blood ML + Rules** | Classifies blood biomarkers via Random Forest + clinical rule engine |
| **Fusion Engine** | Combines all signals (Blood 70%, FAISS 30%) into a final weighted diagnosis |
| **LLaMA 70B via Groq** | Generates a calm, structured, explainable reply with follow-up reasoning |

> MedSynX is designed for **research and educational purposes**. It does not replace professional medical consultation.

---

## Key Features

- **Conversational symptom input** — describe symptoms in natural language
- **Blood report upload** — supports `.json`, `.pdf`, `.txt`, `.docx`
- **Hybrid diagnosis** — merges clinical rule-based logic + ML classification + semantic retrieval
- **Explainability panels** — FAISS reasoning, KG reasoning, blood interpretation, and fusion justification shown in expandable UI
- **Multi-turn conversation memory** — context-aware follow-up questions over 3 turns
- **Impossible value detection** — automatically flags and ignores physiologically impossible lab values
- **LLM is never the predictor** — LLM is only used for *explanation*, not *diagnosis*, ensuring clinical safety

---

## System Architecture
```
User Input (Symptoms / Blood Report)
          │
          ▼
┌─────────────────────────────────────────────────────────┐
│                   MedRAG Pipeline                       │
│                                                         │
│   ┌──────────────┐   ┌──────────────┐   ┌───────────┐   │
│   │  FAISS RAG   │   │  Knowledge   │   │   Blood   │   │
│   │  (50K cases) │   │    Graph     │   │  Module   │   │
│   │              │   │  (GEXF/GML)  │   │ RF + Rules│   │
│   └──────┬───────┘   └──────┬───────┘   └─────┬─────┘   │
│          │                  │                  │        │
│          └──────────────────┴──────────────────┘        │
│                             │                           │
│                    ┌────────▼────────┐                  │
│                    │ Fusion Engine   │                  │
│                    │ Blood 70% +     │                  │
│                    │ FAISS  30%      │                  │
│                    └────────┬────────┘                  │
│                             │                           │
│                    ┌────────▼────────┐                  │
│                    │  LLaMA 70B via  │                  │
│                    │  Groq (Explainer│                  │
│                    │  only, no pred) │                  │
│                    └────────┬────────┘                  │
└─────────────────────────────┼───────────────────────────┘
                              │
                    ┌─────────▼─────────┐
                    │  Streamlit UI     │
                    │  Chat + Panels    │
                    └───────────────────┘
```

---

## Project Structure

```
MEDSYNX/
│
├── app.py                          # Streamlit entry point
│
├── src/
│   ├── medrag_pipeline.py          # Core pipeline: FAISS + KG + Blood + Fusion
│   ├── llm_wrapper.py              # Groq LLaMA 70B API wrapper
│   ├── blood_extractor.py          # Multi-format blood report extractor
│   ├── blood_preprocess.py         # Blood dataset cleaning
│   ├── build_knowledge_graph.py    # Builds KG from DDXPlus dataset
│   ├── text_preprocess.py          # Text normalization for DDXPlus records
│   ├── query_faiss.py              # Standalone FAISS query utility
│   ├── query_kg.py                 # Standalone KG query utility
│   ├── training_model_blood.py     # Random Forest blood classifier training
│   ├── test_blood_model.py         # Blood model evaluation
│   ├── generate_max.py             # Blood range boundary generation
│   ├── short_dataset.py            # Dataset sampling utility
│   └── check_blood_model.py        # Model verification script
│
├── data/
│   ├── raw/                        # Raw DDXPlus dataset + blood samples
│   │   ├── Blood_samples_dataset_balanced.csv
│   │   ├── blood_samples_dataset_test.csv
│   │   ├── release_conditions.json
│   │   └── release_evidences.json
│   │
│   ├── processed/                  # Cleaned and ready-to-use data
│   │   ├── ddxplus_50k.csv
│   │   ├── blood_reports_clean.csv
│   │   ├── blood_max.json
│   │   └── blood_min.json
│   │
│   ├── kg/                         # Knowledge Graph exports
│   │   ├── medrag_kg.gexf
│   │   ├── medrag_kg.graphml
│   │   └── medrag_edges.csv
│   │
│   └── *.json                      # Sample patient blood reports (anemia, diabetes…)
│
├── embeddings/
│   ├── embeddings.npy              # Pre-computed sentence embeddings
│   ├── medrag_index.faiss          # FAISS index (~146MB)
│   └── metadata.csv                # Record metadata for FAISS results
│
├── scripts/
│   └── download__ddxplus.py        # Dataset download helper
│
├── check_models.py                 # Quick model availability check
└── requirements.txt                # Python dependencies
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| **UI / App** | Streamlit |
| **LLM** | LLaMA 3.3 70B via Groq API |
| **Embeddings** | `multi-qa-mpnet-base-dot-v1` (Sentence Transformers) |
| **Vector Store** | FAISS (Facebook AI Similarity Search) |
| **Knowledge Graph** | NetworkX + GEXF/GraphML |
| **ML Classifier** | Scikit-learn Random Forest |
| **PDF Parsing** | PyPDF2 |
| **DOCX Parsing** | python-docx |
| **Dataset** | DDXPlus (50K clinical cases) + Blood Samples Dataset |
| **Language** | Python 3.10+ |

---

## Getting Started

### Prerequisites

- Python 3.10 or higher
- pip package manager
- A [Groq API key](https://console.groq.com/) (free tier available)
- ~500MB disk space for embeddings and KG files

---

### Clone the Repository

```bash
git clone https://github.com/vardhanrajt6-pixel/MedSynX-MedRAG_Healthcare_Copilot.git
cd MedSynX
```

---

### Install Dependencies

Create and activate a virtual environment first (recommended):

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

Then install all dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** The `requirements.txt` includes `streamlit`, `faiss-cpu`, `sentence-transformers`, `networkx`, `scikit-learn`, `groq`, `PyPDF2`, `python-docx`, `pandas`, `numpy`, and `tqdm`.

---

### Environment Setup

Open `src/llm_wrapper.py` and replace the API key with your own Groq key:

```python
client = Groq(api_key="YOUR_GROQ_API_KEY_HERE")
```

> **Security:** Never commit your API key to a public repository. Use environment variables or a `.env` file instead. Add `src/llm_wrapper.py` to `.gitignore` if you store the key directly there.

Alternatively, use an environment variable approach:

```python
import os
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
```

Then export it before running:

```bash
export GROQ_API_KEY="your_key_here"   # macOS/Linux
set GROQ_API_KEY=your_key_here        # Windows
```

---

### Run the App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## How It Works

### 1. Symptom Query Flow (Text Only)

1. User types symptoms in natural language (e.g., *"I have fatigue, pale skin, and shortness of breath"*)
2. Query is embedded using `multi-qa-mpnet-base-dot-v1` → normalized float32 vector
3. FAISS cosine-similarity search retrieves top-5 matching cases from 50K records
4. Knowledge Graph enriches each result with symptom expansions and differential diagnoses
5. Top FAISS diagnosis is used as the primary signal
6. LLaMA 70B receives the diagnosis + evidence + conversation context → generates a structured response with follow-up questions

### 2. Blood Report Flow (With Upload)

1. User uploads a blood report (JSON, PDF, TXT, or DOCX)
2. `blood_extractor.py` parses the file and maps values to canonical keys (e.g., `"Hb"` → `"hemoglobin"`)
3. **Impossible value detection** filters out physiologically invalid readings
4. If values are **normalized (0–1)**: Random Forest classifier predicts disease class
5. If values are **real lab values**: rule engine checks biomarker thresholds (glucose > 160 → Diabetes, CRP > 5 → Infection, etc.)
6. Blood diagnosis gets 70% weight in fusion; FAISS gets 30%
7. Final diagnosis + reasoning passed to LLM for explanation

### 3. Fusion Logic

```python
S_final = α × S_blood + (1 - α) × S_text
# where α = 0.7 when blood data is present
```

If blood rule-based diagnosis exists → it wins. If ML diagnosis exists → fallback. FAISS diagnosis is last resort.

---

## Data Pipeline

To rebuild the pipeline from scratch (e.g., with a new dataset):

```bash
# Step 1: Preprocess DDXPlus text data
python src/text_preprocess.py

# Step 2: Build Knowledge Graph
python src/build_knowledge_graph.py

# Step 3: Preprocess blood reports
python src/blood_preprocess.py

# Step 4: (Optional) Download DDXPlus dataset
python scripts/download__ddxplus.py
```

> The pre-built `embeddings/` directory and `data/kg/` files are already included in the repository — you only need to rebuild if you update the datasets.

---

## Explainability Engine

Every diagnosis comes with four explainability panels visible in the Streamlit UI:

| Panel | What it shows |
|---|---|
| **FAISS Reasoning** | What the similar past cases revealed, and which key symptom patterns were matched |
| **KG Reasoning** | How the Knowledge Graph connected symptoms to disease nodes and differential diagnoses |
| **Blood Report Interpretation** | Which biomarkers triggered which rules, and what the ML classifier predicted |
| **Fusion Reasoning** | How the final diagnosis was assembled from all signals and why one signal dominated |

All explanations are generated by the LLM in **bullet-point format (max 60 words)** to keep things concise and clinically focused.

---

## Supported File Formats

| Format | How it's parsed |
|---|---|
| `.json` | Loaded directly as a dict of `{ biomarker: value }` |
| `.pdf` | Text extracted via PyPDF2 → regex value extraction |
| `.txt` | Decoded UTF-8 → regex value extraction |
| `.docx` | Paragraphs extracted via python-docx → regex value extraction |

Extracted key mappings include: `glucose`, `hemoglobin`, `hba1c`, `cholesterol`, `ldl_cholesterol`, `hdl_cholesterol`, `triglycerides`, `platelets`, `white_blood_cells`, `red_blood_cells`, `creatinine`, `troponin`, `alt`, `ast`, `c-reactive_protein`, `bmi`, `systolic_blood_pressure`, `diastolic_blood_pressure`, and more.

---

## Configuration

Key configuration constants in `src/medrag_pipeline.py`:

```python
EMBED_MODEL_NAME = "multi-qa-mpnet-base-dot-v1"   # Embedding model
top_k = 5                                           # FAISS top-K results
α (blood weight) = 0.7                              # Blood fusion weight
α (text weight) = 0.3                               # FAISS fusion weight
```

LLM model in `src/llm_wrapper.py`:

```python
model = "llama-3.3-70b-versatile"   # Groq model
temperature = 0.2                    # Low temperature for deterministic output
```

---

## Contributing

1. Fork the repository
2. Create your feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m 'Add your feature'`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

Please ensure new features include proper docstrings and do not hardcode API keys.

---

## Disclaimer

MedSynX is built for **research, academic, and educational purposes only**. It is not a certified medical device. Do not use this tool to make real clinical decisions. Always consult a licensed healthcare professional for any medical concerns.

---

<div align="center">

Made with 🩺 by the MedSynX team

</div>
