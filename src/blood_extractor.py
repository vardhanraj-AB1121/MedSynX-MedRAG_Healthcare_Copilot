import json
import tempfile
import docx
from PyPDF2 import PdfReader

# ============================================================
# Helper: Clean text and extract numbers intelligently              streamlit run app.py
# ============================================================
def extract_numbers_from_text(text):
    """
    Extract lab values from raw text using simple heuristics.
    Assumes format like:
        Glucose: 120
        HbA1c = 6.1%
        Creatinine - 1.0
    """

    import re

    # Field name → canonical key
    KEY_MAP = {
        "glucose": "glucose",
        "blood sugar": "glucose",
        "hba1c": "hba1c",
        "cholesterol": "cholesterol",
        "hdl": "hdl_cholesterol",
        "ldl": "ldl_cholesterol",
        "triglyceride": "triglycerides",
        "triglycerides": "triglycerides",
        "hemoglobin": "hemoglobin",
        "hb": "hemoglobin",
        "platelet": "platelets",
        "platelets": "platelets",
        "wbc": "white_blood_cells",
        "white blood": "white_blood_cells",
        "rbc": "red_blood_cells",
        "hematocrit": "hematocrit",
        "mcv": "mean_corpuscular_volume",
        "mch": "mean_corpuscular_hemoglobin",
        "mchc": "mean_corpuscular_hemoglobin_concentration",
        "insulin": "insulin",
        "bmi": "bmi",
        "systolic": "systolic_blood_pressure",
        "diastolic": "diastolic_blood_pressure",
        "triglycerides": "triglycerides",
        "hba1c": "hba1c",
        "alt": "alt",
        "ast": "ast",
        "creatinine": "creatinine",
        "troponin": "troponin",
        "crp": "c-reactive_protein",
        "c-reactive protein": "c-reactive_protein",
        "heart rate": "heart_rate",
    }

    results = {}

    lines = text.split("\n")
    for line in lines:
        line_low = line.lower()

        for key in KEY_MAP.keys():
            if key in line_low:
                # Extract numbers using regex
                nums = re.findall(r"[-+]?\d*\.\d+|\d+", line_low)
                if nums:
                    value = float(nums[0])
                    results[KEY_MAP[key]] = value

    return results


# ============================================================
# PDF Extraction
# ============================================================
def extract_from_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return extract_numbers_from_text(text)


# ============================================================
# DOCX Extraction
# ============================================================
def extract_from_docx(file):
    doc = docx.Document(file)
    text = "\n".join([p.text for p in doc.paragraphs])
    return extract_numbers_from_text(text)


# ============================================================
# TXT Extraction
# ============================================================
def extract_from_txt(file):
    text = file.read().decode("utf-8", errors="ignore")
    return extract_numbers_from_text(text)


# ============================================================
# JSON Extraction (direct)
# ============================================================
def extract_from_json(file):
    return json.load(file)


# ============================================================
# MAIN Unified Extraction Function
# ============================================================
def extract_blood_from_file(uploaded_file):
    """
    Detect file type & extract lab values.
    Returns a dict of extracted numbers.
    """

    filename = uploaded_file.name.lower()

    if filename.endswith(".json"):
        return extract_from_json(uploaded_file)

    elif filename.endswith(".pdf"):
        return extract_from_pdf(uploaded_file)

    elif filename.endswith(".txt"):
        return extract_from_txt(uploaded_file)

    elif filename.endswith(".docx"):
        # must save temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
            tmp.write(uploaded_file.read())
            return extract_from_docx(tmp.name)

    else:
        raise ValueError("Unsupported file type. Upload JSON, PDF, TXT, DOCX.")
