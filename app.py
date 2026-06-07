import streamlit as st
from src.medrag_pipeline import medrag_pipeline
from src.llm_wrapper import call_llm_70b
from src.blood_extractor import extract_blood_from_file

# =====================================================================
# PAGE CONFIG
# =====================================================================
st.set_page_config(
    page_title="MedRAG Health Copilot",
    page_icon="🩺",
    layout="wide"
)

# =====================================================================
# CSS
# =====================================================================
CUSTOM_CSS = """
<style>
.chat-container {
    max-width: 800px;
    margin: auto;
    padding: 30px;
}
.user-bubble {
    background-color: #E4FFC7;
    color: #000;
    padding: 12px 16px;
    border-radius: 15px;
    margin: 10px 0;
    width: fit-content;
    max-width: 80%;
    margin-left: auto;
    font-size: 17px;
}
.bot-bubble {
    background-color: #F7F7F7;
    color: #000;
    padding: 12px 16px;
    border-radius: 15px;
    margin: 10px 0;
    width: fit-content;
    max-width: 80%;
    margin-right: auto;
    font-size: 17px;
    border: 1px solid #E0E0E0;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# =====================================================================
# SESSION STATE INIT
# =====================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_response" not in st.session_state:
    st.session_state.pending_response = False
    st.session_state.pending_input = None
    st.session_state.pending_file = None

# counts how many bot replies have been sent in this conversation
if "case_turn" not in st.session_state:
    st.session_state.case_turn = 0


# =====================================================================
# HELPER — BUILD CONTEXT MEMORY
# =====================================================================
def build_case_context(messages, max_turns=6):
    """
    Create a compact, recent context from the last few turns.
    """
    context = ""
    for role, msg in messages[-max_turns:]:
        if role == "user":
            context += f"Patient said: {msg}\n"
        else:
            context += f"Assistant replied: {msg}\n"
    return context


# =====================================================================
# TITLE & CHAT DISPLAY
# =====================================================================
st.title("🩺 MedRAG Healthcare Copilot")
st.markdown("### Describe symptoms or upload blood reports for diagnosis.")

st.markdown('<div class="chat-container">', unsafe_allow_html=True)
for role, msg in st.session_state.messages:
    bubble = "user-bubble" if role == "user" else "bot-bubble"
    st.markdown(f'<div class="{bubble}">{msg}</div>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# =====================================================================
# INPUT FORM
# =====================================================================
with st.form("chat_form", clear_on_submit=True):
    c1, c2, c3 = st.columns([6, 1, 1])

    user_input = c1.text_input(
        "Message",
        placeholder="Describe your symptoms...",
        label_visibility="collapsed"
    )

    uploaded_file = c2.file_uploader(
        "Upload blood report",
        label_visibility="collapsed",
        type=["json", "pdf", "txt", "docx"]
    )

    send = c3.form_submit_button("Send")

# =====================================================================
# PHASE 1 — USER MESSAGE (INSTANT DISPLAY)
# =====================================================================
if send and not st.session_state.pending_response:

    # Build user bubble (text + file name if any)
    if user_input and uploaded_file:
        user_msg_display = f"{user_input}<br><br>📄 <b>Uploaded:</b> {uploaded_file.name}"
    elif uploaded_file:
        user_msg_display = f"📄 <b>Uploaded:</b> {uploaded_file.name}"
    else:
        user_msg_display = user_input

    st.session_state.messages.append(("user", user_msg_display))

    # Store for phase 2
    st.session_state.pending_input = user_input
    st.session_state.pending_file = uploaded_file
    st.session_state.pending_response = True

    st.rerun()

# =====================================================================
# PHASE 2 — BOT RESPONSE (AFTER PROCESSING)
# =====================================================================
if st.session_state.pending_response:

    user_input = st.session_state.pending_input
    uploaded_file = st.session_state.pending_file

    # ---------- BLOOD EXTRACTION (UNTOUCHED) ----------
    blood_json = None
    use_blood = False

    if uploaded_file:
        try:
            blood_json = extract_blood_from_file(uploaded_file)
            use_blood = True
        except Exception as e:
            st.session_state.messages.append(("bot", f"Error processing file: {e}"))
            st.session_state.pending_response = False
            st.rerun()

    # ---------- RUN MEDRAG PIPELINE (UNTOUCHED) ----------
    result = medrag_pipeline(
        query=user_input if user_input else "",
        use_blood=use_blood,
        blood_json=blood_json,
        top_k=5,
        verbose=False
    )

    final_diag = result["combined"]["final_diagnosis"]
    faiss_top = result.get("faiss_top")
    blood_rule = result.get("blood_rule")
    blood_ml = result.get("blood_ml")
    
    # ===========================
# GET EXPLAINABILITY OUTPUTS
# ===========================
    exp = result.get("explanations", {})
    with st.expander("🧠 FAISS Reasoning"):
        st.write(exp.get("faiss") or "No FAISS reasoning available.")

    with st.expander("📘 Knowledge Graph Reasoning"):
        st.write(exp.get("kg") or "No KG reasoning available.")

    with st.expander("🧬 Blood Report Interpretation"):
        st.write(exp.get("blood") or "No blood explainability.")

    with st.expander("⚖️ Fusion Reasoning (Final Decision)"):
        st.write(exp.get("fusion") or "No fusion reasoning generated.")


    faiss_exp = exp.get("faiss")
    kg_exp = exp.get("kg")
    blood_exp = exp.get("blood")
    fusion_exp = exp.get("fusion")   # If added in pipeline



    # Gather top few FAISS diagnoses for better grounding (TEXT ONLY)
    faiss_diags = []
    for r in result.get("results", []):
        d = r.get("diagnosis_extracted")
        if d and d not in faiss_diags:
            faiss_diags.append(d)
    faiss_diag_list = ", ".join(faiss_diags[:3]) if faiss_diags else "None"

    # ---------- CONTEXT & TURN MODE ----------
    case_context = build_case_context(st.session_state.messages)

    turn = st.session_state.case_turn  # how many bot replies so far

    # Decide follow-up behavior:
    # turn == 0 → first reply (initial diagnosis)
    # 1 <= turn <= 2 → early follow-ups (1–2 questions)
    # turn >= 3 → no more follow-up questions
    if turn == 0:
        followup_mode = "initial"
    elif turn <= 2:
        followup_mode = "early_followup"
    else:
        followup_mode = "no_followup"

    # ---------- SYSTEM PROMPT (separate for blood vs text) ----------
    if use_blood:
        # BLOOD + TEXT CASE → keep behavior similar (since you're happy with it)
        system_prompt = """
You are MedRAG, a medical assistant working with BOTH symptoms and blood reports.
Rules:
- The final combined diagnosis from the pipeline is your primary guide.
- Use the blood-based findings as strong evidence.
- Use symptom / FAISS evidence to refine or explain, not override without reason.
- Keep explanations calm, clear, and short.
- For the first 1–2 replies you may ask at most 1–2 focused follow-up questions
  only if they help clarify the current diagnosis.
- After that, do NOT ask more follow-up questions; just explain and guide.
- Never ask the patient to repeat all symptoms again.
- Never restart the case from scratch.
"""
    else:
        # TEXT-ONLY CASE → we want better diagnosis + proper follow-ups
        system_prompt = """
You are MedRAG, a medical assistant working from symptoms + similar past cases.
You have:
- The patient's free-text symptom description.
- A list of most similar past cases from FAISS, including their diagnoses.
Rules:
- Use the pipeline's final diagnosis as the MOST LIKELY diagnosis, but you may refine it
  using the FAISS diagnoses and the current symptom description.
- Never mention very rare or scary diseases unless symptoms strongly suggest them.
- Keep tone calm and reassuring.
- For the FIRST reply of a case, you must:
    - Give 1 clear, likely diagnosis (and optionally 1 very common alternative).
    - Ask 3–4 targeted, non-repetitive follow-up questions.
- For early follow-ups (2nd–3rd reply):
    - You may ask at most 1–2 short follow-up questions if absolutely needed.
- For later replies:
    - Do NOT ask any more follow-up questions.
    - Just explain, summarize, or gently suggest next steps / doctor consult.
- Never ask the user to describe symptoms again from scratch.
- Stay within the same case context; do NOT change topics.
"""

    # ---------- LLM INPUT CONSTRUCTION ----------
    if use_blood:
        # BLOOD + TEXT: keep your good behavior, just add mode hint
        llm_input = f"""
[Conversation context]
{case_context}

[Current user message]
{user_input}

[Clinical signals]
- Final combined diagnosis (primary): {final_diag}
- FAISS top diagnosis (from cases): {faiss_top}
- Blood rule-based findings: {blood_rule}
- Blood ML diagnosis (if any): {blood_ml}

[Follow-up control]
Mode: {followup_mode}

Instructions:
- If mode is 'initial' or 'early_followup', you may ask at most 1–2 STRICTLY relevant follow-up questions.
- If mode is 'no_followup', do NOT ask more questions; focus on explanation only.

Now:
1. Briefly explain what the most likely diagnosis means.
2. Explain why the blood and symptoms support it.
3. Follow the follow-up rules above.
"""
    else:
        # TEXT-ONLY: stronger use of FAISS and explicit follow-up behavior
        llm_input = f"""
[Conversation context]
{case_context}

[Current user symptom description]
{user_input}

[Retrieved similar case diagnoses from FAISS]
Top diagnoses: {faiss_diag_list}
Most likely diagnosis from pipeline: {final_diag}

[Follow-up control]
Mode: {followup_mode}

Instructions:
- For mode = 'initial':
    - Provide 1 main likely diagnosis (and at most 1 very common alternative).
    - Then ask exactly 3–4 focused follow-up questions about duration, severity,
      associated symptoms, or triggers.
- For mode = 'early_followup':
    - Update or refine the previous diagnosis if the new info is important.
    - Ask at most 1–2 short, targeted follow-up questions.
- For mode = 'no_followup':
    - Do NOT ask any further questions.
    - Just explain, summarize, or gently suggest doctor consultation if needed.

Very important:
- Do NOT ask the patient to restate their whole problem.
- Stay consistent with earlier answers unless new info clearly changes the picture.
"""

    # ---------- CALL LLM ----------
    reply = call_llm_70b(system_prompt, llm_input)
    # ===========================
# SHOW EXPLAINABILITY IN UI
# ===========================
    explain_text = ""

    if faiss_exp:
        explain_text += f"🧠 **FAISS Reasoning**:\n{faiss_exp}\n\n"

    if kg_exp:
        explain_text += f"📘 **Knowledge Graph Reasoning**:\n{kg_exp}\n\n"

    if blood_exp:
        explain_text += f"🧬 **Blood Report Interpretation**:\n{blood_exp}\n\n"

    if fusion_exp:
        explain_text += f"⚖️ **Fusion Reasoning (Final Decision)**:\n{fusion_exp}\n\n"

    # if explain_text:
    #     st.session_state.messages.append(("bot", explain_text))
    if explain_text.strip():
        st.session_state.messages.append(("bot", explain_text))


    st.session_state.messages.append(("bot", reply))

    # ---------- UPDATE TURN + RESET PENDING ----------
    st.session_state.case_turn += 1
    st.session_state.pending_response = False
    st.session_state.pending_input = None
    st.session_state.pending_file = None

    st.rerun()
