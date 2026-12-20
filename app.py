import io
import re
import numpy as np
import streamlit as st
from docx import Document
from pypdf import PdfReader

st.set_page_config(
    page_title="AI ePortfolio Governance Prototype (CN6000)",
    page_icon="🎓",
    layout="wide",
)


# reads text out of uploaded txt, docx, or pdf files
def get_text_from_file(uploaded_file):
    filename = uploaded_file.name.lower()
    data = uploaded_file.read()

    if filename.endswith(".txt"):
        return data.decode("utf-8", errors="ignore")
    elif filename.endswith(".docx"):
        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    elif filename.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return ""


# loads DistilRoBERTa only once so the app doesn't slow down
@st.cache_resource(show_spinner="Loading local DistilRoBERTa model...")
def load_model():
    from transformers import AutoTokenizer, AutoModelForMaskedLM
    import torch

    name = "distilroberta-base"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForMaskedLM.from_pretrained(name)
    model.eval()
    return tokenizer, model, torch


# gives a 0 to 1 score for how predictable / smooth a sentence sounds
def get_predictability(sentence, use_transformer=False):
    if use_transformer:
        try:
            tokenizer, model, torch = load_model()
            inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
            with torch.no_grad():
                outputs = model(**inputs, labels=inputs["input_ids"])
                loss = outputs.loss.item()
            score = max(0.0, min(1.0, (5.5 - loss) / 4.0))
            return round(score, 2)
        except Exception:
            pass

    # quick fallback using average word length if the model is turned off
    words = re.findall(r"\b\w+\b", sentence.lower())
    if not words:
        return 0.0
    avg_len = np.mean([len(w) for w in words])
    return round(max(0.0, min(1.0, (avg_len - 3.8) / 2.5)), 2)


# word lists for checking polish and reflection depth
FORMAL_WORDS = [
    "furthermore", "moreover", "consequently", "in conclusion", "crucially",
    "paramount", "underscored", "significantly enhances", "fundamental aspect",
    "optimal", "proactive", "scalability", "enterprise environments",
    "continuous monitoring", "nevertheless", "thus", "therefore it is essential",
]

FIRST_PERSON = [
    r"\bi\b", r"\bmy\b", r"\bme\b", r"\bi've\b", r"\bi'm\b", r"\bi'll\b",
    r"\bduring sprint\b", r"\bmy sql\b", r"\bi forgot\b", r"\bi checked\b",
]

EMOTION_AND_MISTAKES = [
    "frustrated", "mistake", "failed", "forgot", "wrong", "struggled",
    "confused", "couldn't figure out", "realised", "realized", "oversight",
    "bug", "error", "challenge", "unsure", "annoyed", "surprised",
]

ACTION_AND_LEARNING = [
    "because", "next time", "i will", "therefore", "so that",
    "as a result", "drop", "dropped", "changed", "before deployment",
    "before pushing", "in future", "lesson", "learned",
]


def split_into_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


# main function that runs both checks on the student's reflection
def check_reflection(text, use_transformer=False):
    sentences = split_into_sentences(text)
    if not sentences:
        return None

    # 1. check stylistic polish (how uniform and formal the sentences are)
    lengths = [len(re.findall(r"\b\w+\b", s)) for s in sentences]
    length_sd = float(np.std(lengths)) if len(lengths) > 1 else 0.0
    uniformity = max(0.0, min(1.0, 1.0 - (length_sd / 10.0)))

    sentence_results = []
    total_formal = 0
    pred_scores = []

    for s in sentences:
        s_low = s.lower()
        found_formal = [w for w in FORMAL_WORDS if w in s_low]
        total_formal += len(found_formal)

        pred = get_predictability(s, use_transformer)
        pred_scores.append(pred)

        polish_val = min(1.0, (0.55 * pred) + (0.45 * min(1.0, len(found_formal) / 1.5)))
        if polish_val >= 0.58:
            level = "High"
        elif polish_val >= 0.35:
            level = "Moderate"
        else:
            level = "Low"

        sentence_results.append({
            "sentence": s,
            "score": round(polish_val, 2),
            "level": level,
            "formal_words": found_formal,
            "pred": pred,
        })

    avg_pred = float(np.mean(pred_scores))
    formal_ratio = min(1.0, total_formal / max(1, len(sentences)))
    overall_polish = round(min(1.0, 0.4 * avg_pred + 0.35 * formal_ratio + 0.25 * uniformity), 2)

    if overall_polish >= 0.55:
        polish_label = "High Stylistic Polish"
    elif overall_polish >= 0.32:
        polish_label = "Moderate Stylistic Polish"
    else:
        polish_label = "Low Stylistic Polish"

    # 2. check reflection depth using Gibbs' Reflective Cycle cues
    low_text = text.lower()
    fp_count = sum(len(re.findall(p, low_text)) for p in FIRST_PERSON)
    found_mistakes = [w for w in EMOTION_AND_MISTAKES if w in low_text]
    found_actions = [w for w in ACTION_AND_LEARNING if w in low_text]

    depth_score = min(
        100,
        int(
            min(35, fp_count * 7)
            + min(30, len(found_mistakes) * 12)
            + min(35, len(found_actions) * 12)
        ),
    )

    if depth_score >= 60:
        depth_label = "High Critical Reflection Depth"
    elif depth_score >= 30:
        depth_label = "Moderate / Descriptive Reflection"
    else:
        depth_label = "Low Reflection Depth"

    return {
        "sentences": sentence_results,
        "length_sd": round(length_sd, 2),
        "total_formal": total_formal,
        "overall_polish": overall_polish,
        "polish_label": polish_label,
        "fp_count": fp_count,
        "mistakes": found_mistakes,
        "actions": found_actions,
        "depth_score": depth_score,
        "depth_label": depth_label,
    }


# compares the student's declared tier against what the text check found
def check_tier_match(tier, results):
    polish = results["overall_polish"]
    depth = results["depth_score"]

    if "Tier 1" in tier and polish >= 0.55 and depth < 35:
        return (
            "red",
            "🔴 Tier Mismatch & Low Reflection Depth",
            "The text looks heavily polished with very few personal reflection cues, which doesn't match a Tier 1 (No AI) claim. Recommend a rubric review or quick chat.",
        )
    if "Tier 2" in tier or "Tier 3" in tier:
        if depth >= 45:
            return (
                "amber",
                "🟡 Disclosed Tier 2/3 Polish — Aligned",
                "The polish matches what the student declared, and the personal reflection is still strong. No false-positive penalty.",
            )
        return (
            "amber",
            "🟡 Disclosed AI Use — Check Reflection Depth",
            "AI help was declared, but there aren't many personal reflection cues. Worth checking the student's edits against the rubric.",
        )
    if "Tier 4" in tier:
        return (
            "red",
            "🔴 Tier 4: Unauthorized Generation",
            "This falls under unauthorized generation and doesn't meet authentic assessment rules.",
        )
    return (
        "green",
        "🟢 Tier 1 Aligned",
        "Low polish and strong first-person reflection cues fit human writing. Ready for normal grading.",
    )


# --- Page layout starts here ---
st.title("🎓 AI ePortfolio Governance & Explainable Review Prototype")
st.caption(
    "CN6000 decision-support dashboard — shows visual cues alongside the student's "
    "4-Tier AI disclosure log instead of a punitive cheating percentage."
)

# sidebar for picking the input mode
with st.sidebar:
    st.header("Step 1: Load Submission")
    mode = st.radio(
        "Input Source",
        [
            "Upload Portfolio Document (.txt, .docx, .pdf)",
            "Paste Custom Reflection",
        ],
    )

    use_model = st.checkbox(
        "Enable Local DistilRoBERTa Scoring",
        value=False,
        help="Runs distilroberta-base locally. Leave off for instant demo mode.",
    )

    st.divider()
    st.markdown("**4-Tier Governance Reference**")
    st.markdown(
        "- **Tier 1:** No AI\n"
        "- **Tier 2:** Editorial / Grammar Polish\n"
        "- **Tier 3:** Structural / Brainstorming\n"
        "- **Tier 4:** Unauthorized Generation"
    )

TIERS = [
    "Tier 1: No AI",
    "Tier 2: Editorial/Grammar Polish",
    "Tier 3: Structural/Brainstorming Assistance",
    "Tier 4: Unauthorized Generation",
]

# load text based on whether the user uploads a file or pastes text
if mode == "Upload Portfolio Document (.txt, .docx, .pdf)":
    uploaded = st.file_uploader("Upload your ePortfolio document", type=["txt", "docx", "pdf"])
    extracted = ""
    if uploaded is not None:
        extracted = get_text_from_file(uploaded)
        st.success(f"Loaded **{uploaded.name}** ({len(extracted.split())} words).")

    reflection_text = st.text_area(
        "Extracted Text (you can trim it to a 200–400 word reflection before checking)",
        value=extracted,
        height=180,
    )
else:
    reflection_text = st.text_area(
        "Paste Student ePortfolio Reflection (200–400 words)",
        placeholder="Paste a reflective entry here...",
        height=150,
    )

# disclosure log inputs
c1, c2, c3 = st.columns(3)
with c1:
    ai_tool = st.text_input("AI Tool Used", value="None")
with c2:
    prompt_purpose = st.text_input("Prompt Purpose", value="N/A")
with c3:
    human_edits = st.text_input("Human Edits Made", value="All text written independently.")

declared_tier = st.selectbox("Student Declared Governance Tier", TIERS)

# run the analysis when the button is clicked
if st.button("🔍 Analyze Submission", type="primary"):
    if not reflection_text.strip():
        st.warning("Please upload or paste a reflection first.")
    else:
        st.session_state["results"] = check_reflection(reflection_text, use_transformer=use_model)
        st.session_state["saved_tier"] = declared_tier
        st.session_state["saved_log"] = {
            "tool": ai_tool,
            "purpose": prompt_purpose,
            "edits": human_edits,
        }

# show the 3-column results dashboard
if "results" in st.session_state and st.session_state["results"]:
    res = st.session_state["results"]
    tier_used = st.session_state["saved_tier"]
    log_used = st.session_state["saved_log"]

    st.divider()
    left, middle, right = st.columns([1.3, 1.0, 1.1])

    # left column: highlighted sentences
    with left:
        st.subheader("Left: Stylistic Polish Highlights")
        st.caption(
            f"Overall: **{res['polish_label']}** ({res['overall_polish']}) | "
            f"Sentence length SD: **{res['length_sd']}** | "
            f"Formal words: **{res['total_formal']}**"
        )

        for item in res["sentences"]:
            if item["level"] == "High":
                bg, border, tag = "#fef2f2", "#dc2626", "High Polish"
            elif item["level"] == "Moderate":
                bg, border, tag = "#fefce8", "#ca8a04", "Moderate Polish"
            else:
                bg, border, tag = "#f0fdf4", "#16a34a", "Low Polish"

            extra = (
                f"<br><small><b>Formal words:</b> {', '.join(item['formal_words'])}</small>"
                if item["formal_words"]
                else ""
            )
            st.markdown(
                f"""
                <div style="background:{bg}; border-left:5px solid {border}; padding:10px 12px;
                            border-radius:6px; margin-bottom:8px; color:#1f2937;">
                    <small><b>{tag}</b> (predictability: {item['pred']})</small><br>
                    {item['sentence']}
                    {extra}
                </div>
                """,
                unsafe_allow_html=True,
            )

    # middle column: reflection depth score
    with middle:
        st.subheader("Middle: Reflection Depth")
        if res["depth_score"] >= 60:
            st.success(f"**{res['depth_label']}** ({res['depth_score']}/100)")
        elif res["depth_score"] >= 30:
            st.warning(f"**{res['depth_label']}** ({res['depth_score']}/100)")
        else:
            st.error(f"**{res['depth_label']}** ({res['depth_score']}/100)")

        st.progress(res["depth_score"] / 100)
        st.markdown(f"**First-Person Cues:** `{res['fp_count']}` found")
        st.markdown(
            f"**Mistake / Emotion Words:** {', '.join(res['mistakes']) if res['mistakes'] else 'None found'}"
        )
        st.markdown(
            f"**Action / Learning Words:** {', '.join(res['actions']) if res['actions'] else 'None found'}"
        )
        st.caption("Based on Gibbs' Reflective Cycle.")

    # right column: disclosure log and marking sliders
    with right:
        st.subheader("Right: Disclosure & Rubric")
        color, title, msg = check_tier_match(tier_used, res)
        if color == "green":
            st.success(f"**{title}**\n\n{msg}")
        elif color == "amber":
            st.warning(f"**{title}**\n\n{msg}")
        else:
            st.error(f"**{title}**\n\n{msg}")

        st.markdown("**Student AI Disclosure Log**")
        st.markdown(
            f"- **Declared Tier:** {tier_used}\n"
            f"- **AI Tool:** {log_used['tool']}\n"
            f"- **Purpose:** {log_used['purpose']}\n"
            f"- **Human Edits:** {log_used['edits']}"
        )

        st.markdown("**Step 4: Lecturer Grading Rubric**")
                st.markdown("**Step 4: Lecturer Grading Rubric**")

        # auto-suggest starting scores from the analysis (lecturer can still adjust)
        suggested_s1 = max(1, min(10, round(res["depth_score"] / 10)))
        suggested_s2 = max(1, min(10, round((res["depth_score"] * 0.7) / 10) + 2))
        if color == "red":
            suggested_s1 = min(suggested_s1, 3)
            suggested_s2 = min(suggested_s2, 3)

        s1 = st.slider("Authentic Experience & Mistakes (0–10)", 0, 10, suggested_s1)
        s2 = st.slider("Critical Thinking & Evaluation (0–10)", 0, 10, suggested_s2)
        checked = st.checkbox("Disclosure log verified against highlighted cues")
        st.metric("Suggested Provisional Mark", f"{s1 + s2} / 20")
        if checked:
            st.caption("✅ Human-in-the-loop review recorded.")

        if checked:
            st.caption("✅ Human-in-the-loop review recorded.")
