import io
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from docx import Document
from pypdf import PdfReader

# Must be the very first Streamlit call on the page
st.set_page_config(
    page_title="ePortfolio AI Governance Workbench | CN6000",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_stylesheet(file_name: str = "styles.css") -> None:
    # Load external CSS file if it exists
    css_path = Path(__file__).parent / file_name
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


load_stylesheet("styles.css")


# Governance tiers and word lists
GOVERNANCE_TIERS = [
    "Tier 1: No AI",
    "Tier 2: Editorial / Grammar Polish",
    "Tier 3: Structural / Brainstorming",
    "Tier 4: Unauthorized Generation",
]

AI_TOOLS = [
    "None",
    "ChatGPT",
    "Gemini",
    "Claude",
    "Grammarly",
    "GitHub Copilot",
    "Other",
]

# Phrases that show up a lot when an LLM smooths out a draft
FORMAL_TRANSITIONS = [
    "furthermore", "moreover", "consequently", "in conclusion", "crucially",
    "paramount", "underscored", "significantly enhances", "fundamental aspect",
    "optimal", "proactive", "scalability", "enterprise environments",
    "continuous monitoring", "nevertheless", "thus", "therefore it is essential",
    "it is imperative", "comprehensive", "facilitates", "streamlined",
]

# Simple keyword groups mapped to Gibbs' Reflective Cycle
GIBBS_LEXICON = {
    "First-Person Agency": [
        r"\bi\b", r"\bmy\b", r"\bme\b", r"\bi've\b", r"\bi'm\b", r"\bi'll\b", r"\bmyself\b",
    ],
    "Affective / Challenge Cues": [
        "frustrated", "mistake", "failed", "forgot", "wrong", "struggled",
        "confused", "couldn't figure out", "realised", "realized", "oversight",
        "bug", "error", "challenge", "unsure", "annoyed", "surprised", "difficult",
    ],
    "Causal & Action Planning": [
        "because", "next time", "i will", "therefore", "so that", "as a result",
        "changed", "before deployment", "before pushing", "in future", "lesson",
        "learned", "refactored", "tested", "decided", "would approach",
    ],
}


# File reading and local NLP helpers
def extract_text(uploaded_file) -> str:
    # Read plain text from txt, docx, or pdf uploads
    name = uploaded_file.name.lower()
    raw = uploaded_file.read()
    if name.endswith(".txt"):
        return raw.decode("utf-8", errors="ignore").strip()
    if name.endswith(".docx"):
        doc = Document(io.BytesIO(raw))
        return "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw))
        return "\n".join((page.extract_text() or "").strip() for page in reader.pages).strip()
    return ""


@st.cache_resource(show_spinner="Loading local DistilRoBERTa encoder...")
def load_local_transformer():
    # Cache the model so it doesn't reload on every click
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    model_name = "distilroberta-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    model.eval()
    return tokenizer, model, torch


def score_sentence_predictability(sentence: str, use_transformer: bool) -> float:
    # Returns a 0-1 score: higher means smoother/more predictable wording
    if use_transformer:
        try:
            tokenizer, model, torch = load_local_transformer()
            encoded = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128)
            with torch.no_grad():
                loss = model(**encoded, labels=encoded["input_ids"]).loss.item()
            return round(max(0.0, min(1.0, (5.5 - loss) / 4.0)), 2)
        except Exception:
            # Fall back to quick heuristic if the local model fails
            pass

    words = re.findall(r"\b\w+\b", sentence.lower())
    if not words:
        return 0.0
    avg_word_len = float(np.mean([len(w) for w in words]))
    return round(max(0.0, min(1.0, (avg_word_len - 3.8) / 2.5)), 2)


def split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text.strip())
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [p.strip() for p in parts if len(p.strip()) > 2]


def analyze_submission(text: str, use_transformer: bool = False) -> Optional[Dict]:
    sentences = split_sentences(text)
    if not sentences:
        return None

    all_words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    word_count = len(all_words)
    lexical_diversity = round(len(set(all_words)) / max(1, word_count), 2)

    # Branch A: stylistic polish and sentence rhythm (burstiness)
    sent_lengths = [len(re.findall(r"\b\w+\b", s)) for s in sentences]
    length_mean = float(np.mean(sent_lengths))
    length_sd = float(np.std(sent_lengths)) if len(sent_lengths) > 1 else 0.0
    burstiness_cv = round(length_sd / max(1.0, length_mean), 2)
    uniformity = max(0.0, min(1.0, 1.0 - (length_sd / 10.0)))

    sentence_records = []
    total_formal = 0
    pred_scores = []

    for idx, s in enumerate(sentences, start=1):
        s_low = s.lower()
        markers = [m for m in FORMAL_TRANSITIONS if m in s_low]
        total_formal += len(markers)
        pred = score_sentence_predictability(s, use_transformer)
        pred_scores.append(pred)

        # Blend predictability with formal transition hits
        polish_score = round(min(1.0, 0.55 * pred + 0.45 * min(1.0, len(markers) / 1.5)), 2)
        if polish_score >= 0.58:
            level = "High"
        elif polish_score >= 0.35:
            level = "Moderate"
        else:
            level = "Low"

        sentence_records.append({
            "index": idx,
            "sentence": s,
            "word_count": len(re.findall(r"\b\w+\b", s)),
            "predictability": pred,
            "polish_score": polish_score,
            "level": level,
            "markers": markers,
        })

    avg_pred = float(np.mean(pred_scores))
    formal_density = min(1.0, total_formal / max(1, len(sentences)))
    overall_polish = round(min(1.0, 0.40 * avg_pred + 0.35 * formal_density + 0.25 * uniformity), 2)

    if overall_polish >= 0.55:
        polish_band = "High Polish"
    elif overall_polish >= 0.32:
        polish_band = "Moderate Polish"
    else:
        polish_band = "Low Polish"

    # Branch B: Gibbs' Reflective Cycle cues
    low_text = text.lower()
    fp_hits = sum(len(re.findall(p, low_text)) for p in GIBBS_LEXICON["First-Person Agency"])
    affective_hits = [w for w in GIBBS_LEXICON["Affective / Challenge Cues"] if w in low_text]
    action_hits = [w for w in GIBBS_LEXICON["Causal & Action Planning"] if w in low_text]

    # Cap each category so one repeated word can't inflate the score
    depth_score = min(
        100,
        int(
            min(35, fp_hits * 7)
            + min(30, len(affective_hits) * 12)
            + min(35, len(action_hits) * 12)
        ),
    )

    if depth_score >= 60:
        depth_band = "Critical Reflection"
    elif depth_score >= 30:
        depth_band = "Descriptive Reflection"
    else:
        depth_band = "Low Reflection Depth"

    return {
        "word_count": word_count,
        "sentence_count": len(sentences),
        "lexical_diversity": lexical_diversity,
        "length_sd": round(length_sd, 2),
        "burstiness_cv": burstiness_cv,
        "total_formal": total_formal,
        "overall_polish": overall_polish,
        "polish_band": polish_band,
        "sentences": sentence_records,
        "fp_hits": fp_hits,
        "affective_hits": affective_hits,
        "action_hits": action_hits,
        "depth_score": depth_score,
        "depth_band": depth_band,
    }


def evaluate_governance_alignment(tier: str, metrics: Dict) -> Tuple[str, str, str]:
    # Compare declared tier against what the text checks found
    polish = metrics["overall_polish"]
    depth = metrics["depth_score"]

    if "Tier 1" in tier and polish >= 0.55 and depth < 35:
        return (
            "red",
            "Tier Mismatch — Manual Review Recommended",
            "High stylistic polish combined with very few personal reflection cues doesn't align "
            "with a Tier 1 (No AI) declaration. Worth a rubric check or quick chat with the student.",
        )
    if "Tier 2" in tier or "Tier 3" in tier:
        if depth >= 45:
            return (
                "amber",
                "Disclosed AI Assistance — Aligned",
                "Polish indicators match the declared editing or brainstorming tier, "
                "and authentic reflection cues are still present. Ready for normal grading.",
            )
        return (
            "amber",
            "Disclosed AI Assistance — Inspect Reflection Depth",
            "AI help was declared transparently, though personal reflection cues are sparse. "
            "Check the student's edit notes against the assessment rubric.",
        )
    if "Tier 4" in tier:
        return (
            "red",
            "Tier 4 — Unauthorized Generation",
            "Declared usage falls outside permitted boundaries under the 4-Tier Governance Framework.",
        )
    return (
        "green",
        "Tier 1 — Aligned",
        "Natural sentence variation and strong first-person cues fit independent authorship.",
    )


# Sidebar
with st.sidebar:
    st.header("Assessment Controls")
    input_mode = st.radio(
        "Submission Source",
        ["Upload Document (.txt, .docx, .pdf)", "Paste Reflection Text"],
    )

    use_transformer = st.toggle(
        "Use Local DistilRoBERTa",
        value=False,
        help="Turns on local distilroberta-base predictability scoring. Off uses fast lexical heuristics.",
    )

    st.divider()
    st.subheader("4-Tier Governance Scale")
    st.markdown(
        "- **Tier 1:** No AI assistance\n"
        "- **Tier 2:** Editorial / grammar polish\n"
        "- **Tier 3:** Structural / brainstorming\n"
        "- **Tier 4:** Unauthorized generation"
    )
    st.divider()
    st.caption(
        "All processing runs locally. No student text is sent to external APIs. "
        "Decision-support output only — final grading stays with the human assessor."
    )


# Hero header (styled by styles.css)
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-eyebrow">University of East London &middot; CN6000 Design Science Research</div>
        <h1 class="hero-title">ePortfolio AI Governance & Explainable Review Workbench</h1>
        <p class="hero-subtitle">
            Local decision-support platform pairing stylistic polish indicators and Gibbs' Reflective Cycle cues
            with a student-declared 4-Tier AI disclosure log.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# Main tabbed workspace
tab_input, tab_review, tab_method = st.tabs([
    "1. Submission & Declaration",
    "2. Explainable Review Dashboard",
    "3. Framework & Methodology",
])

with tab_input:
    col_doc, col_decl = st.columns([1.45, 1.0], gap="large")

    with col_doc:
        st.subheader("Portfolio Reflection")
        extracted_text = ""
        source_filename = "Pasted text"

        if input_mode == "Upload Document (.txt, .docx, .pdf)":
            uploaded_file = st.file_uploader(
                "Upload ePortfolio document",
                type=["txt", "docx", "pdf"],
                label_visibility="collapsed",
            )
            if uploaded_file is not None:
                source_filename = uploaded_file.name
                extracted_text = extract_text(uploaded_file)
                st.success(f"Loaded **{source_filename}** ({len(extracted_text.split())} words).")

            submission_text = st.text_area(
                "Extracted text (editable — trim to a 200-400 word reflective entry if needed)",
                value=extracted_text,
                height=260,
            )
        else:
            submission_text = st.text_area(
                "Paste reflective entry (recommended 200-400 words)",
                placeholder="Paste student ePortfolio reflection here...",
                height=260,
            )

    with col_decl:
        st.subheader("Student AI Disclosure Log")
        st.caption(
            "Self-declared metadata submitted by the student alongside their portfolio. "
            "Used to check alignment instead of relying on black-box AI percentages."
        )
        declared_tier = st.selectbox("Declared Governance Tier", GOVERNANCE_TIERS)
        ai_tool = st.selectbox("AI Tool Used", AI_TOOLS)
        prompt_purpose = st.text_input("Prompt Purpose", value="N/A" if ai_tool == "None" else "")
        human_edits = st.text_input(
            "Human Edits & Verification",
            value="All text authored independently." if ai_tool == "None" else "",
        )

        st.write("")
        run_btn = st.button("Run Governance Analysis", type="primary", use_container_width=True)

        if run_btn:
            if not submission_text.strip():
                st.warning("Upload a document or paste reflective text before running the analysis.")
            else:
                # Store results in session state so switching tabs doesn't wipe them
                st.session_state["analysis"] = analyze_submission(
                    submission_text, use_transformer=use_transformer
                )
                st.session_state["meta"] = {
                    "filename": source_filename,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "engine": "DistilRoBERTa (local)" if use_transformer else "Lexical Heuristics",
                    "tier": declared_tier,
                    "tool": ai_tool,
                    "purpose": prompt_purpose.strip() or "N/A",
                    "edits": human_edits.strip() or "N/A",
                }
                st.success("Analysis complete. Open **2. Explainable Review Dashboard** to inspect results.")


with tab_review:
    if "analysis" not in st.session_state or not st.session_state["analysis"]:
        st.info(
            "No submission analyzed yet. Upload or paste a reflection in "
            "**1. Submission & Declaration** and run the analysis."
        )
    else:
        res = st.session_state["analysis"]
        meta = st.session_state["meta"]
        verdict_color, verdict_title, verdict_msg = evaluate_governance_alignment(meta["tier"], res)

        # Top KPI strip
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.metric("Stylistic Polish", f"{res['overall_polish']:.2f}", res["polish_band"])
        with k2:
            st.metric("Reflection Depth", f"{res['depth_score']}/100", res["depth_band"])
        with k3:
            st.metric("Sentence Burstiness", f"CV {res['burstiness_cv']}", f"Length SD: {res['length_sd']} words")
        with k4:
            st.metric("Lexical Diversity", f"{res['lexical_diversity']:.2f}", f"{res['word_count']} words")

        st.divider()
        left_col, right_col = st.columns([1.45, 1.0], gap="large")

        # Left side: per-sentence evidence cards and rhythm bar chart
        with left_col:
            st.subheader("Sentence-Level Stylistic Polish Evidence")

            for row in res["sentences"]:
                with st.container(border=True):
                    c_meta, c_badge = st.columns([2, 1])
                    c_meta.caption(f"Sentence {row['index']}  |  {row['word_count']} words")
                    label = f"{row['level']} Polish ({row['polish_score']:.2f})"
                    if row["level"] == "High":
                        c_badge.error(label)
                    elif row["level"] == "Moderate":
                        c_badge.warning(label)
                    else:
                        c_badge.success(label)

                    st.write(row["sentence"])
                    if row["markers"]:
                        st.caption(f"**Transition markers:** {', '.join(row['markers'])}")

            st.subheader("Sentence Rhythm & Polish Profile")
            chart_df = pd.DataFrame(res["sentences"]).set_index("index")[["polish_score", "predictability"]]
            chart_df.columns = ["Polish Score", "Predictability"]
            st.bar_chart(chart_df, height=230)

        # Right side: governance verdict, Gibbs cues, rubric and JSON export
        with right_col:
            st.subheader("Governance Alignment")
            if verdict_color == "green":
                st.success(f"**{verdict_title}**\n\n{verdict_msg}")
            elif verdict_color == "amber":
                st.warning(f"**{verdict_title}**\n\n{verdict_msg}")
            else:
                st.error(f"**{verdict_title}**\n\n{verdict_msg}")

            st.subheader("Gibbs' Reflective Cycle Indicators")
            st.progress(res["depth_score"] / 100)
            st.markdown(f"**First-Person Agency:** `{res['fp_hits']}` occurrences")
            st.markdown(
                f"**Affective / Challenge Cues:** "
                f"{', '.join(res['affective_hits']) if res['affective_hits'] else 'None detected'}"
            )
            st.markdown(
                f"**Causal & Action Planning:** "
                f"{', '.join(res['action_hits']) if res['action_hits'] else 'None detected'}"
            )

            st.divider()
            st.subheader("Declared Disclosure Summary")
            st.markdown(
                f"- **Tier:** {meta['tier']}\n"
                f"- **Tool:** {meta['tool']}\n"
                f"- **Purpose:** {meta['purpose']}\n"
                f"- **Human Edits:** {meta['edits']}\n"
                f"- **Engine:** {meta['engine']}"
            )

            st.divider()
            st.subheader("Lecturer Grading Rubric (Human-in-the-Loop)")
            s_auth = st.slider("Authentic Experience & Mistakes (0-10)", 0, 10, 7)
            s_crit = st.slider("Critical Thinking & Evaluation (0-10)", 0, 10, 7)
            assessor_note = st.text_input(
                "Assessor Moderation Note",
                placeholder="Optional feedback or follow-up note...",
            )
            verified = st.checkbox("Disclosure log verified against linguistic evidence")

            st.metric("Provisional Rubric Mark", f"{s_auth + s_crit} / 20")

            # Pack everything into a downloadable JSON audit record
            audit_payload = {
                "submission": meta,
                "metrics": {
                    "word_count": res["word_count"],
                    "overall_polish": res["overall_polish"],
                    "polish_band": res["polish_band"],
                    "depth_score": res["depth_score"],
                    "depth_band": res["depth_band"],
                    "burstiness_cv": res["burstiness_cv"],
                    "lexical_diversity": res["lexical_diversity"],
                },
                "governance_verdict": verdict_title,
                "assessor_review": {
                    "authentic_experience": s_auth,
                    "critical_thinking": s_crit,
                    "provisional_mark": f"{s_auth + s_crit}/20",
                    "disclosure_verified": verified,
                    "note": assessor_note,
                },
            }
            st.download_button(
                "Export Moderation Audit (JSON)",
                data=json.dumps(audit_payload, indent=2),
                file_name=f"audit_{meta['timestamp'].replace(' ', '_').replace(':', '')}.json",
                mime="application/json",
                use_container_width=True,
            )


with tab_method:
    st.subheader("Framework & Scoring Overview")
    st.markdown(
        """
        This prototype puts the **4-Tier AI Governance Framework** into practice as part of a
        Design Science Research (DSR) artefact for authentic ePortfolio assessment. Instead of
        spitting out a black-box misconduct percentage, it surfaces two linguistic views beside
        the student's self-declared disclosure log.

        1. **Stylistic Polish Branch:** Looks at sentence-level predictability (optional local
           `distilroberta-base` or lexical heuristics), formal transition markers, and sentence-length
           burstiness (coefficient of variation).
        2. **Reflection Depth Branch:** Checks for cues linked to **Gibbs' Reflective Cycle** —
           first-person agency, affective/challenge descriptors, and causal/action-planning statements.
        3. **Human-in-the-Loop Moderation:** Flags show *alignment* or *mismatch* for a lecturer to
           inspect. Final marks and any academic integrity follow-up always stay with the human assessor.
        """
    )
