# ePortfolio AI Governance & Explainable Review Workbench

A local, privacy-first Streamlit prototype developed for the **CN6000 Design Science Research (DSR)** dissertation at the **University of East London (UEL)**.

This application operationalises a **4-Tier AI Governance Framework** for authentic ePortfolio assessment. Rather than generating opaque "AI percentage" misconduct scores, it pairs explainable linguistic indicators with a student-declared AI disclosure log so human assessors can make informed moderation decisions.

---

## Key Features

- **100% Local Processing:** All document extraction and NLP scoring run locally. No student text is transmitted to external cloud APIs.
- **Multi-Format Input:** Supports `.txt`, `.docx`, and `.pdf` uploads as well as direct pasted reflection text.
- **Dual-Branch Linguistic Engine:**
  - **Stylistic Polish Branch:** Measures sentence-level predictability (using optional local `distilroberta-base` or fast lexical heuristics), formal transition markers, and sentence-length burstiness (CV).
  - **Reflection Depth Branch:** Evaluates cues aligned with **Gibbs' Reflective Cycle** — first-person agency, affective/challenge descriptors, and causal/action-planning statements.
- **4-Tier Governance Alignment:** Compares the student's self-declared tier (*Tier 1: No AI* to *Tier 4: Unauthorized Generation*) against the extracted linguistic evidence.
- **Human-in-the-Loop Grading Rubric:** Interactive lecturer scoring sliders, moderation notes, verification toggle, and a **downloadable JSON audit export**.
- **Custom Institutional UI:** Styled via `.streamlit/config.toml` and `styles.css`.

---

## Project Structure

```text
CN6000-Dissertation-Prototype/
├── .streamlit/
│   └── config.toml      # Native Streamlit theme (indigo/slate palette)
├── app.py               # Main Streamlit application & local NLP pipeline
├── requirements.txt     # Python dependencies
├── styles.css           # Custom CSS stylesheet (hero banner, tabs, cards)
└── README.md            # Project documentation
```

---

## How to Run Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the application:**
   ```bash
   streamlit run app.py
   ```

3. *(Optional)* Toggle **Use Local DistilRoBERTa** in the sidebar to enable transformer-based predictability scoring. Note that the first run will download the `distilroberta-base` weights from Hugging Face.

---

## Ethics & Governance Notice

This artefact is strictly a **decision-support tool** designed to assist human lecturers during moderation. It does not automate grading or academic integrity verdicts; final assessment decisions remain with the human assessor.

---

## Author

- **Module:** CN6000 — Design Science Research Dissertation
- **Institution:** University of East London (UEL)
