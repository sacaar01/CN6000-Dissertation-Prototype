# AI in E-Portfolio Framework (CN6000)

A local, explainable decision-support prototype for the University of East London (UEL) CN6000 dissertation: **"Generative AI and the Future of Digital Portfolios: Developing an AI Classification Prototype and Governance Framework for Authentic Assessment in Higher Education."**

Instead of outputting a punitive Turnitin-style "AI percentage," this tool gives lecturers visual cues alongside the student's **4-Tier AI Disclosure Log** so final grading stays in human hands.

## What It Does
* **File Upload & Text Input:** Upload a `.txt`, `.docx`, or `.pdf` e-portfolio document (or paste a 200–400 word reflection directly).
* **Left Panel — Stylistic Polish Highlights:** Checks sentence-level predictability (optional local **DistilRoBERTa** model or a fast rule-based fallback), sentence length uniformity, and formal transition words.
* **Middle Panel — Reflection Depth:** Looks for cues based on **Gibbs' Reflective Cycle** (first-person agency, mistakes/emotions, and action/learning statements).
* **Right Panel — Disclosure & Rubric:** Compares what the text analysis found against the student's declared tier and provides a simple lecturer grading rubric.

## 4-Tier AI Governance Reference
* **Tier 1: No AI** — Written completely independently.
* **Tier 2: Editorial / Grammar Polish** — Own draft, lightly edited for grammar and flow.
* **Tier 3: Structural / Brainstorming** — AI used for outlines or ideas, rewritten by the student.
* **Tier 4: Unauthorized Generation** — AI generated the core work without permission.

## How to Run (GitHub Codespaces or Local)
1. Install the required packages:
   ```bash
   pip install -r requirements.txt
