# Fuzzy ATS Resume Optimizer

Most Applicant Tracking System (ATS) checkers act like rigid gatekeepers: hit an arbitrary keyword threshold or use a two-column layout, and your resume gets binned with zero explanation. On the flip side, pure deep-learning scorers act like black boxes—they give you a number without telling you *why* or *how* to fix it.

**Fuzzy ATS Resume Optimizer** takes a different approach. It pairs an automated NLP and PDF/DOCX layout parser with a **4-input Mamdani Fuzzy Inference System (FIS)** built on `scikit-fuzzy`. Instead of hard yes/no cutoffs, it models hiring ambiguity using overlapping linguistic sets (`Low`, `Moderate`, `High`, etc.) and shows you the exact rules, missing skills, layout warnings, and weak bullet points driving your score.

---

## What It Does

- **PDF & DOCX Parsing + Raw ATS Preview**  
  Extracts text from `.pdf` (via `pdfplumber`) and `.docx` files and shows the raw text stream in the UI so you can immediately spot scrambled columns or unreadable sections.
- **Smart Skill & Synonym Matching**  
  Goes beyond single-word nouns using `spaCy` `PhraseMatcher`, regex rules for symbol-heavy tech (`C++`, `C#`, `.NET`, `CI/CD`, `Node.js`), synonym normalization (`k8s` → `kubernetes`, `ml` → `machine learning`, `postgres` → `postgresql`), and required vs. preferred job-description weighting.
- **Automated ATS Formatting Diagnostics (0–10)**  
  Inspects your file for image-only/rasterized pages, multi-column layouts, embedded tables or floating text boxes, missing standard headings (`Experience`, `Education`, `Skills`), and missing contact details.
- **Automated Semantic Relevance (0–10)**  
  Segments your resume into logical sections and compares your *Experience*, *Projects*, and *Summary* against the job description using section-weighted TF-IDF cosine similarity and `spaCy` vector similarity (with optional `sentence-transformers` support).
- **Bullet-Point Impact & Action-Verb Linter (0–10)**  
  Flags passive phrasing (*"Responsible for..."*, *"Worked on..."*) and unquantified bullets, nudging you toward strong action verbs and measurable results (`%`, `$`, latency, scale).
- **Explainable Fuzzy Inference (XAI)**  
  Feeds all four signals—`keyword`, `relevance`, `formatting`, and `impact`—into an 81-rule Mamdani fuzzy system. Returns a crisp pass probability (`0–100%`), output membership degrees across `Discard`, `Unlikely`, `Borderline`, `Probable`, and `Guaranteed`, an interactive SVG membership curve, and the top rules that fired.
- **Manual What-If Mode & Iteration History**  
  Switch between **Auto-Analyze** and **Manual Override** to test score sensitivity, and track your resume revisions over time in SQLite via the **History & Trends** tab.

---

## How the Scoring Pipeline Works

```text
Resume (.pdf / .docx) + Job Description
   │
   ├──► nlp_pipeline.py ──► Skill normalization & weighted overlap (0–100%)
   ├──► analyzers.py    ──► Layout & parser readability check (0–10)
   ├──► analyzers.py    ──► Section-weighted semantic relevance (0–10)
   └──► analyzers.py    ──► Bullet action-verb & metrics linter (0–10)
            │
            ▼
       fuzzy_eng.py (4-Input Mamdani FIS, 81 Rules, Centroid Defuzzification)
            │
            ▼
   Pass Probability (%) + Membership Curve + Fired Rules + Actionable Fixes
```

---

## Project Structure

```text
fuzzy-ats-optimizer/
├── backend/
│   ├── app.py                  # Flask server, upload validation, /evaluate & /history API
│   ├── nlp_pipeline.py         # PDF/DOCX extraction, skill taxonomy, synonym & overlap logic
│   ├── analyzers.py            # Formatting diagnostics, semantic relevance, bullet impact linter
│   ├── fuzzy_eng.py            # 4-input Mamdani fuzzy inference engine & XAI breakdown
│   ├── requirements.txt        # Points to root requirements.txt
│   └── database/
│       ├── schema.sql          # SQLite schema for resume_evaluations
│       └── setup_db.py         # Idempotent DB creation and column migration helper
├── frontend/
│   └── index.html              # Single-page dashboard (pure HTML/CSS/SVG + JS, no build step)
├── data/
│   ├── mock_resumes.csv        # Benchmark test cases across strong, weak & mismatched resumes
│   └── samples/                # Ready-to-upload sample resumes & job description
├── tests/
│   ├── test_fuzzy_eng.py       # Monotonicity, clamping, softened poor-formatting & XAI tests
│   ├── test_nlp_pipeline.py    # Synonyms, stop-noun filtering, JD weighting & DOCX tests
│   ├── test_analyzers.py       # Sectioning, relevance, bullet linter, formatting & CSV benchmark
│   └── test_api.py             # End-to-end Flask API & SQLite history lifecycle tests
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Getting Started

### Prerequisites
- Python **3.10+** (tested on Python 3.13)

### Installation

```bash
git clone https://github.com/Akshat18104/fuzzy-ats-optimizer.git
cd fuzzy-ats-optimizer

# Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# Install dependencies and the spaCy English model
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Run the App

```bash
python backend/app.py
```

Then open **http://127.0.0.1:5000** in your browser. The SQLite database (`backend/database/ats_history.sqlite`) is created and migrated automatically on startup.

---

## Try It Out Right Away

Sample files are included in `data/samples/` so you can see how the optimizer scores revisions:

1. Upload **`data/samples/jane_doe_v1_weak.docx`** and paste **`data/samples/job_description_backend.txt`** — see missing skills, weak passive bullet warnings, and a `Borderline` score.
2. Upload **`data/samples/jane_doe_backend_strong.pdf`** against the same job description — watch the score climb to `Guaranteed` (`~89%`).
3. Open the **History & Trends** tab to see the revision jump plotted on the progress chart.

---

## Optional Dense Transformer Mode

By default, semantic relevance runs completely offline using section-weighted TF-IDF and `spaCy` token vectors so the app starts quickly without downloading large model weights. If you have `sentence-transformers` installed and want dense `all-MiniLM-L6-v2` embeddings instead, set:

```bash
# Windows PowerShell
$env:ATS_USE_TRANSFORMERS="1"
python backend/app.py
```

---

## API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the web dashboard (`frontend/index.html`) |
| `/health` | `GET` | Health check (`{"status": "ok"}`) |
| `/evaluate` | `POST` | Multipart upload (`resume`, `job_description`, optional `job_title`, `scoring_mode=auto\|manual`) returning scores, skill lists, diagnostics, XAI rules, and raw text preview |
| `/history` | `GET` | Returns recent evaluations (`?limit=40`) and aggregate summary stats |
| `/history/<id>` | `DELETE` | Deletes a saved evaluation record by ID |

---

## Running Tests

No external test runner is required—the entire suite uses Python's built-in `unittest` (and also works with `pytest`):

```bash
python -m unittest discover -s tests -v
```
