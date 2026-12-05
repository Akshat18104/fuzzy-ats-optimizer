import os
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nlp_pipeline import nlp

SECTION_PATTERNS = {
    "summary": re.compile(r"^\s*(?:professional\s+)?(?:summary|profile|objective|about(?:\s+me)?)\b[:\s]*$", re.IGNORECASE),
    "experience": re.compile(r"^\s*(?:work\s+|professional\s+)?(?:experience|employment(?:\s+history)?|career\s+history)\b[:\s]*$", re.IGNORECASE),
    "projects": re.compile(r"^\s*(?:key\s+|academic\s+|personal\s+|selected\s+)?projects?\b[:\s]*$", re.IGNORECASE),
    "skills": re.compile(r"^\s*(?:technical\s+|core\s+|key\s+)?skills(?:\s*&\s*tools)?|competencies|technologies\b[:\s]*$", re.IGNORECASE),
    "education": re.compile(r"^\s*(?:education|academic\s+background|qualifications)\b[:\s]*$", re.IGNORECASE),
    "certifications": re.compile(r"^\s*(?:certifications?|licenses?|awards?|publications?)\b[:\s]*$", re.IGNORECASE),
}

STRONG_ACTION_VERBS = {
    "accelerated", "achieved", "architected", "automated", "built", "championed",
    "collaborated", "consolidated", "constructed", "coordinated", "created",
    "decreased", "delivered", "deployed", "designed", "developed", "devised",
    "directed", "doubled", "drove", "eliminated", "engineered", "enhanced",
    "established", "evaluated", "executed", "expanded", "expedited", "facilitated",
    "formulated", "founded", "generated", "grew", "headed", "identified",
    "implemented", "improved", "increased", "initiated", "innovated", "instituted",
    "integrated", "introduced", "launched", "led", "leveraged", "maintained",
    "managed", "maximized", "mentored", "migrated", "minimized", "modernized",
    "negotiated", "optimized", "orchestrated", "organized", "overhauled",
    "partnered", "pioneered", "planned", "produced", "programmed", "published",
    "quantified", "rearchitected", "redesigned", "reduced", "refactored",
    "reengineered", "resolved", "restructured", "revamped", "scaled", "secured",
    "simplified", "solved", "spearheaded", "standardized", "streamlined",
    "strengthened", "supervised", "surpassed", "tested", "trained", "transformed",
    "tripled", "tuned", "unified", "upgraded", "validated",
}

WEAK_PHRASES = [
    "responsible for",
    "duties included",
    "duties include",
    "helped with",
    "helped to",
    "worked on",
    "worked with",
    "assisted with",
    "assisted in",
    "tasked with",
    "participated in",
    "involved in",
    "handled",
]

METRIC_PATTERN = re.compile(
    r"(?:\$\s*\d[\d,.]*|\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?x\b|"
    r"\b\d[\d,.]*\+?\s*(?:users?|clients?|customers?|requests?|req/s|rps|ms|sec|seconds?|minutes?|hours?|days?|months?|years?|gb|mb|tb|k|m|b|pipelines?|models?|services?|apis?|endpoints?|tickets?|bugs?|engineers?|developers?|members?|projects?)\b)",
    re.IGNORECASE,
)


def segment_resume_sections(raw_text: str) -> dict[str, str]:
    """Segments raw resume text into standard logical sections."""
    sections: dict[str, list[str]] = defaultdict(list)
    current_section = "header"

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        matched_section = None
        if len(stripped) <= 45:
            clean_heading = re.sub(r"[^a-zA-Z\s&/]", "", stripped).strip()
            for sec_name, pattern in SECTION_PATTERNS.items():
                if pattern.match(clean_heading):
                    matched_section = sec_name
                    break

        if matched_section:
            current_section = matched_section
        else:
            sections[current_section].append(stripped)

    return {k: "\n".join(v) for k, v in sections.items()}


def _detect_pdf_columns(page) -> bool:
    """
    Detects multi-column layout by checking if non-trivial words cluster on both
    left and right halves of the page within overlapping vertical (top) bands.
    """
    words = page.extract_words() or []
    if len(words) < 25:
        return False

    mid_x = page.width * 0.5
    margin_guard = page.width * 0.08  # ignore single centered lines near the middle
    left_bands: set[int] = set()
    right_bands: set[int] = set()

    for w in words:
        x0, x1, top = w["x0"], w["x1"], w["top"]
        band = int(top // 14)
        # Word stays clearly on left half or clearly starts on right half
        if x1 < mid_x - margin_guard * 0.25:
            left_bands.add(band)
        elif x0 > mid_x + margin_guard * 0.25:
            right_bands.add(band)

    overlapping_bands = left_bands & right_bands
    # Require >= 3 words on the right side per band so right-aligned job dates
    # (e.g. "2022 - Present") don't falsely trigger a two-column warning.
    right_multiword_bands = 0
    band_right_counts: dict[int, int] = defaultdict(int)
    for w in words:
        if w["x0"] > mid_x + margin_guard * 0.25:
            band_right_counts[int(w["top"] // 14)] += 1
    for b in overlapping_bands:
        if band_right_counts[b] >= 3:
            right_multiword_bands += 1

    return right_multiword_bands >= 4


def analyze_formatting(file_path: str, raw_text: str) -> dict:
    """
    Automatically inspects PDF or DOCX structure for ATS readability and produces
    a formatting score (0-10) plus actionable diagnostics.
    """
    ext = os.path.splitext(file_path)[1].lower()
    score = 10.0
    diagnostics: list[dict] = []

    text_stripped = raw_text.strip()
    char_count = len(text_stripped)
    word_count = len(text_stripped.split())

    page_count = 1
    table_count = 0
    image_count = 0
    multi_column_pages: list[int] = []
    has_textboxes = False

    if ext == ".pdf":
        try:
            with pdfplumber.open(file_path) as pdf:
                page_count = max(1, len(pdf.pages))
                for idx, page in enumerate(pdf.pages, start=1):
                    tables = page.extract_tables() or []
                    table_count += len(tables)
                    images = page.images or []
                    image_count += len(images)
                    if _detect_pdf_columns(page):
                        multi_column_pages.append(idx)
        except Exception as e:
            diagnostics.append({
                "status": "warning",
                "check": "PDF Structure Inspection",
                "message": f"Could not fully inspect PDF geometry ({e}).",
            })
    elif ext == ".docx":
        try:
            with zipfile.ZipFile(file_path) as zf:
                if "word/document.xml" in zf.namelist():
                    root = ET.fromstring(zf.read("word/document.xml"))
                    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
                    table_count = len(root.findall(".//w:tbl", ns))
                    image_count = len(root.findall(".//w:drawing", ns))
                    has_textboxes = len(root.findall(".//w:txbxContent", ns)) > 0
                    page_count = max(1, round(word_count / 450))
        except Exception as e:
            diagnostics.append({
                "status": "warning",
                "check": "DOCX Structure Inspection",
                "message": f"Could not inspect DOCX XML structure ({e}).",
            })

    # Check extractable text first—scanned/Canva image PDFs look fine visually to humans
    # but return almost nothing to an automated ATS parser.
    if char_count < 120:
        score -= 7.5
        diagnostics.append({
            "status": "error",
            "check": "Extractable Text Layer",
            "message": f"Only {char_count} characters extracted. File appears image-only or rasterized; ATS parsers cannot read it.",
        })
    elif word_count < 120:
        score -= 2.5
        diagnostics.append({
            "status": "warning",
            "check": "Content Length",
            "message": f"Resume is very short ({word_count} words). Aim for 300–900 words of concrete experience.",
        })
    else:
        diagnostics.append({
            "status": "pass",
            "check": "Extractable Text Layer",
            "message": f"Clean text layer detected ({word_count} words across {page_count} page(s)).",
        })

    # Multi-column layouts often interleave left and right lines when read sequentially.
    if multi_column_pages:
        score -= 2.5
        pages_str = ", ".join(str(p) for p in multi_column_pages)
        diagnostics.append({
            "status": "warning",
            "check": "Multi-Column Layout",
            "message": f"Multi-column alignment detected on page(s) {pages_str}. Legacy ATS parsers may scramble left/right column text.",
        })
    else:
        diagnostics.append({
            "status": "pass",
            "check": "Reading Order",
            "message": "Single-column linear reading order detected (ATS-safe).",
        })

    # Tables and floating text boxes frequently detach dates or titles from their roles.
    if table_count > 0 or has_textboxes:
        penalty = min(2.5, 1.25 * table_count + (1.5 if has_textboxes else 0.0))
        score -= penalty
        diagnostics.append({
            "status": "warning",
            "check": "Tables & Text Boxes",
            "message": f"Detected {table_count} table(s){' and text boxes' if has_textboxes else ''}. Tables can split dates or job titles during parsing.",
        })
    else:
        diagnostics.append({
            "status": "pass",
            "check": "Tables & Grids",
            "message": "No layout tables or floating text boxes found.",
        })

    # Flag embedded images and private-use icon fonts (e.g., FontAwesome glyphs).
    private_use_glyphs = len(re.findall(r"[\uf000-\uf8ff]", raw_text))
    if image_count > 0 or private_use_glyphs > 3:
        penalty = min(1.5, 0.4 * image_count + (0.5 if private_use_glyphs > 3 else 0.0))
        score -= penalty
        diagnostics.append({
            "status": "warning",
            "check": "Images & Icon Fonts",
            "message": f"Found {image_count} embedded image(s) and {private_use_glyphs} icon glyph(s). Avoid putting skills/contact info inside graphics.",
        })

    # Conventional section titles help parsers bucket experience vs. education reliably.
    sections = segment_resume_sections(raw_text)
    core_sections = [s for s in ("experience", "education", "skills") if s in sections]
    missing_core = [s.title() for s in ("experience", "education", "skills") if s not in sections]
    if missing_core:
        score -= 0.7 * len(missing_core)
        diagnostics.append({
            "status": "warning",
            "check": "Standard Section Headings",
            "message": f"Missing standard heading(s): {', '.join(missing_core)}. Use conventional section titles for reliable ATS categorization.",
        })
    else:
        diagnostics.append({
            "status": "pass",
            "check": "Standard Section Headings",
            "message": f"All core sections detected ({', '.join(s.title() for s in sections if s != 'header')}).",
        })

    # Make sure contact info lives in the body text rather than an unparsed header graphic.
    has_email = bool(re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", raw_text))
    has_phone = bool(re.search(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}", raw_text))
    if not has_email or not has_phone:
        missing_contact = [label for ok, label in ((has_email, "email"), (has_phone, "phone")) if not ok]
        score -= 0.6 * len(missing_contact)
        diagnostics.append({
            "status": "warning",
            "check": "Contact Information",
            "message": f"Could not detect {' and '.join(missing_contact)} in extractable text (check headers/footers).",
        })
    else:
        diagnostics.append({
            "status": "pass",
            "check": "Contact Information",
            "message": "Email and phone number cleanly extracted.",
        })

    # Gentle nudge for overly long resumes rather than a harsh penalty.
    if page_count > 3:
        score -= 0.8
        diagnostics.append({
            "status": "warning",
            "check": "Page Length",
            "message": f"Resume spans {page_count} pages. Keeping it to 1–2 pages improves recruiter readability.",
        })

    final_score = round(float(np.clip(score, 0.0, 10.0)), 2)

    return {
        "formatting_score": final_score,
        "diagnostics": diagnostics,
        "layout_metrics": {
            "file_type": ext.lstrip(".") or "pdf",
            "page_count": page_count,
            "word_count": word_count,
            "char_count": char_count,
            "table_count": table_count,
            "image_count": image_count,
            "multi_column_pages": multi_column_pages,
            "detected_sections": [s for s in sections.keys() if s != "header"],
            "core_sections_present": len(core_sections),
        },
    }


def _tfidf_cosine(text_a: str, text_b: str) -> float:
    """Computes blended word (1-2 gram) and char_wb (3-5 gram) TF-IDF cosine similarity."""
    if not text_a.strip() or not text_b.strip():
        return 0.0
    try:
        word_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        w_mat = word_vec.fit_transform([text_a, text_b])
        word_sim = float(cosine_similarity(w_mat[0:1], w_mat[1:2])[0][0])

        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        c_mat = char_vec.fit_transform([text_a, text_b])
        char_sim = float(cosine_similarity(c_mat[0:1], c_mat[1:2])[0][0])

        return 0.65 * word_sim + 0.35 * char_sim
    except ValueError:
        return 0.0


def _spacy_semantic_sim(text_a: str, text_b: str) -> float:
    """Computes spaCy vector/contextual similarity safely (without empty-vector warnings)."""
    if not text_a.strip() or not text_b.strip():
        return 0.0
    doc_a = nlp(text_a[:12000])
    doc_b = nlp(text_b[:12000])
    # Filter to content tokens to avoid stopword inflation
    tokens_a = [t for t in doc_a if not t.is_stop and not t.is_punct and t.has_vector]
    tokens_b = [t for t in doc_b if not t.is_stop and not t.is_punct and t.has_vector]
    if not tokens_a or not tokens_b:
        return 0.0
    vec_a = np.mean([t.vector for t in tokens_a], axis=0)
    vec_b = np.mean([t.vector for t in tokens_b], axis=0)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    sim = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    return max(0.0, min(1.0, sim))


def analyze_relevance(raw_text: str, job_description: str) -> dict:
    """
    Automatically evaluates how closely the applicant's experience & projects align
    with the job description on a 0-10 scale.
    Uses section-weighted TF-IDF + spaCy semantic similarity (with optional
    sentence-transformers support when ATS_USE_TRANSFORMERS=1).
    """
    if not raw_text.strip() or not job_description.strip():
        return {
            "project_relevance": 0.0,
            "relevance_breakdown": {
                "tfidf_similarity": 0.0,
                "semantic_similarity": 0.0,
                "experience_focus_similarity": 0.0,
                "engine": "hybrid-nlp",
                "detected_sections": [],
            },
        }

    sections = segment_resume_sections(raw_text)
    exp_proj_text = "\n".join(
        sections[s] for s in ("experience", "projects", "summary") if s in sections and sections[s].strip()
    )
    focus_text = exp_proj_text if len(exp_proj_text.split()) >= 25 else raw_text

    tfidf_full = _tfidf_cosine(raw_text, job_description)
    tfidf_focus = _tfidf_cosine(focus_text, job_description)
    spacy_sim = _spacy_semantic_sim(focus_text, job_description)

    engine_used = "tfidf+spacy"
    transformer_sim = None

    if os.environ.get("ATS_USE_TRANSFORMERS") == "1":
        try:
            from sentence_transformers import SentenceTransformer, util  # type: ignore

            model = SentenceTransformer("all-MiniLM-L6-v2")
            emb_res = model.encode(focus_text[:8000], convert_to_tensor=True)
            emb_jd = model.encode(job_description[:8000], convert_to_tensor=True)
            transformer_sim = max(0.0, min(1.0, float(util.cos_sim(emb_res, emb_jd).item())))
            engine_used = "sentence-transformers+tfidf"
        except Exception:
            transformer_sim = None

    if transformer_sim is not None:
        raw_blend = 0.55 * transformer_sim + 0.30 * tfidf_focus + 0.15 * tfidf_full
        # Transformer cosine typically ranges 0.25 (weak) to 0.85 (very strong)
        calibrated = np.clip((raw_blend - 0.15) / 0.65, 0.0, 1.0) * 10.0
        semantic_display = transformer_sim
    else:
        # Calibrate to empirical ranges: TF-IDF resume/JD cosine typically sits in [0.08, 0.55],
        # while en_core_web_sm averaged token vectors cluster higher around [0.40, 0.88].
        tfidf_norm = float(np.clip((0.65 * tfidf_focus + 0.35 * tfidf_full) / 0.48, 0.0, 1.0))
        spacy_norm = float(np.clip((spacy_sim - 0.40) / 0.48, 0.0, 1.0))
        calibrated = (0.68 * tfidf_norm + 0.32 * spacy_norm) * 10.0
        semantic_display = spacy_sim

    final_relevance = round(float(np.clip(calibrated, 0.0, 10.0)), 2)

    return {
        "project_relevance": final_relevance,
        "relevance_breakdown": {
            "tfidf_similarity": round(tfidf_full * 100, 1),
            "experience_focus_similarity": round(tfidf_focus * 100, 1),
            "semantic_similarity": round(semantic_display * 100, 1),
            "engine": engine_used,
            "detected_sections": [s for s in sections.keys() if s != "header"],
        },
    }


def _extract_candidate_bullets(raw_text: str) -> list[str]:
    """Extracts bullet points or experience/project achievement lines from resume text."""
    sections = segment_resume_sections(raw_text)
    target_text = "\n".join(
        sections[s] for s in ("experience", "projects") if s in sections and sections[s].strip()
    )
    if not target_text.strip():
        target_text = raw_text

    bullets: list[str] = []
    bullet_prefix = re.compile(r"^\s*(?:[•\-\*▪◦‣–—]|\d+[.)])\s+(.+)$")

    for line in target_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        m = bullet_prefix.match(stripped)
        if m:
            content = m.group(1).strip()
            if len(content.split()) >= 4:
                bullets.append(content)
        elif len(stripped.split()) >= 7 and not stripped.endswith(":"):
            # Include sentence-like experience lines when PDF omits bullet glyphs
            first_word = re.sub(r"[^a-zA-Z]", "", stripped.split()[0]).lower()
            if first_word in STRONG_ACTION_VERBS or any(p in stripped.lower() for p in WEAK_PHRASES):
                bullets.append(stripped)

    return bullets


def analyze_bullet_impact(raw_text: str) -> dict:
    """
    Lints resume bullet points for strong action verbs, weak passive phrasing,
    and quantifiable metrics, producing an impact_score (0-10) and feedback.
    """
    bullets = _extract_candidate_bullets(raw_text)
    if not bullets:
        return {
            "impact_score": 4.5,
            "total_bullets": 0,
            "quantified_bullets": 0,
            "strong_verb_bullets": 0,
            "weak_bullets_count": 0,
            "quantified_ratio": 0.0,
            "feedback": [
                {
                    "bullet": "No clear bullet points detected in Experience/Projects.",
                    "issue": "Structure & Impact",
                    "suggestion": "Use concise bullet points starting with strong action verbs and measurable results (%, $, latency, scale).",
                }
            ],
        }

    quantified_count = 0
    strong_verb_count = 0
    weak_count = 0
    feedback: list[dict] = []

    for b in bullets:
        b_lower = b.lower()
        first_word = re.sub(r"[^a-zA-Z]", "", b_lower.split()[0])
        has_strong_verb = first_word in STRONG_ACTION_VERBS
        has_metric = bool(METRIC_PATTERN.search(b))
        matched_weak = next((wp for wp in WEAK_PHRASES if wp in b_lower), None)

        if has_strong_verb:
            strong_verb_count += 1
        if has_metric:
            quantified_count += 1
        if matched_weak:
            weak_count += 1

        if len(feedback) < 5:
            if matched_weak:
                feedback.append({
                    "bullet": b[:140] + ("..." if len(b) > 140 else ""),
                    "issue": f"Weak passive phrase ('{matched_weak}')",
                    "suggestion": "Replace passive phrasing with a strong action verb (e.g., Engineered, Spearheaded, Reduced) and add a measurable outcome.",
                })
            elif not has_metric or not has_strong_verb:
                missing_parts = []
                if not has_strong_verb:
                    missing_parts.append("strong opening action verb")
                if not has_metric:
                    missing_parts.append("quantifiable metric (%, $, time, scale)")
                feedback.append({
                    "bullet": b[:140] + ("..." if len(b) > 140 else ""),
                    "issue": f"Missing {' & '.join(missing_parts)}",
                    "suggestion": "Follow XYZ format: 'Accomplished [X] as measured by [Y], by doing [Z].'",
                })

    total = len(bullets)
    quant_ratio = quantified_count / total
    verb_ratio = strong_verb_count / total
    weak_penalty = min(2.0, (weak_count / total) * 4.0)

    # Base 2.0 + up to 4.5 for metrics + up to 3.5 for strong action verbs - passive penalty
    raw_score = 2.0 + (4.5 * min(1.0, quant_ratio / 0.65)) + (3.5 * min(1.0, verb_ratio / 0.80)) - weak_penalty
    impact_score = round(float(np.clip(raw_score, 0.0, 10.0)), 2)

    return {
        "impact_score": impact_score,
        "total_bullets": total,
        "quantified_bullets": quantified_count,
        "strong_verb_bullets": strong_verb_count,
        "weak_bullets_count": weak_count,
        "quantified_ratio": round(quant_ratio * 100, 1),
        "feedback": feedback,
    }
