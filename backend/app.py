import contextlib
import json
import os
import sqlite3
import sys
import tempfile
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "frontend"))
DB_DIR = os.path.join(BASE_DIR, "database")
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
if DB_DIR not in sys.path:
    sys.path.insert(0, DB_DIR)

from analyzers import analyze_bullet_impact, analyze_formatting, analyze_relevance
from fuzzy_eng import evaluate_fuzzy_ats
from nlp_pipeline import calculateOverlap, extract_text_from_file
from setup_db import initialize_database

ALLOWED_EXTENSIONS = {".pdf", ".docx"}
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
DEFAULT_DB_PATH = os.path.join(DB_DIR, "ats_history.sqlite")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
CORS(app)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit
app.config["DB_PATH"] = DEFAULT_DB_PATH

initialize_database(app.config["DB_PATH"])


def _get_db_path() -> str:
    return app.config.get("DB_PATH", DEFAULT_DB_PATH)


def _parse_optional_score(raw_value: str | None, field_name: str) -> float | None:
    """Parses and validates an optional 0-10 score override."""
    if raw_value is None or str(raw_value).strip() == "":
        return None
    try:
        val = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"'{field_name}' must be a valid number.") from exc
    if not (0.0 <= val <= 10.0):
        raise ValueError(f"'{field_name}' must be between 0 and 10.")
    return round(val, 2)


def _infer_job_title(job_description: str, explicit_title: str | None) -> str:
    if explicit_title and explicit_title.strip():
        return explicit_title.strip()[:100]
    for line in job_description.splitlines():
        cleaned = line.strip(" -•*:\t")
        if 3 <= len(cleaned) <= 75:
            return cleaned
    return "Untitled Role"


def ToDatabase(
    keyword: float,
    relevance: float,
    formatting: float,
    final_score: float,
    impact: float = 5.0,
    resume_name: str = "resume.pdf",
    job_title: str = "Untitled Role",
    final_membership: str = "Unknown",
    matched_count: int = 0,
    required_count: int = 0,
    matched_skills: list[str] | None = None,
    missing_skills: list[str] | None = None,
) -> int | None:
    """Stores the evaluation submission to track user progress over time."""
    db_path = _get_db_path()
    try:
        # Note: sqlite3.connect's `with` block only commits/rolls back—it does NOT close
        # the file handle, which leaves locks open on Windows unless wrapped with closing().
        with contextlib.closing(sqlite3.connect(db_path)) as conn:
            cursor = conn.cursor()
            sql_query = """
            INSERT INTO resume_evaluations (
                resume_name, job_title, keyword_overlap, project_relevance,
                formatting_score, impact_score, final_pass_probability,
                final_membership, matched_count, required_count,
                matched_skills, missing_skills
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            cursor.execute(
                sql_query,
                (
                    resume_name,
                    job_title,
                    round(float(keyword), 2),
                    round(float(relevance), 2),
                    round(float(formatting), 2),
                    round(float(impact), 2),
                    round(float(final_score), 2),
                    final_membership,
                    int(matched_count),
                    int(required_count),
                    json.dumps(matched_skills or []),
                    json.dumps(missing_skills or []),
                ),
            )
            conn.commit()
            return cursor.lastrowid
    except Exception as e:
        print(f"Database error: {e}")
        return None


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"status": "error", "message": "Uploaded file exceeds 10 MB limit."}), 413


@app.route("/", methods=["GET"])
def serve_frontend():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "ok"}), 200


@app.route("/history", methods=["GET"])
def get_history():
    """Returns historical resume evaluations and summary statistics."""
    try:
        limit = min(200, max(1, int(request.args.get("limit", 50))))
    except ValueError:
        limit = 50

    db_path = _get_db_path()
    try:
        with contextlib.closing(sqlite3.connect(db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, resume_name, job_title, keyword_overlap, project_relevance,
                       formatting_score, impact_score, final_pass_probability,
                       final_membership, matched_count, required_count,
                       matched_skills, missing_skills, submission_date
                FROM resume_evaluations
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

            stats_row = conn.execute(
                """
                SELECT COUNT(*) AS total_runs,
                       ROUND(AVG(final_pass_probability), 2) AS avg_probability,
                       ROUND(MAX(final_pass_probability), 2) AS best_probability
                FROM resume_evaluations
                """
            ).fetchone()

        history_items = []
        for r in rows:
            item = dict(r)
            for col in ("matched_skills", "missing_skills"):
                try:
                    item[col] = json.loads(item[col] or "[]")
                except (TypeError, json.JSONDecodeError):
                    item[col] = []
            history_items.append(item)

        return jsonify({
            "status": "success",
            "stats": {
                "total_runs": stats_row["total_runs"] if stats_row else 0,
                "avg_probability": stats_row["avg_probability"] if stats_row and stats_row["avg_probability"] is not None else 0.0,
                "best_probability": stats_row["best_probability"] if stats_row and stats_row["best_probability"] is not None else 0.0,
            },
            "history": history_items,
        }), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/history/<int:eval_id>", methods=["DELETE"])
def delete_history_item(eval_id: int):
    db_path = _get_db_path()
    try:
        with contextlib.closing(sqlite3.connect(db_path)) as conn:
            cursor = conn.execute("DELETE FROM resume_evaluations WHERE id = ?", (eval_id,))
            conn.commit()
            if cursor.rowcount == 0:
                return jsonify({"status": "error", "message": "Evaluation record not found."}), 404
        return jsonify({"status": "success", "deleted_id": eval_id}), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/evaluate", methods=["POST"])
def evaluate_resume():
    temp_path = None
    try:
        if "resume" not in request.files:
            return jsonify({"status": "error", "message": "No resume file uploaded."}), 400

        resume_file = request.files["resume"]
        safe_name = secure_filename(resume_file.filename or "")
        if not safe_name:
            return jsonify({"status": "error", "message": "Uploaded file has an empty filename."}), 400

        ext = os.path.splitext(safe_name)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            return jsonify({
                "status": "error",
                "message": f"Unsupported file format '{ext}'. Please upload a PDF or DOCX file.",
            }), 400

        job_description = request.form.get("job_description", "")
        if not job_description or len(job_description.strip()) < 15:
            return jsonify({
                "status": "error",
                "message": "Please provide a valid job description (at least 15 characters).",
            }), 400

        manual_mode = request.form.get("scoring_mode", "auto").strip().lower() == "manual"
        manual_rel = _parse_optional_score(request.form.get("project_relevance"), "project_relevance") if manual_mode else None
        manual_form = _parse_optional_score(request.form.get("formatting_score"), "formatting_score") if manual_mode else None
        manual_impact = _parse_optional_score(request.form.get("impact_score"), "impact_score") if manual_mode else None

        # Give every request its own temp file so concurrent uploads never stomp on each other.
        with tempfile.NamedTemporaryFile(
            delete=False, dir=app.config["UPLOAD_FOLDER"], prefix="ats_", suffix=ext
        ) as tmp:
            temp_path = tmp.name
        resume_file.save(temp_path)

        raw_resume_text = extract_text_from_file(temp_path, lowercase=False)
        overlap_data = calculateOverlap(raw_resume_text, job_description)
        formatting_data = analyze_formatting(temp_path, raw_resume_text)
        relevance_data = analyze_relevance(raw_resume_text, job_description)
        impact_data = analyze_bullet_impact(raw_resume_text)

        keyword_overlap = overlap_data["overlap_percent"]
        relevance_score = manual_rel if manual_rel is not None else relevance_data["project_relevance"]
        formatting_score = manual_form if manual_form is not None else formatting_data["formatting_score"]
        impact_score = manual_impact if manual_impact is not None else impact_data["impact_score"]

        fuzzy_result = evaluate_fuzzy_ats(
            kw_val=keyword_overlap,
            rel_val=relevance_score,
            form_val=formatting_score,
            impact_val=impact_score,
        )

        final_probability = fuzzy_result["pass_probability"]
        final_membership = fuzzy_result["final_membership"]
        job_title = _infer_job_title(job_description, request.form.get("job_title"))

        eval_id = ToDatabase(
            keyword=keyword_overlap,
            relevance=relevance_score,
            formatting=formatting_score,
            final_score=final_probability,
            impact=impact_score,
            resume_name=safe_name,
            job_title=job_title,
            final_membership=final_membership,
            matched_count=overlap_data["matching_skills_count"],
            required_count=overlap_data["required_skills_count"],
            matched_skills=overlap_data["matched_skills"],
            missing_skills=overlap_data["missing_skills"],
        )

        preview_limit = 6000
        preview_text = raw_resume_text.strip()
        is_truncated = len(preview_text) > preview_limit
        if is_truncated:
            preview_text = preview_text[:preview_limit] + "\n\n... [Preview truncated]"

        return jsonify({
            "status": "success",
            "evaluation_id": eval_id,
            "resume_name": safe_name,
            "job_title": job_title,
            "scoring_mode": "manual" if manual_mode else "auto",
            # Legacy & core metrics
            "required_skills_count": overlap_data["required_skills_count"],
            "total_resume_skills_count": overlap_data["total_resume_skills_count"],
            "matching_skills_count": overlap_data["matching_skills_count"],
            "keyword_overlap_calculated": round(keyword_overlap, 2),
            "keyword_overlap_raw": keyword_overlap,
            "raw_overlap_percent": overlap_data["raw_overlap_percent"],
            "pass_probability": final_probability,
            "final_membership": final_membership,
            # Skill lists
            "matched_skills": overlap_data["matched_skills"],
            "missing_skills": overlap_data["missing_skills"],
            "missing_required_skills": overlap_data["missing_required_skills"],
            "missing_preferred_skills": overlap_data["missing_preferred_skills"],
            # Automated component scores & diagnostics
            "scores": {
                "keyword_overlap": round(keyword_overlap, 2),
                "project_relevance": round(relevance_score, 2),
                "formatting_score": round(formatting_score, 2),
                "impact_score": round(impact_score, 2),
            },
            "formatting_diagnostics": formatting_data["diagnostics"],
            "layout_metrics": formatting_data["layout_metrics"],
            "relevance_breakdown": relevance_data["relevance_breakdown"],
            "impact_analysis": impact_data,
            # Explainable Fuzzy Logic (XAI)
            "fuzzy_xai": {
                "membership_degrees": fuzzy_result["membership_degrees"],
                "input_memberships": fuzzy_result["input_memberships"],
                "fired_rules": fuzzy_result["fired_rules"],
                "membership_curves": fuzzy_result["membership_curves"],
            },
            # Raw ATS text preview
            "extracted_text_preview": preview_text,
            "extracted_text_truncated": is_truncated,
        }), 200

    except ValueError as ve:
        return jsonify({"status": "error", "message": str(ve)}), 400
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


if __name__ == "__main__":
    print("Starting Fuzzy ATS Optimizer...")
    print("Server running on http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
