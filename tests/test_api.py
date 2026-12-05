import io
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend", "database")))

from app import app
from setup_db import initialize_database
from test_nlp_pipeline import _create_sample_docx


def _create_sample_pdf(path: str, lines: list[str]) -> None:
    """Writes a minimal valid single-page PDF with selectable Helvetica text."""
    text_ops = ["BT", "/F1 11 Tf", "50 750 Td", "14 TL"]
    for idx, line in enumerate(lines):
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx == 0:
            text_ops.append(f"({escaped}) Tj")
        else:
            text_ops.append(f"T* ({escaped}) Tj")
    text_ops.append("ET")
    stream_bytes = "\n".join(text_ops).encode("latin-1", errors="replace")

    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        b"4 0 obj\n<< /Length " + str(len(stream_bytes)).encode() + b" >>\nstream\n" + stream_bytes + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    buf.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode())
    with open(path, "wb") as f:
        f.write(buf)


class TestFlaskAPI(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test_history.sqlite")
        initialize_database(self.db_path)
        app.config["DB_PATH"] = self.db_path
        app.config["TESTING"] = True
        self.client = app.test_client()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_health_and_frontend(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["status"], "ok")

        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn(b"Fuzzy ATS Resume Optimizer", home.data)
        home.close()

    def test_evaluate_validation_errors(self):
        # Missing resume
        r1 = self.client.post("/evaluate", data={"job_description": "Python FastAPI Docker AWS engineer role"})
        self.assertEqual(r1.status_code, 400)

        # Unsupported extension
        r2 = self.client.post(
            "/evaluate",
            data={
                "resume": (io.BytesIO(b"hello"), "resume.txt"),
                "job_description": "Python FastAPI Docker AWS engineer role",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r2.status_code, 400)

        # Short job description
        docx_path = os.path.join(self.tmpdir.name, "test.docx")
        _create_sample_docx(docx_path, ["Python Developer"])
        with open(docx_path, "rb") as f:
            r3 = self.client.post(
                "/evaluate",
                data={"resume": (f, "test.docx"), "job_description": "short"},
                content_type="multipart/form-data",
            )
        self.assertEqual(r3.status_code, 400)

    def test_evaluate_auto_and_history_lifecycle(self):
        docx_path = os.path.join(self.tmpdir.name, "candidate.docx")
        _create_sample_docx(
            docx_path,
            [
                "Jane Doe | jane@example.com | 555-123-4567",
                "SKILLS",
                "Python, Flask, PostgreSQL, Docker, AWS, Git",
                "EXPERIENCE",
                "- Built Flask REST APIs reducing latency by 40% for 50k users.",
                "- Automated Docker deployments on AWS cutting release times by 50%.",
                "EDUCATION",
                "B.S. Computer Science",
            ],
        )

        with open(docx_path, "rb") as f:
            res = self.client.post(
                "/evaluate",
                data={
                    "resume": (f, "candidate.docx"),
                    "job_title": "Python Backend Engineer",
                    "job_description": "Seeking a Python Backend Engineer with Flask, PostgreSQL, Docker, Kubernetes, and AWS.",
                    "scoring_mode": "auto",
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["status"], "success")
        self.assertIn("python", payload["matched_skills"])
        self.assertIn("kubernetes", payload["missing_skills"])
        self.assertIn("fuzzy_xai", payload)
        self.assertIn("formatting_diagnostics", payload)
        self.assertIn("impact_analysis", payload)
        self.assertIn("Jane Doe", payload["extracted_text_preview"])

        # Verify history GET and DELETE
        hist_res = self.client.get("/history")
        self.assertEqual(hist_res.status_code, 200)
        hist_json = hist_res.get_json()
        self.assertEqual(hist_json["stats"]["total_runs"], 1)
        eval_id = hist_json["history"][0]["id"]

        del_res = self.client.delete(f"/history/{eval_id}")
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(self.client.get("/history").get_json()["stats"]["total_runs"], 0)

    def test_evaluate_pdf_and_manual_override(self):
        pdf_path = os.path.join(self.tmpdir.name, "resume.pdf")
        _create_sample_pdf(
            pdf_path,
            [
                "Alex Rivera | alex@example.com | 555-987-6543",
                "SKILLS",
                "Python, FastAPI, Docker, Kubernetes, PostgreSQL, AWS",
                "EXPERIENCE",
                "- Built FastAPI services handling 10k requests per minute with 99.9% uptime.",
                "EDUCATION",
                "B.S. Computer Science",
            ],
        )
        with open(pdf_path, "rb") as f:
            res = self.client.post(
                "/evaluate",
                data={
                    "resume": (f, "resume.pdf"),
                    "job_description": "Need Python, FastAPI, Docker, Kubernetes, PostgreSQL, AWS engineer.",
                    "scoring_mode": "manual",
                    "project_relevance": "9.0",
                    "formatting_score": "9.5",
                    "impact_score": "8.5",
                },
                content_type="multipart/form-data",
            )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["scoring_mode"], "manual")
        self.assertEqual(payload["scores"]["project_relevance"], 9.0)
        self.assertEqual(payload["scores"]["formatting_score"], 9.5)
        self.assertEqual(payload["scores"]["impact_score"], 8.5)
        self.assertEqual(payload["layout_metrics"]["file_type"], "pdf")
        self.assertIn("Alex Rivera", payload["extracted_text_preview"])

        # Out-of-range manual score returns 400
        with open(pdf_path, "rb") as f:
            bad = self.client.post(
                "/evaluate",
                data={
                    "resume": (f, "resume.pdf"),
                    "job_description": "Need Python, FastAPI, Docker, Kubernetes, PostgreSQL, AWS engineer.",
                    "scoring_mode": "manual",
                    "project_relevance": "15.0",
                },
                content_type="multipart/form-data",
            )
        self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
