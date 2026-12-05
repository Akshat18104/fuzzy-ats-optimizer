import csv
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from analyzers import analyze_bullet_impact, analyze_formatting, analyze_relevance, segment_resume_sections
from fuzzy_eng import evaluate_fuzzy_ats
from nlp_pipeline import calculateOverlap
from test_nlp_pipeline import _create_sample_docx


class TestAnalyzers(unittest.TestCase):
    def test_section_segmentation(self):
        resume = (
            "Jane Doe\njane@example.com\n"
            "SUMMARY\nBackend developer\n"
            "EXPERIENCE\n- Built APIs\n"
            "SKILLS\nPython, SQL\n"
            "EDUCATION\nB.S. CS"
        )
        sections = segment_resume_sections(resume)
        self.assertIn("summary", sections)
        self.assertIn("experience", sections)
        self.assertIn("skills", sections)
        self.assertIn("education", sections)

    def test_semantic_relevance_distinguishes_match_vs_mismatch(self):
        jd = "Looking for a Python Backend Engineer skilled in FastAPI, PostgreSQL, Docker, and REST APIs."
        good_resume = (
            "EXPERIENCE\n"
            "- Engineered REST APIs in Python using FastAPI and PostgreSQL deployed via Docker.\n"
            "PROJECTS\n"
            "- Built high-throughput backend microservices in Python."
        )
        bad_resume = (
            "EXPERIENCE\n"
            "- Managed retail store inventory, cashier schedules, and seasonal window displays."
        )
        good_rel = analyze_relevance(good_resume, jd)["project_relevance"]
        bad_rel = analyze_relevance(bad_resume, jd)["project_relevance"]
        self.assertGreater(good_rel, bad_rel + 2.5)

    def test_bullet_impact_linter(self):
        strong_resume = (
            "EXPERIENCE\n"
            "- Architected Python microservices reducing API latency by 45% for 200k users.\n"
            "- Automated CI/CD pipelines saving 12 hours per week across 8 engineers."
        )
        weak_resume = (
            "EXPERIENCE\n"
            "- Responsible for writing code for the backend service.\n"
            "- Worked on database queries and helped with testing."
        )
        strong_imp = analyze_bullet_impact(strong_resume)
        weak_imp = analyze_bullet_impact(weak_resume)
        self.assertGreater(strong_imp["impact_score"], weak_imp["impact_score"] + 2.0)
        self.assertEqual(strong_imp["quantified_bullets"], 2)
        self.assertGreaterEqual(weak_imp["weak_bullets_count"], 2)

    def test_formatting_analyzer_docx(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            docx_path = os.path.join(tmpdir, "clean.docx")
            lines = [
                "Jane Doe",
                "jane@example.com | (555) 123-4567",
                "EXPERIENCE",
                "- Built scalable backend systems in Python and PostgreSQL serving thousands of users daily.",
                "EDUCATION",
                "B.S. in Computer Science",
                "SKILLS",
                "Python, Flask, PostgreSQL, Docker, Kubernetes, AWS, Git, Linux, Redis, Pytest",
            ] * 5
            _create_sample_docx(docx_path, lines)
            raw = "\n".join(lines)
            fmt = analyze_formatting(docx_path, raw)
            self.assertGreaterEqual(fmt["formatting_score"], 8.5)
            self.assertEqual(fmt["layout_metrics"]["table_count"], 0)

    def test_mock_resumes_csv_benchmark(self):
        csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "mock_resumes.csv"))
        self.assertTrue(os.path.exists(csv_path))
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertGreaterEqual(len(rows), 5)

        scores = {}
        for row in rows:
            ov = calculateOverlap(row["resume_text"], row["job_description"])
            rel = analyze_relevance(row["resume_text"], row["job_description"])
            imp = analyze_bullet_impact(row["resume_text"])
            fuz = evaluate_fuzzy_ats(
                ov["overlap_percent"],
                rel["project_relevance"],
                float(row["formatting_score"]),
                imp["impact_score"],
            )
            scores[int(row["case_id"])] = fuz["pass_probability"]

        # Case 1 (strong match) must clearly outperform Case 5 (mismatched domain)
        self.assertGreater(scores[1], 75.0)
        self.assertLess(scores[5], 30.0)
        self.assertGreater(scores[1], scores[4])


if __name__ == "__main__":
    unittest.main()
