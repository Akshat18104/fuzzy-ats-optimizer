import os
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from nlp_pipeline import Preprocess, TextFromDOCX, calculateOverlap, extract_text_from_file


def _create_sample_docx(path: str, paragraphs: list[str]) -> None:
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )
    body_xml = "".join(
        f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs
    )
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body_xml}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", doc_xml)


class TestNLPPipeline(unittest.TestCase):
    def test_synonym_and_multiword_normalization(self):
        text = "Experienced with k8s, js, ml, postgres, ci/cd, C++, and Node.js."
        skills = Preprocess(text)
        for expected in ("kubernetes", "javascript", "machine learning", "postgresql", "ci/cd", "c++", "node.js"):
            self.assertIn(expected, skills)

    def test_generic_stop_nouns_filtered(self):
        text = "Looking for a candidate with 5 years of experience in a fast team company environment."
        skills = Preprocess(text)
        for noise in ("candidate", "year", "years", "experience", "team", "company", "environment"):
            self.assertNotIn(noise, skills)

    def test_required_vs_preferred_weighting_and_lists(self):
        resume = "Skilled in Python, Flask, PostgreSQL, Docker."
        jd = """
        Required:
        Python, Flask, PostgreSQL, Kubernetes
        Preferred:
        Docker, GraphQL
        """
        result = calculateOverlap(resume, jd)
        self.assertIn("python", result["matched_skills"])
        self.assertIn("docker", result["matched_skills"])
        self.assertIn("kubernetes", result["missing_required_skills"])
        self.assertIn("graphql", result["missing_preferred_skills"])
        self.assertEqual(result["missing_skills"][0], "kubernetes")  # required comes before preferred
        self.assertGreater(result["overlap_percent"], 50.0)

    def test_empty_jd_returns_zero(self):
        res = calculateOverlap("Python Flask SQL", "")
        self.assertEqual(res["overlap_percent"], 0.0)
        self.assertEqual(res["required_skills_count"], 0)

    def test_docx_extraction(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            docx_path = os.path.join(tmpdir, "sample.docx")
            _create_sample_docx(docx_path, ["SKILLS", "Python, FastAPI, Docker"])
            extracted = TextFromDOCX(docx_path, lowercase=False)
            self.assertIn("FastAPI", extracted)
            self.assertIn("python", extract_text_from_file(docx_path, lowercase=True))


if __name__ == "__main__":
    unittest.main()
