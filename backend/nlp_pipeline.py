import os
import re
import zipfile
import xml.etree.ElementTree as ET

import pdfplumber
import spacy
from spacy.matcher import PhraseMatcher

nlp = spacy.load("en_core_web_sm")

# Synonym / alias normalization map -> canonical skill name
SKILL_SYNONYMS = {
    "k8s": "kubernetes",
    "js": "javascript",
    "ecmascript": "javascript",
    "ts": "typescript",
    "py": "python",
    "python3": "python",
    "postgres": "postgresql",
    "psql": "postgresql",
    "mongo": "mongodb",
    "reactjs": "react",
    "react.js": "react",
    "nodejs": "node.js",
    "node": "node.js",
    "nextjs": "next.js",
    "next": "next.js",
    "vuejs": "vue.js",
    "vue": "vue.js",
    "angularjs": "angular",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "tf": "tensorflow",
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "llm": "large language models",
    "llms": "large language models",
    "genai": "generative ai",
    "rag": "retrieval-augmented generation",
    "cicd": "ci/cd",
    "ci cd": "ci/cd",
    "amazon web services": "aws",
    "google cloud": "gcp",
    "google cloud platform": "gcp",
    "microsoft azure": "azure",
    "golang": "go",
    "oop": "object-oriented programming",
    "tdd": "test-driven development",
    "rest": "rest api",
    "restful": "rest api",
    "restful api": "rest api",
    "restful apis": "rest api",
    "rest apis": "rest api",
    "powerbi": "power bi",
    "ms excel": "excel",
    "ms sql": "sql server",
    "mssql": "sql server",
    "html5": "html",
    "css3": "css",
    "tailwindcss": "tailwind css",
    "tailwind": "tailwind css",
    "git hub": "github",
    "gitlab ci": "gitlab",
    "gh actions": "github actions",
    "docker compose": "docker",
    "apache spark": "spark",
    "pyspark": "spark",
    "fast api": "fastapi",
    "spring": "spring boot",
    "dotnet": ".net",
    "asp.net": ".net",
    "cpp": "c++",
    "csharp": "c#",
    "unit test": "unit testing",
    "unit tests": "unit testing",
    "automated testing": "test automation",
    "data visualization": "data visualization",
    "project management": "project management",
    "product management": "product management",
    "agile methodology": "agile",
    "scrum master": "scrum",
    "cross functional": "cross-functional collaboration",
    "cross-functional": "cross-functional collaboration",
    "communication skills": "communication",
    "problem-solving": "problem solving",
}

# Curated technical and professional skills for multi-word & symbol matching
KNOWN_SKILLS = {
    # Languages
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust", "ruby", "php",
    "swift", "kotlin", "scala", "r", "sql", "nosql", "bash", "shell scripting", "powershell",
    "html", "css", "sass", "matlab",
    # Web & Frameworks
    "react", "angular", "vue.js", "next.js", "node.js", "express", "flask", "django", "fastapi",
    "spring boot", ".net", "ruby on rails", "laravel", "svelte", "tailwind css", "bootstrap",
    "graphql", "rest api", "websockets", "grpc", "microservices",
    # Data, AI & ML
    "machine learning", "deep learning", "natural language processing", "computer vision",
    "large language models", "generative ai", "retrieval-augmented generation", "prompt engineering",
    "scikit-learn", "scikit-fuzzy", "fuzzy logic", "pytorch", "tensorflow", "keras", "xgboost",
    "pandas", "numpy", "scipy", "spacy", "nltk", "huggingface", "langchain", "opencv",
    "data analysis", "data science", "data engineering", "data visualization", "etl",
    "feature engineering", "statistical modeling", "a/b testing", "recommendation systems",
    "tableau", "power bi", "looker", "excel", "spark", "hadoop", "kafka", "airflow",
    # Databases
    "postgresql", "mysql", "sqlite", "mongodb", "redis", "elasticsearch", "dynamodb",
    "snowflake", "bigquery", "redshift", "sql server", "oracle", "cassandra", "pinecone",
    # Cloud, DevOps & Infra
    "aws", "gcp", "azure", "docker", "kubernetes", "terraform", "ansible", "jenkins",
    "github actions", "gitlab", "ci/cd", "linux", "nginx", "apache", "serverless",
    "prometheus", "grafana", "datadog", "git", "github", "bitbucket",
    # Testing, Security & Practices
    "pytest", "unittest", "jest", "cypress", "playwright", "selenium", "unit testing",
    "integration testing", "test automation", "test-driven development",
    "object-oriented programming", "system design", "distributed systems", "api design",
    "oauth", "jwt", "cybersecurity", "owasp", "performance optimization",
    # Soft & Management Skills
    "agile", "scrum", "kanban", "jira", "confluence", "figma",
    "project management", "product management", "technical writing", "leadership",
    "mentoring", "cross-functional collaboration", "stakeholder management",
    "problem solving", "communication", "critical thinking", "time management",
}

# Generic boilerplate nouns in JDs/resumes that shouldn't dilute keyword overlap
GENERIC_STOP_NOUNS = {
    "year", "years", "month", "months", "day", "days", "week", "weeks", "time",
    "experience", "experiences", "team", "teams", "company", "companies", "organization",
    "candidate", "candidates", "applicant", "applicants", "role", "roles", "position",
    "positions", "job", "jobs", "work", "works", "worker", "duty", "duties",
    "responsibility", "responsibilities", "requirement", "requirements", "qualification",
    "qualifications", "ability", "abilities", "skill", "skills", "knowledge",
    "degree", "bachelor", "master", "phd", "diploma", "university", "college", "school",
    "description", "summary", "profile", "objective", "resume", "curriculum", "vitae",
    "environment", "culture", "mission", "vision", "value", "values", "opportunity",
    "opportunities", "salary", "compensation", "benefit", "benefits", "bonus",
    "location", "office", "remote", "hybrid", "onsite", "travel", "hour", "hours",
    "level", "levels", "seniority", "junior", "mid", "senior", "lead", "staff",
    "solution", "solutions", "project", "projects", "product", "products",
    "service", "services", "system", "systems", "platform", "platforms", "tool", "tools",
    "technology", "technologies", "tech", "stack", "framework", "frameworks",
    "language", "languages", "area", "areas", "field", "fields", "industry", "domain",
    "business", "client", "clients", "customer", "customers", "user", "users",
    "member", "members", "people", "person", "individual", "stakeholder", "partner",
    "process", "processes", "practice", "practices", "standard", "standards",
    "method", "methods", "methodology", "approach", "technique", "techniques",
    "result", "results", "outcome", "outcomes", "impact", "goal", "goals",
    "task", "tasks", "issue", "issues", "problem", "problems", "challenge", "challenges",
    "detail", "details", "thing", "things", "way", "ways", "part", "parts",
    "end", "hand", "order", "number", "percent", "percentage", "rate", "etc",
    "plus", "minimum", "preferred", "required", "strong", "excellent", "good",
    "great", "proven", "demonstrated", "solid", "deep", "proficiency", "understanding",
    "background", "track", "record", "passion", "interest", "fit", "growth",
    "email", "phone", "address", "linkedin", "github", "portfolio", "website",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "present", "current",
}

# Build PhraseMatcher once at module load
_SKILL_PHRASE_MATCHER = PhraseMatcher(nlp.vocab, attr="LOWER")
_all_phrase_terms = sorted(set(KNOWN_SKILLS) | set(SKILL_SYNONYMS.keys()))
_SKILL_PHRASE_MATCHER.add(
    "SKILLS",
    [nlp.make_doc(term) for term in _all_phrase_terms if " " in term or "." in term or "-" in term or "/" in term],
)

# Regex patterns for symbol-heavy skills that tokenizers often split (e.g. c++, c#, .net, ci/cd)
_SYMBOL_SKILL_PATTERNS = [
    (re.compile(r"(?<![a-z0-9])c\+\+(?![a-z0-9])", re.IGNORECASE), "c++"),
    (re.compile(r"(?<![a-z0-9])c#(?![a-z0-9])", re.IGNORECASE), "c#"),
    (re.compile(r"(?<![a-z0-9])\.net(?![a-z0-9])", re.IGNORECASE), ".net"),
    (re.compile(r"(?<![a-z0-9])ci\s*/\s*cd(?![a-z0-9])", re.IGNORECASE), "ci/cd"),
    (re.compile(r"(?<![a-z0-9])a/b\s+testing(?![a-z0-9])", re.IGNORECASE), "a/b testing"),
    (re.compile(r"(?<![a-z0-9])node\.?js(?![a-z0-9])", re.IGNORECASE), "node.js"),
    (re.compile(r"(?<![a-z0-9])next\.?js(?![a-z0-9])", re.IGNORECASE), "next.js"),
    (re.compile(r"(?<![a-z0-9])vue\.?js(?![a-z0-9])", re.IGNORECASE), "vue.js"),
    (re.compile(r"(?<![a-z0-9])react\.?js(?![a-z0-9])", re.IGNORECASE), "react"),
]


def normalize_skill(term: str) -> str:
    """Normalizes casing, whitespace, and maps known abbreviations/synonyms."""
    cleaned = re.sub(r"\s+", " ", term.strip().lower())
    cleaned = cleaned.strip(".,;:()[]{}\"'")
    return SKILL_SYNONYMS.get(cleaned, cleaned)


def TextFromPDF(pdf_path: str, lowercase: bool = True) -> str:
    """Extracts text from a PDF using pdfplumber."""
    text_parts = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        joined = "\n".join(text_parts)
        return joined.lower() if lowercase else joined
    except Exception as e:
        print(f"Error reading PDF: {e}")
        return ""


def TextFromDOCX(docx_path: str, lowercase: bool = True) -> str:
    """Extracts text from a DOCX file (uses python-docx if installed, else XML fallback)."""
    text_parts = []
    try:
        try:
            import docx  # type: ignore

            document = docx.Document(docx_path)
            for p in document.paragraphs:
                if p.text.strip():
                    text_parts.append(p.text.strip())
            for table in document.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        text_parts.append(row_text)
        except ImportError:
            with zipfile.ZipFile(docx_path) as zf:
                if "word/document.xml" not in zf.namelist():
                    return ""
                xml_content = zf.read("word/document.xml")
            root = ET.fromstring(xml_content)
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            for para in root.findall(".//w:p", ns):
                runs = [t.text for t in para.findall(".//w:t", ns) if t.text]
                line = "".join(runs).strip()
                if line:
                    text_parts.append(line)

        joined = "\n".join(text_parts)
        return joined.lower() if lowercase else joined
    except Exception as e:
        print(f"Error reading DOCX: {e}")
        return ""


def extract_text_from_file(file_path: str, lowercase: bool = False) -> str:
    """Dispatches text extraction for .pdf and .docx files."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".docx":
        return TextFromDOCX(file_path, lowercase=lowercase)
    return TextFromPDF(file_path, lowercase=lowercase)


def Preprocess(text: str) -> set[str]:
    """
    Pull canonical skills and meaningful domain keywords out of raw text.

    Pure noun filtering misses things like 'C++', 'CI/CD', or 'machine learning', while
    naive word matching lets boilerplate JD words ('team', 'years', 'candidate') tank
    overlap scores. We layer regex symbol rules, PhraseMatcher, synonym mapping, and
    filtered noun lemmas to keep the extracted set clean.
    """
    if not text or not text.strip():
        return set()

    keywords: set[str] = set()

    # Catch symbol-heavy skills before spaCy splits punctuation apart.
    for pattern, canonical in _SYMBOL_SKILL_PATTERNS:
        if pattern.search(text):
            keywords.add(canonical)

    doc = nlp(text)

    # Match multi-word and hyphenated skills intact.
    for _, start, end in _SKILL_PHRASE_MATCHER(doc):
        canonical = normalize_skill(doc[start:end].text)
        if canonical and canonical not in GENERIC_STOP_NOUNS:
            keywords.add(canonical)

    # Pick up single-word whitelisted skills and remaining domain nouns.
    for token in doc:
        if token.is_stop or token.is_punct or token.is_space:
            continue

        raw_lower = token.text.strip().lower()
        canonical_raw = normalize_skill(raw_lower)
        canonical_lemma = normalize_skill(token.lemma_.lower())

        # Whitelist known skills even when spaCy tags them as verbs/adjectives (e.g. 'testing').
        if canonical_raw in KNOWN_SKILLS:
            keywords.add(canonical_raw)
            continue
        if canonical_lemma in KNOWN_SKILLS:
            keywords.add(canonical_lemma)
            continue

        # Fall back to meaningful domain nouns while skipping generic HR filler.
        if token.pos_ in {"NOUN", "PROPN"}:
            candidate = canonical_lemma if len(canonical_lemma) >= 2 else canonical_raw
            if (
                len(candidate) >= 2
                and any(ch.isalpha() for ch in candidate)
                and candidate not in GENERIC_STOP_NOUNS
                and not candidate.isdigit()
            ):
                keywords.add(candidate)

    return keywords


def split_jd_requirements(job_description: str) -> tuple[str, str]:
    """
    Splits a job description into (required_text, preferred_text) when explicit
    'preferred / nice to have / bonus' headings appear.
    """
    if not job_description:
        return "", ""

    marker = re.search(
        r"(?:^|\n)\s*(?:preferred|nice[\s-]+to[\s-]+have|bonus(?:\s+skills)?|optional|plus)\b[^\n]*:?",
        job_description,
        flags=re.IGNORECASE,
    )
    if not marker:
        return job_description, ""

    req_part = job_description[: marker.start()]
    pref_part = job_description[marker.start() :]
    return req_part, pref_part


def calculateOverlap(resume_text: str, job_description: str) -> dict:
    """
    Calculates weighted skill/keyword overlap and returns detailed matched & missing lists.
    """
    resume_skills = Preprocess(resume_text)
    req_text, pref_text = split_jd_requirements(job_description)

    req_skills = Preprocess(req_text)
    pref_skills = Preprocess(pref_text) - req_skills
    jd_skills = req_skills | pref_skills

    if len(jd_skills) == 0:
        return {
            "overlap_percent": 0.0,
            "raw_overlap_percent": 0.0,
            "required_skills_count": 0,
            "total_resume_skills_count": len(resume_skills),
            "matching_skills_count": 0,
            "matched_skills": [],
            "missing_skills": [],
            "missing_required_skills": [],
            "missing_preferred_skills": [],
            "resume_skills": sorted(resume_skills),
            "jd_skills": [],
        }

    matched_req = req_skills & resume_skills
    matched_pref = pref_skills & resume_skills
    matched_skills = matched_req | matched_pref

    missing_req = sorted(req_skills - resume_skills)
    missing_pref = sorted(pref_skills - resume_skills)
    # Order missing skills with required skills first
    missing_skills = missing_req + missing_pref

    raw_overlap = (len(matched_skills) / len(jd_skills)) * 100.0

    # Weighted overlap: required = 1.5, preferred = 0.75 when preferred section exists
    if pref_skills:
        total_weight = len(req_skills) * 1.5 + len(pref_skills) * 0.75
        matched_weight = len(matched_req) * 1.5 + len(matched_pref) * 0.75
        weighted_overlap = (matched_weight / total_weight) * 100.0 if total_weight > 0 else raw_overlap
    else:
        weighted_overlap = raw_overlap

    return {
        "overlap_percent": min(100.0, max(0.0, weighted_overlap)),
        "raw_overlap_percent": round(raw_overlap, 2),
        "required_skills_count": len(jd_skills),
        "total_resume_skills_count": len(resume_skills),
        "matching_skills_count": len(matched_skills),
        "matched_skills": sorted(matched_skills),
        "missing_skills": missing_skills,
        "missing_required_skills": missing_req,
        "missing_preferred_skills": missing_pref,
        "resume_skills": sorted(resume_skills),
        "jd_skills": sorted(jd_skills),
    }
