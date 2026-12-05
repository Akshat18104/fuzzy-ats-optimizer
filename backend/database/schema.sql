CREATE TABLE IF NOT EXISTS resume_evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    resume_name TEXT DEFAULT 'resume.pdf',
    job_title TEXT DEFAULT 'Untitled Role',
    keyword_overlap REAL NOT NULL,
    project_relevance REAL NOT NULL,
    formatting_score REAL NOT NULL,
    impact_score REAL DEFAULT 5.0,
    final_pass_probability REAL NOT NULL,
    final_membership TEXT DEFAULT 'Unknown',
    matched_count INTEGER DEFAULT 0,
    required_count INTEGER DEFAULT 0,
    matched_skills TEXT DEFAULT '[]',
    missing_skills TEXT DEFAULT '[]',
    submission_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
