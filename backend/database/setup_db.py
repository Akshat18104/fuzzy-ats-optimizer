import os
import sqlite3

EXPECTED_COLUMNS = {
    "resume_name": "TEXT DEFAULT 'resume.pdf'",
    "job_title": "TEXT DEFAULT 'Untitled Role'",
    "impact_score": "REAL DEFAULT 5.0",
    "final_membership": "TEXT DEFAULT 'Unknown'",
    "matched_count": "INTEGER DEFAULT 0",
    "required_count": "INTEGER DEFAULT 0",
    "matched_skills": "TEXT DEFAULT '[]'",
    "missing_skills": "TEXT DEFAULT '[]'",
}


def migrate_database(connection: sqlite3.Connection) -> None:
    """Safely adds any new columns to an existing resume_evaluations table."""
    cursor = connection.cursor()
    existing_cols = {
        row[1] for row in cursor.execute("PRAGMA table_info(resume_evaluations)").fetchall()
    }
    for col_name, col_def in EXPECTED_COLUMNS.items():
        if col_name not in existing_cols:
            cursor.execute(f"ALTER TABLE resume_evaluations ADD COLUMN {col_name} {col_def}")
    connection.commit()


def initialize_database(db_path: str | None = None) -> str:
    """Creates or migrates the SQLite tracking database and returns its path."""
    current_folder = os.path.dirname(os.path.abspath(__file__))
    if db_path is None:
        db_path = os.path.join(current_folder, "ats_history.sqlite")

    schema_path = os.path.join(current_folder, "schema.sql")
    if not os.path.exists(schema_path):
        raise FileNotFoundError(f"schema.sql not found at {schema_path}")

    with open(schema_path, "r", encoding="utf-8") as file:
        sql_commands = file.read()

    connection = sqlite3.connect(db_path)
    try:
        cursor = connection.cursor()
        cursor.executescript(sql_commands)
        migrate_database(connection)
        connection.commit()
    finally:
        connection.close()

    return db_path


if __name__ == "__main__":
    print("Setting up the ATS Tracking Database...")
    path = initialize_database()
    print(f"Success! Database ready at: {path}")
