
import sqlite3
from pathlib import Path

# Store the database in the main project folder.
BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "grading_system.db"


def get_connection():
    """Create a connection to the SQLite database."""
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():
    """Create the tables if they do not already exist."""

    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT NOT NULL,
                student_id TEXT NOT NULL,
                started_at TEXT DEFAULT CURRENT_TIMESTAMP,
                finished_at TEXT,
                status TEXT NOT NULL DEFAULT 'in_progress',
                total_possible REAL DEFAULT 0,
                total_awarded REAL DEFAULT 0,
                percentage REAL DEFAULT 0
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS answers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                attempt_id INTEGER NOT NULL,
                question_id TEXT NOT NULL,
                student_answer TEXT NOT NULL,
                ai_score REAL NOT NULL,
                marks REAL NOT NULL,
                awarded_marks REAL NOT NULL,
                FOREIGN KEY (attempt_id)
                    REFERENCES attempts(id)
                    ON DELETE CASCADE,
                UNIQUE (attempt_id, question_id)
            )
        """)

    print("Database initialized successfully!")


if __name__ == "__main__":
    initialize_database()
