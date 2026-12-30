
import sqlite3
import os

# Use the database file from the project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_NAME = os.path.join(BASE_DIR, "docushield.db")


def get_db_connection():

    print("DATABASE LOCATION:", DATABASE_NAME)

    conn = sqlite3.connect(DATABASE_NAME)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def create_tables():

    conn = get_db_connection()
    cursor = conn.cursor()

    # USERS TABLE
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # DOCUMENTS TABLE
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        filename TEXT NOT NULL,
        file_path TEXT NOT NULL,
        upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id)
    )
    """)

    # SCAN RESULTS TABLE
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS scan_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id INTEGER NOT NULL,
        classification TEXT,
        confidence REAL,
        tampering_detected INTEGER,
        scan_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (document_id) REFERENCES documents(id)
    )
    """)

    # REPORTS TABLE
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id INTEGER NOT NULL,
        report_path TEXT NOT NULL,
        generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (document_id) REFERENCES documents(id)
    )
    """)

    # SAFELY ADD MISSING REPORT COLUMNS
    columns = [
        row["name"]
        for row in cursor.execute(
            "PRAGMA table_info(reports)"
        ).fetchall()
    ]

    if "user_id" not in columns:
        cursor.execute("""
            ALTER TABLE reports
            ADD COLUMN user_id INTEGER REFERENCES users(id)
        """)

    if "report_type" not in columns:
        cursor.execute("""
            ALTER TABLE reports
            ADD COLUMN report_type TEXT DEFAULT 'scan'
        """)

    conn.commit()
    conn.close()

    print("DocuShield database initialized successfully!")
    print("All tables and report columns verified!")


if __name__ == "__main__":
    create_tables()
