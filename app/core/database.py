"""
Database connection and schema definitions using SQLite.
"""
import sqlite3
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from app.core.config import settings
from app.core.logging_config import logger

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS videos (
    id TEXT PRIMARY KEY,
    filepath TEXT NOT NULL,
    filename TEXT NOT NULL,
    filesize_bytes INTEGER,
    duration_sec REAL,
    nominal_fps REAL,
    observed_fps REAL,
    width INTEGER,
    height INTEGER,
    codec TEXT,
    has_audio INTEGER DEFAULT 0,
    is_corrupted INTEGER DEFAULT 0,
    parent_video_id TEXT,
    transformation_type TEXT,
    transformation_params TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS signal_features (
    video_id TEXT PRIMARY KEY,
    features_json TEXT NOT NULL,
    computed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(video_id) REFERENCES videos(id)
);

CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL,
    description TEXT,
    evidence_requirements_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS inferences (
    id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    model_provider TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prompt TEXT NOT NULL,
    response_text TEXT,
    ground_truth TEXT,
    is_correct INTEGER,
    latency_ms REAL,
    token_usage_json TEXT,
    cost_usd REAL,
    raw_confidence REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(video_id) REFERENCES videos(id)
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    job_type TEXT NOT NULL,
    status TEXT NOT NULL,
    progress REAL DEFAULT 0.0,
    parameters_json TEXT,
    result_json TEXT,
    error_message TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS reports (
    id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    task_id TEXT,
    report_json TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

_DB_INITIALIZED = False

def get_db_connection() -> sqlite3.Connection:
    global _DB_INITIALIZED
    conn = sqlite3.connect(str(settings.DATABASE_PATH))
    conn.row_factory = sqlite3.Row
    if not _DB_INITIALIZED:
        with conn:
            conn.executescript(SCHEMA_SQL)
        _DB_INITIALIZED = True
    return conn

def init_db():
    conn = get_db_connection()
    try:
        with conn:
            conn.executescript(SCHEMA_SQL)
        logger.info(f"Database initialized at {settings.DATABASE_PATH}")
    finally:
        conn.close()

if __name__ == "__main__":
    init_db()
