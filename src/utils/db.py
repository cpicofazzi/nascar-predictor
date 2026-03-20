"""
Database utilities module for the NASCAR Predictor.

Contains functions responsible for acquiring connections to the local SQLite 
database as well as initializing the underlying DB schemas used to track 
races, results, and various telemetry. 
"""

import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path(__file__).parent.parent.parent / "data" / "nascar.db"

def get_connection():
    """
    Returns a connection to the local SQLite database.
    
    The database location is centralized to `data/nascar.db` relative to 
    the project root. If the encompassing directory does not exist, it 
    will automatically be created.
    
    Returns:
        sqlite3.Connection: Active database connection object.
    """
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    return conn

def init_db():
    """
    Initializes the SQLite database schema for the local beta.
    
    Responsible for executing the Data Definition Language (DDL) 
    statements ensuring the existence of `race_results` and `races`
    tables within the `nascar.db`. Handles minor migrations and default 
    column checking via operational error traps (e.g. `make`, `team`).
    """
    conn = get_connection()
    cursor = conn.cursor()
    
    # Example tables to store results and telemetry
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS race_results (
            race_id INTEGER,
            driver_name TEXT,
            finish_position INTEGER,
            start_position INTEGER,
            laps_led INTEGER,
            driver_rating REAL,
            average_running_position REAL,
            crash_involved INTEGER DEFAULT 0,
            make TEXT,
            team TEXT,
            UNIQUE(race_id, driver_name)
        )
    ''')
    
    # Safely alter if table existed before update
    try:
        cursor.execute('ALTER TABLE race_results ADD COLUMN crash_involved INTEGER DEFAULT 0')
    except sqlite3.OperationalError:
        pass # Column already exists
        
    try:
        cursor.execute('ALTER TABLE race_results ADD COLUMN make TEXT')
        cursor.execute('ALTER TABLE race_results ADD COLUMN team TEXT')
    except sqlite3.OperationalError:
        pass # Columns already exist
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS races (
            race_id INTEGER PRIMARY KEY,
            race_name TEXT,
            track_name TEXT,
            track_type TEXT,
            race_date TEXT
        )
    ''')
    
    conn.commit()
    conn.close()

if __name__ == "__main__":
    init_db()
    print("Database initialized.")
