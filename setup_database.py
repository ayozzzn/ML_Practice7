"""
setup_database.py
-----------------
Creates the SQLite database with two tables:
  - input_data   : holds feature rows waiting to be scored
  - predictions  : holds results written by the prediction script

Run once before anything else:
    python setup_database.py
"""

import sqlite3
import pandas as pd
from sklearn.datasets import load_iris

DB_PATH = "pipeline.db"


def create_tables(conn: sqlite3.Connection) -> None:
    """Create input_data and predictions tables."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS input_data (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            sepal_length     REAL NOT NULL,
            sepal_width      REAL NOT NULL,
            petal_length     REAL NOT NULL,
            petal_width      REAL NOT NULL,
            processed        INTEGER NOT NULL DEFAULT 0   -- 0 = pending, 1 = done
        );

        CREATE TABLE IF NOT EXISTS predictions (
            id                   INTEGER PRIMARY KEY AUTOINCREMENT,
            input_id             INTEGER NOT NULL,
            prediction           INTEGER NOT NULL,        -- predicted class label
            prediction_timestamp TEXT    NOT NULL,        -- ISO-8601 UTC
            FOREIGN KEY (input_id) REFERENCES input_data(id)
        );
        """
    )
    conn.commit()
    print("[DB] Tables created (or already exist).")


def seed_input_data(conn: sqlite3.Connection, n_rows: int = 50) -> None:
    """Load the first n_rows from the Iris dataset into input_data."""
    iris = load_iris(as_frame=True)
    df = iris.frame.iloc[:n_rows, :4].copy()
    df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

    df.to_sql("input_data", conn, if_exists="append", index=False)
    print(f"[DB] Seeded {n_rows} rows into input_data.")


if __name__ == "__main__":
    with sqlite3.connect(DB_PATH) as conn:
        create_tables(conn)
        seed_input_data(conn)
    print(f"[DB] Database ready → {DB_PATH}")