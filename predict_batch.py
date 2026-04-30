"""
predict_batch.py
----------------
Batch prediction script — the core of the pipeline.

What it does on every run:
  1. Connect to the SQLite database.
  2. Fetch all unprocessed rows from input_data (processed = 0).
  3. Load the trained model from disk.
  4. Run inference and collect predictions.
  5. Write each prediction into the predictions table.
  6. Mark the source rows as processed (processed = 1).

Designed to be idempotent: running it twice will NOT duplicate results
because rows are marked processed after the first run.
"""

import sqlite3
import logging
from datetime import datetime, timezone

import joblib
import pandas as pd

DB_PATH    = "pipeline.db"
MODEL_PATH = "model.pkl"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [PREDICT] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

def fetch_pending(conn: sqlite3.Connection) -> pd.DataFrame:
    """Return all rows from input_data that have not been processed yet."""
    df = pd.read_sql_query(
        "SELECT * FROM input_data WHERE processed = 0",
        conn,
    )
    return df


def write_predictions(
    conn: sqlite3.Connection,
    input_ids: list[int],
    predictions: list[int],
    timestamp: str,
) -> None:
    """Insert prediction rows into the predictions table."""
    rows = [
        (input_id, int(pred), timestamp)
        for input_id, pred in zip(input_ids, predictions)
    ]
    conn.executemany(
        "INSERT INTO predictions (input_id, prediction, prediction_timestamp) "
        "VALUES (?, ?, ?)",
        rows,
    )
    conn.commit()


def mark_processed(conn: sqlite3.Connection, input_ids: list[int]) -> None:
    """Set processed = 1 for rows that have been scored."""
    placeholders = ",".join("?" * len(input_ids))
    conn.execute(
        f"UPDATE input_data SET processed = 1 WHERE id IN ({placeholders})",
        input_ids,
    )
    conn.commit()

def run_batch() -> None:
    log.info("=== Batch prediction run started ===")

    conn = sqlite3.connect(DB_PATH)

    try:

        df = fetch_pending(conn)

        if df.empty:
            log.info("No pending rows found. Nothing to do.")
            return

        log.info(f"Fetched {len(df)} pending row(s).")

        model = joblib.load(MODEL_PATH)
        log.info(f"Model loaded from '{MODEL_PATH}'.")

        feature_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
        X = df[feature_cols].values
        preds = model.predict(X).tolist()

        timestamp = datetime.now(timezone.utc).isoformat()
        write_predictions(conn, df["id"].tolist(), preds, timestamp)
        log.info(f"Wrote {len(preds)} prediction(s) to 'predictions' table.")

        mark_processed(conn, df["id"].tolist())
        log.info("Marked source rows as processed.")

    finally:
        conn.close()

    log.info("=== Batch prediction run finished ===\n")


if __name__ == "__main__":
    run_batch()