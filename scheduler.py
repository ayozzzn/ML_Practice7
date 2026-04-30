"""
scheduler.py
------------
Keeps the batch prediction pipeline running on a fixed interval.

Uses the 'schedule' library (pure Python, cross-platform).
As an alternative, a crontab entry is also shown in the comments below.

Usage:
    python scheduler.py            # runs forever, Ctrl-C to stop

Cron alternative (runs every 5 minutes):
    */5 * * * * /usr/bin/python3 /path/to/predict_batch.py >> /path/to/cron.log 2>&1
"""

import time
import logging

import schedule

from predict_batch import run_batch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [SCHEDULER] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

INTERVAL_MINUTES = 5


def job() -> None:
    """Wrapper so any exception in run_batch is logged, not silently swallowed."""
    try:
        run_batch()
    except Exception as exc:
        log.error(f"run_batch() raised an exception: {exc}", exc_info=True)


if __name__ == "__main__":
    log.info(f"Scheduler started — running batch every {INTERVAL_MINUTES} minute(s).")

    job()

    schedule.every(INTERVAL_MINUTES).minutes.do(job)

    while True:
        schedule.run_pending()
        time.sleep(30) 