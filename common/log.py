"""Runtime logger for the agent and evaluator.

Writes to code/logs/run.log, NOT to the repo-root log.txt: log.txt is the
development transcript and has a fixed per-turn format (see AGENTS.md), so
program output must not be mixed into it. Timestamps are in IST because the
deadline is in IST. Override the path with ORCH_RUN_LOG (the tests do).
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent.parent      # .../code
REPO_ROOT = CODE_ROOT.parent                             # repository root
RUN_LOG = Path(os.environ.get("ORCH_RUN_LOG", CODE_ROOT / "logs" / "run.log"))
IST = timezone(timedelta(hours=5, minutes=30))


class _ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):  # noqa: N802 (logging API name)
        return datetime.fromtimestamp(record.created, IST).strftime("%Y-%m-%d %H:%M:%S IST")


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
        logger.setLevel(logging.INFO)
        fmt = _ISTFormatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        fh = logging.FileHandler(RUN_LOG, encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
        logger.propagate = False
    return logger
