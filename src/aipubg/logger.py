"""Unified logging for aipubg.

Writes to both console (stdout) and a rotating log file so the user can copy
the log after a session and hand it over for diagnosis.

Log location:
  * Frozen exe / normal run: <exe_dir or CWD>/aipubg.log
  * Override with AIPUBG_LOG env var (absolute path).

Usage:
    from .logger import get_logger, setup_logging
    log = get_logger("pipeline")       # module-level logger
    setup_logging()                    # call once at startup
"""

from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

_LOG_NAME = "aipubg"
_LOG_FILENAME = "aipubg.log"
_MAX_BYTES = 5 * 1024 * 1024   # 5 MB per file
_BACKUP_COUNT = 3               # keep aipubg.log.1 .. .3
_FMT = "%(asctime)s %(levelname)-5s [%(name)s] %(message)s"
_DATE_FMT = "%H:%M:%S"

_configured = False


def _log_dir() -> Path:
    """Determine the directory for log files."""
    env = os.environ.get("AIPUBG_LOG")
    if env:
        p = Path(env)
        return p.parent if p.suffix else p
    # Frozen exe: next to the .exe; otherwise CWD
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path.cwd()


def setup_logging(level: int | str = logging.INFO) -> None:
    """Configure root logger with console + rotating file handler.

    Safe to call multiple times — only the first call takes effect.
    """
    global _configured
    if _configured:
        return
    _configured = True

    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    root = logging.getLogger(_LOG_NAME)
    root.setLevel(level)
    # Prevent propagation to the real root (avoids duplicate output)
    root.propagate = False

    fmt = logging.Formatter(_FMT, datefmt=_DATE_FMT)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    # Rotating file handler
    try:
        log_dir = _log_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / _LOG_FILENAME
        fh = RotatingFileHandler(
            str(log_path), maxBytes=_MAX_BYTES, backupCount=_BACKUP_COUNT,
            encoding="utf-8",
        )
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError:
        # Read-only directory or permission issue — console only is fine
        pass


def get_logger(name: str = "") -> logging.Logger:
    """Get a child logger under the 'aipubg' namespace.

    Usage:  log = get_logger("audio")   ->  aipubg.audio
            log = get_logger()          ->  aipubg
    """
    setup_logging()  # idempotent — ensures handlers exist even if caller forgot
    full = f"{_LOG_NAME}.{name}" if name else _LOG_NAME
    return logging.getLogger(full)


def set_level(level: int | str) -> None:
    """Change log level at runtime (e.g. from GUI debug toggle)."""
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)
    logging.getLogger(_LOG_NAME).setLevel(level)