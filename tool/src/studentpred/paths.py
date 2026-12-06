"""Filesystem layout. Everything is relative to the Model/ folder unless STUDENTPRED_HOME is set."""

from __future__ import annotations

import os
from pathlib import Path

MODEL_ROOT = Path(os.environ.get("STUDENTPRED_HOME", Path(__file__).resolve().parents[2]))

CONFIG_DIR = MODEL_ROOT / "config"
DATA_DIR = MODEL_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FIXTURE_DIR = DATA_DIR / "fixtures"
ARTIFACT_DIR = MODEL_ROOT / "artifacts"
UI_DIR = MODEL_ROOT / "ui"
DOCS_DIR = MODEL_ROOT / "docs"

SETTINGS_FILE = CONFIG_DIR / "settings.json"
SETTINGS_EXAMPLE_FILE = CONFIG_DIR / "settings.example.json"
AUDIT_LOG_FILE = CONFIG_DIR / "audit_log.jsonl"


def ensure_dirs() -> None:
    for d in (CONFIG_DIR, RAW_DIR, PROCESSED_DIR, FIXTURE_DIR, ARTIFACT_DIR):
        d.mkdir(parents=True, exist_ok=True)
