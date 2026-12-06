"""Advisor review of the suggested actions (Actions to help student).

An advisor accepts or rejects each suggested action (or all at once), and can add actions of their own. Reviews are
stored per student, term, course enrolment and check-in week, on this computer only:

* ``reviews_<dataset>.json``: the current review of every student-course-week (rewritten atomically on each save);
* ``reviews_<dataset>.log.jsonl``: an append-only history of every save (who, when, what), for accountability.

The suggested actions are produced by fixed rules (advice.py). The advisor's decision is what counts: the PDF report uses
the reviewed list once a review exists.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

STATUSES = ("accepted", "rejected", "pending")
MAX_MANUAL = 10
_LOCK = threading.Lock()


def action_key(title: str) -> str:
    """Stable id of a suggested action (its title, slugged)."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60]


def review_id(enrollment_id: str, checkpoint: int) -> str:
    return f"{enrollment_id}|{int(checkpoint)}"


class ReviewStore:
    def __init__(self, folder: Path, dataset_id: str):
        self.folder = Path(folder)
        safe = re.sub(r"[^A-Za-z0-9_-]+", "-", dataset_id)
        self.file = self.folder / f"reviews_{safe}.json"
        self.log = self.folder / f"reviews_{safe}.log.jsonl"

    def _load(self) -> dict[str, Any]:
        if not self.file.exists():
            return {}
        try:
            return json.loads(self.file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def get(self, student_id: str, term_id: str) -> dict[str, dict]:
        """All reviews of one student in one term, keyed by 'enrollment_id|checkpoint'."""
        return dict(self._load().get(f"{student_id}|{term_id}", {}))

    def save(self, student_id: str, term_id: str, enrollment_id: str, checkpoint: int, reviewed_by: str,
             decisions: dict[str, str], notes: dict[str, str] | None = None, manual: list[dict] | None = None) -> dict:
        bad = [s for s in decisions.values() if s not in STATUSES]
        if bad:
            raise ValueError(f"status must be one of {STATUSES}")
        manual = list(manual or [])
        if len(manual) > MAX_MANUAL:
            raise ValueError(f"at most {MAX_MANUAL} added actions per check-in")
        now = datetime.now(UTC).isoformat(timespec="seconds")
        review = {
            "enrollment_id": str(enrollment_id), "checkpoint": int(checkpoint), "reviewed_by": reviewed_by.strip(), "reviewed_at": now,
            "decisions": {k: {"status": s, "note": (notes or {}).get(k, "").strip()} for k, s in decisions.items()},
            "manual": [{"id": m.get("id") or secrets.token_hex(4), "title": m["title"].strip(), "detail": (m.get("detail") or "").strip()}
                       for m in manual if (m.get("title") or "").strip()],
        }
        with _LOCK:
            self.folder.mkdir(parents=True, exist_ok=True)
            data = self._load()
            data.setdefault(f"{student_id}|{term_id}", {})[review_id(enrollment_id, checkpoint)] = review
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            os.replace(tmp, self.file)
            with self.log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"student_id": student_id, "term_id": term_id, **review}) + "\n")
        return review


def apply_review(actions: list[dict], review: dict | None) -> tuple[list[dict], dict | None]:
    """Suggested actions with the advisor's decisions, plus the advisor's own actions.

    Without a review every suggestion is 'pending' (shown as not yet reviewed). With a review, rejected suggestions are
    kept in the list but marked, so the dashboard can show them struck through; the PDF report leaves them out."""
    decisions = (review or {}).get("decisions", {})
    out = []
    for a in actions:
        d = decisions.get(a.get("key") or action_key(a["title"]), {})
        out.append({**a, "status": d.get("status", "pending"), "note": d.get("note", "")})
    for m in (review or {}).get("manual", []):
        out.append({"key": f"manual-{m['id']}", "kind": "manual", "title": m["title"], "detail": m.get("detail", ""),
                    "because": "Added by the advisor.", "status": "accepted", "note": "", "manual": True})
    meta = {"reviewed_by": review["reviewed_by"], "reviewed_at": review["reviewed_at"]} if review else None
    return out, meta
