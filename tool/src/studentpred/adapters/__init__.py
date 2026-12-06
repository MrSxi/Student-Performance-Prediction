"""Dataset registry. Each adapter maps its source into the normalised schema with an explicit outcome
mapping and declares which targets it supports. Datasets are never mixed: every snapshot and model
artifact carries its dataset_id, and the prediction service refuses mismatched inputs."""

from __future__ import annotations

from pathlib import Path

from .. import paths
from ..config import Settings
from ..schema import DatasetBundle, validate_bundle

DATASETS = {
    "synthetic": "SYNTHETIC sample institution (generated; not real students)",
    "oulad": "Open University Learning Analytics Dataset (public, CC BY 4.0)",
    "kuleuven": "KU Leuven ALPACAS dataset (public, CC BY 4.0; external check)",
    "sed": "Universiti Malaya Student Engagement Dataset (public, BSD-3; external check with real letter grades and marks)",
    "institutional": "Authorised institutional extract in the normalised CSV schema (e.g. AURAK)",
}


class AuthorizationError(PermissionError):
    pass


CACHE_STAMP = "cache_version.txt"


def cache_is_current(cache_dir: Path, version: str) -> bool:
    """A processed-data cache is reused only if it was written by the same adapter version; otherwise the
    adapter rebuilds it from the raw files (so a changed mapping can never be masked by a stale cache)."""
    stamp = cache_dir / CACHE_STAMP
    return stamp.exists() and stamp.read_text(encoding="utf-8").strip() == version


def write_cache_stamp(cache_dir: Path, version: str) -> None:
    (cache_dir / CACHE_STAMP).write_text(version, encoding="utf-8")


def load_dataset(dataset_id: str, settings: Settings, institutional_dir: Path | None = None,
                 synthetic_kwargs: dict | None = None) -> DatasetBundle:
    if dataset_id == "synthetic":
        from . import synthetic
        bundle = synthetic.build(settings, **(synthetic_kwargs or {}))
    elif dataset_id == "oulad":
        from . import oulad
        bundle = oulad.build()
    elif dataset_id == "kuleuven":
        from . import kuleuven
        bundle = kuleuven.build()
    elif dataset_id == "sed":
        from . import sed
        bundle = sed.build()
    elif dataset_id == "institutional":
        if not settings.institutional_ready:
            raise AuthorizationError(
                "Institutional data are disabled: record the ethics/data-use approval (authorized, approval_reference, "
                "approved_by) in settings before loading institutional records.")
        from . import normalized_csv
        bundle = normalized_csv.load(institutional_dir or (paths.RAW_DIR / "institutional"), settings)
    else:
        raise ValueError(f"unknown dataset '{dataset_id}'. Known: {', '.join(DATASETS)}")
    letters = settings.grading_scale.letters_low_to_high if bundle.outcome_scale.kind == "true" else None
    return validate_bundle(bundle, letters)
