"""Command line: python -m studentpred <command> ...  (run from the Model/ folder)."""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from . import paths

DOWNLOADS: dict[str, dict[str, Any]] = {
    "oulad": {"url": "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip",
              "file": "oulad.zip", "size": "44.6 MB (about 445 MB unzipped)", "licence": "CC BY 4.0",
              "source": "UCI Machine Learning Repository, dataset 349 (Kuzilek, Hlosta & Zdrahal 2017)"},
    "kuleuven": {"url": "https://zenodo.org/api/records/17087849/files/dataset.zip/content", "file": "dataset.zip",
                 "size": "78.4 MB (about 690 MB unzipped)", "licence": "CC BY 4.0 (dataset)",
                 "source": "Zenodo record 17087849 (Tiukhova et al. 2026)",
                 "extra": {"course_info.json": "https://zenodo.org/api/records/17087849/files/course_info.json/content"}},
    "sed": {"url": "https://raw.githubusercontent.com/shahreeza-kassim/SED/main/Student_grade_detailed.csv",
            "file": "Student_grade_detailed.csv", "size": "4.5 MB grade file + 811 MB activity log (Student_log.csv, Google Drive)",
            "licence": "BSD-3-Clause", "source": "github.com/shahreeza-kassim/SED (Kassim, Azizul & Ahmad Fuaad 2025); log linked from Student_log/README.md",
            "extra": {"README.md": "https://raw.githubusercontent.com/shahreeza-kassim/SED/main/README.md",
                      "LICENSE": "https://raw.githubusercontent.com/shahreeza-kassim/SED/main/LICENSE",
                      "Student_log.csv": "https://drive.usercontent.google.com/download?id=10G7ePCtvdUq9bW_0YwcJrW_qDX5MCTFr&export=download&confirm=t"},
            "unzip": False},
}


def _settings_for(dataset: str):
    from .config import load_settings
    s = load_settings()
    mode = {"synthetic": "sample", "oulad": "public", "kuleuven": "public", "sed": "public", "institutional": "institutional"}[dataset]
    return s.model_copy(update={"mode": mode, "active_dataset": dataset})


def cmd_download(a) -> int:
    info = DOWNLOADS[a.dataset]
    print(f"Source : {info['source']}\nURL    : {info['url']}\nSize   : {info['size']}\nLicence: {info['licence']}")
    if not a.yes:
        ans = input("Download now into data/raw/? [y/N] ").strip().lower()
        if ans != "y":
            print("Cancelled.")
            return 1
    d = paths.RAW_DIR / a.dataset
    d.mkdir(parents=True, exist_ok=True)
    target = d / info["file"]
    urllib.request.urlretrieve(info["url"], target)
    for name, url in info.get("extra", {}).items():
        urllib.request.urlretrieve(url, d / name)
    if info.get("unzip", True):
        with zipfile.ZipFile(target) as zf:
            for m in zf.infolist():
                n = m.filename
                if n.startswith("__MACOSX") or Path(n).name.startswith("._") or n.endswith("/"):
                    continue
                zf.extract(m, d)
    print(f"Saved into {d}. Raw data are not redistributed with this project.")
    return 0


def cmd_prepare(a) -> int:
    from .adapters import load_dataset
    b = load_dataset(a.dataset, _settings_for(a.dataset))
    print(f"{b.dataset_id} ({b.dataset_version}) validated: " + ", ".join(f"{k}={len(v)}" for k, v in b.tables.items()))
    for n in b.notes:
        print(" -", n)
    return 0


def cmd_train(a) -> int:
    from .training import train
    s = _settings_for(a.dataset)
    if a.quick:
        s = s.model_copy(update={"model": s.model.model_copy(update={"tuning": "none", "bootstrap_resamples": 50})})
    kw: dict[str, Any] = {}
    if a.dataset == "synthetic" and a.quick:
        from .adapters import load_dataset
        kw["bundle"] = load_dataset("synthetic", s, synthetic_kwargs={"n_students": 500, "n_terms": 6, "n_courses": 10})
    train(a.dataset, s, **kw)
    return 0


def cmd_benchmark(a) -> int:
    from .benchmark import DEFAULT_CHECKPOINTS, PROTOCOLS, run
    s = _settings_for(a.dataset)
    boots = 200
    if a.quick:
        s = s.model_copy(update={"model": s.model.model_copy(update={"tuning": "none"})})
        boots = 20
    run(a.dataset, s, checkpoints=a.checkpoints or DEFAULT_CHECKPOINTS, protocols=a.protocols or PROTOCOLS, boots=boots)
    return 0


def cmd_replicate(a) -> int:
    from .replica import EXPERIMENTS, run
    s = _settings_for("oulad")
    exps = [e for e in EXPERIMENTS if not a.only or e.key in a.only]
    n = None
    if a.quick:
        s = s.model_copy(update={"model": s.model.model_copy(update={"tuning": "none"})})
        n = 2
    run(s, experiments=exps, n_splits=n, pool=a.pool, policies=tuple(a.policies) if a.policies else None,
        fold_seed=a.fold_seed, seed_offset=a.seed_offset)
    return 0


def cmd_snapshots(a) -> int:
    from .adapters import load_dataset
    from .features import build_snapshots
    s = _settings_for(a.dataset)
    b = load_dataset(a.dataset, s)
    snap = build_snapshots(b, s, a.checkpoint)
    df = snap.enrollment
    if snap.student_term is not None:
        # courses already withdrawn this term are not in the enrollment rows; the term-GPA model needs the count
        df = df.merge(snap.student_term[["student_id", "term_id", "n_withdrawn_to_date"]], on=["student_id", "term_id"], how="left")
    if a.term:
        df = df[df.term_id == a.term]
    if not a.include_labels:
        df = df.drop(columns=[c for c in df.columns if c.startswith("y_")])
    if a.limit:
        df = df.head(a.limit)
    df.to_csv(a.out, index=False)
    print(f"Wrote {len(df)} snapshot rows (week {a.checkpoint}) to {a.out}")
    return 0


def cmd_predict(a) -> int:
    from .batch import flatten, parse_and_validate, score
    from .config import load_settings
    from .service import PredictionService, latest_artifact
    s = load_settings()
    art = latest_artifact(s.active_dataset)
    if art is None:
        print(f"No trained model for active dataset '{s.active_dataset}'.", file=sys.stderr)
        return 2
    svc = PredictionService(art, s)
    rep, df = parse_and_validate(Path(a.input).read_bytes(), svc)
    for w in rep.warnings:
        print("warning:", w)
    if not rep.ok:
        for e in rep.errors:
            print("error:", e, file=sys.stderr)
        return 2
    flat = flatten(score(df, svc), svc.labels)
    flat.to_csv(a.out, index=False)
    print(f"Scored {len(flat)} rows with {svc.version} -> {a.out}")
    return 0


def cmd_fixtures(a) -> int:
    from .adapters import load_dataset, normalized_csv
    from .config import default_settings
    s = default_settings()
    b = load_dataset("synthetic", s, synthetic_kwargs={"n_students": 40, "n_terms": 3, "n_courses": 4, "seed": 11})
    out = paths.FIXTURE_DIR / "synthetic_extract"
    normalized_csv.export(b, out)
    (out / "README.txt").write_text("SYNTHETIC FIXTURE - generated, not real students. Normalised-schema extract used by tests "
                                    "and as an example of the institutional CSV layout.\n", encoding="utf-8")
    print(f"Wrote synthetic normalised extract to {out}")
    return 0


def cmd_serve(a) -> int:
    import uvicorn

    from .api import create_app
    print(f"Dashboard: http://{a.host}:{a.port}/   (access log disabled; Ctrl+C to stop)")
    settings_path = Path(a.settings).resolve() if a.settings else None
    if settings_path is not None:
        print(f"Settings file: {settings_path} (its audit log is written next to it)")
    uvicorn.run(create_app(settings_path=settings_path), host=a.host, port=a.port, access_log=False, log_level="warning")
    return 0


def cmd_init_config(a) -> int:
    from .config import load_settings, write_example
    write_example()
    load_settings()
    print(f"Example config: {paths.SETTINGS_EXAMPLE_FILE}\nActive config : {paths.SETTINGS_FILE}")
    return 0


def main(argv: list[str] | None = None) -> int:
    paths.ensure_dirs()
    p = argparse.ArgumentParser(prog="studentpred", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="download a public dataset (asks for confirmation)")
    d.add_argument("dataset", choices=list(DOWNLOADS))
    d.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    d.set_defaults(fn=cmd_download)
    ds = ["synthetic", "oulad", "kuleuven", "sed", "institutional"]
    pr = sub.add_parser("prepare", help="load + validate a dataset and cache it")
    pr.add_argument("--dataset", choices=ds, required=True)
    pr.set_defaults(fn=cmd_prepare)
    t = sub.add_parser("train", help="build snapshots, train, evaluate and save a versioned artifact")
    t.add_argument("--dataset", choices=ds, required=True)
    t.add_argument("--quick", action="store_true", help="no tuning, fewer bootstrap resamples (smoke runs)")
    t.set_defaults(fn=cmd_train)
    bm = sub.add_parser("benchmark", help="literature-style comparison of the risk models (comparison only; the tool is unchanged)")
    bm.add_argument("--dataset", choices=["oulad", "kuleuven", "synthetic"], required=True)
    bm.add_argument("--checkpoints", type=int, nargs="+", help="weeks (default 2 4 8: cut-off days 13, 27, 55)")
    bm.add_argument("--protocols", nargs="+", choices=["strict_term", "by_year", "random"])
    bm.add_argument("--quick", action="store_true", help="no tuning, 20 bootstrap resamples (smoke runs)")
    bm.set_defaults(fn=cmd_benchmark)
    rp = sub.add_parser("replicate", help="exact replica of published OULAD protocols (comparison only; the tool is unchanged)")
    rp.add_argument("--only", nargs="+", choices=["opus_cv", "frontiers_pool", "frontiers_temporal", "leap"])
    rp.add_argument("--quick", action="store_true", help="no tuning, 2 splits per design (smoke runs)")
    rp.add_argument("--pool", choices=["standard", "deployed", "widened"], default="standard",
                    help="candidate feature sets the tool's rule may choose from inside each split (standard = Phase 2)")
    rp.add_argument("--policies", nargs="+", choices=["ours", "with_protected"])
    rp.add_argument("--fold-seed", type=int, default=42, help="fold seed of the 5-fold design (42 = Phase 2)")
    rp.add_argument("--seed-offset", type=int, default=0, help="first seed of the repeated designs (0 = Phase 2)")
    rp.set_defaults(fn=cmd_replicate)
    sn = sub.add_parser("snapshots", help="write checkpoint snapshot rows (batch-scoring input) to CSV")
    sn.add_argument("--dataset", choices=ds, required=True)
    sn.add_argument("--checkpoint", type=int, required=True)
    sn.add_argument("--term")
    sn.add_argument("--limit", type=int)
    sn.add_argument("--include-labels", action="store_true", help="keep y_* outcome columns (evaluation only)")
    sn.add_argument("--out", required=True)
    sn.set_defaults(fn=cmd_snapshots)
    pd_ = sub.add_parser("predict", help="score a snapshot CSV with the active dataset's latest model")
    pd_.add_argument("--input", required=True)
    pd_.add_argument("--out", required=True)
    pd_.set_defaults(fn=cmd_predict)
    f = sub.add_parser("make-fixtures", help="write the small synthetic fixture extract")
    f.set_defaults(fn=cmd_fixtures)
    sv = sub.add_parser("serve", help="run the dashboard + API locally")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--settings", help="settings JSON to use instead of config/settings.json (e.g. a second instance for another dataset)")
    sv.set_defaults(fn=cmd_serve)
    ic = sub.add_parser("init-config", help="write config/settings.example.json and create settings.json if missing")
    ic.set_defaults(fn=cmd_init_config)
    a = p.parse_args(argv)
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
