"""Shared path helpers so every script works from a fresh clone on Windows or macOS.

Run all scripts from anywhere (``python scripts/xxx.py``); they chdir to the repo
root first, so every relative path below is repo-relative.

Dataset layout expected (YOLO format)::

    <data_root>/images/{train,valid,test}/*.jpg
    <data_root>/labels/{train,valid,test}/*.txt
    <data_root>/data.yaml

Dataset root resolution order:
  1. absolute ``path:`` already written in configs/gc10det.yaml, if it exists
  2. relative ``path:`` in the yaml that exists under the repo root
  3. environment variable ``GC10_DET_DIR``
  4. ``<repo>/data/gc10det``
  5. ``<repo>/../data/gc10det`` (layout used during development)
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def find_data_root() -> Path:
    candidates: list[Path] = []
    env = os.environ.get("GC10_DET_DIR")
    if env:
        candidates.append(Path(env))
    candidates += [ROOT / "data" / "gc10det", ROOT.parent / "data" / "gc10det"]
    for c in candidates:
        if (c / "images").is_dir() and (c / "labels").is_dir():
            return c.resolve()
    raise FileNotFoundError(
        "GC10-DET (YOLO layout) not found. Options:\n"
        "  1) python scripts/fetch_gc10det.py --out data/gc10det\n"
        "  2) put it at <repo>/data/gc10det (images/, labels/, data.yaml)\n"
        "  3) export GC10_DET_DIR=/absolute/path/to/gc10det\n"
        f"Looked in: {[str(c) for c in candidates]}"
    )


def resolve_data_yaml(data_yaml: str | Path = "configs/gc10det.yaml") -> Path:
    """Return a copy of the dataset yaml with an absolute ``path``.

    Ultralytics resolves a relative ``path`` against its own datasets_dir, not
    the yaml location, so we always write an absolute path to
    ``<repo>/runs/_<stem>_resolved.yaml`` and hand that to Ultralytics.
    """
    cfg_path = Path(data_yaml)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg_path = cfg_path.resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    data_root: Path | None = None
    p = cfg.get("path")
    if p:
        pp = Path(str(p))
        if pp.is_absolute() and (pp / "images").is_dir():
            data_root = pp
        elif not pp.is_absolute() and (ROOT / pp / "images").is_dir():
            data_root = (ROOT / pp).resolve()
    if data_root is None:
        data_root = find_data_root()

    cfg["path"] = data_root.as_posix()
    out = ROOT / "runs" / f"_{cfg_path.stem}_resolved.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out
