"""Train YOLOv8n on GC10-DET with fixed, reproducible settings.

Example:
  python scripts/train.py --imgsz 640 --name baseline-640
  python scripts/train.py --imgsz 960 --batch 8 --name hi-res-960

After training, evaluates best.pt on the *test* split (never used for model
selection) and writes runs/detect/<name>/summary.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import yaml

from gc10_utils import ROOT, resolve_data_yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="configs/gc10det.yaml")
    ap.add_argument("--model", default="weights/yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--name", default="baseline-640")
    ap.add_argument("--device", default=None, help="Ultralytics device, e.g. 0 / cpu / mps; default: auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true", help="enable AMP (off by default: the AMP self-check downloads a model from GitHub)")
    ap.add_argument("--project", default="runs/detect")
    ap.add_argument("--resume", action="store_true", help="resume from <project>/<name>/weights/last.pt (original args are restored from the checkpoint)")
    a = ap.parse_args()
    # Work from the repo root so relative paths always mean "inside this repo",
    # and rewrite the dataset yaml with an absolute `path` (see gc10_utils).
    root = ROOT
    os.chdir(root)
    a.data = str(resolve_data_yaml(a.data))
    for key in ("model", "project"):
        p = Path(getattr(a, key))
        if not p.is_absolute():
            setattr(a, key, str((root / p).resolve()))
    (root / "runs" / "detect").mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    t0 = time.time()

    def _stop_flag_cb(trainer):
        # graceful pause: touch <repo>/STOP.flag -> finish current epoch, save last.pt, exit
        flag = root / "STOP.flag"
        if flag.exists():
            trainer.stop = True
            print("STOP.flag found: stopping at end of this epoch (resume later with --resume)", flush=True)

    if a.resume:
        last = Path(a.project) / a.name / "weights" / "last.pt"
        if not last.exists():
            raise FileNotFoundError(f"no checkpoint to resume from: {last}")
        model = YOLO(str(last))
        model.add_callback("on_train_epoch_end", _stop_flag_cb)
        model.train(resume=True)
    else:
        model = YOLO(a.model)
        model.add_callback("on_train_epoch_end", _stop_flag_cb)
        model.train(
            data=a.data,
            imgsz=a.imgsz,
            epochs=a.epochs,
            batch=a.batch,
            workers=a.workers,
            patience=a.patience,
            device=a.device,
            seed=a.seed,
            deterministic=True,
            amp=a.amp,
            project=a.project,
            name=a.name,
            exist_ok=True,
            plots=True,
            verbose=True,
        )
    # On resume, take imgsz/batch from the checkpoint so the final test eval matches training
    if a.resume and getattr(model, "trainer", None) is not None:
        a.imgsz = int(model.trainer.args.imgsz)
        a.batch = int(model.trainer.args.batch)
    train_seconds = round(time.time() - t0, 1)
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"

    # Independent evaluation on the held-out test split
    cfg = yaml.safe_load(Path(a.data).read_text(encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names, key=int)]
    m = YOLO(str(best)).val(
        data=a.data,
        split="test",
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        workers=a.workers,
        project=a.project,
        name=f"{a.name}-test",
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    rd = m.results_dict
    maps = [float(x) for x in m.box.maps]
    ap50 = [float(x) for x in m.box.ap50] if hasattr(m.box, "ap50") else None
    idx = [int(x) for x in m.box.ap_class_index]
    summary = {
        "name": a.name,
        "args": vars(a),
        "train_seconds": train_seconds,
        "best_weights": str(best).replace("\\", "/"),
        "val_metrics": {k: float(v) for k, v in getattr(model.trainer, "metrics", {}).items()} if model.trainer.metrics else None,
        "test_metrics": {k: float(v) for k, v in rd.items()},
        "test_per_class": {
            names[c]: {"mAP50-95": round(maps[i], 4), **({"mAP50": round(ap50[i], 4)} if ap50 else {})}
            for i, c in enumerate(idx)
        },
        "speed_ms": {k: round(float(v), 2) for k, v in m.speed.items()},
        "test_save_dir": str(Path(m.save_dir)).replace("\\", "/"),
    }
    out = save_dir / "summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary["test_metrics"], ensure_ascii=False))
    print("PER_CLASS", json.dumps(summary["test_per_class"], ensure_ascii=False))
    print("WROTE", out)


if __name__ == "__main__":
    main()
