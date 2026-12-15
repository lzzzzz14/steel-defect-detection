"""Pure ONNX Runtime CPU latency benchmark (no PyTorch needed, runs on Windows/macOS/Linux).

Measures the full single-image pipeline on CPU:
  letterbox (BGR->RGB, /255) -> ONNX inference -> decode + NMS
and saves median / p95 latencies plus the number of detections on the probe image.

Example:
  python scripts/bench_onnx_cpu.py --onnx models/gc10det-yolov8n-640.onnx --imgsz 640
  python scripts/bench_onnx_cpu.py --onnx models/gc10det-yolov8n-640-opset17-int8-headfp32.onnx \
      --imgsz 640 --out report/bench_cpu_int8_headfp32.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from bench_ort import decode_onnx, letterbox_rgb, stats
from gc10_utils import ROOT, find_data_root


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--images", help="comma list of images; default: 3 test images")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--threads", type=int, default=0, help="ORT intra-op threads, 0 = ORT default")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.chdir(ROOT)

    import onnxruntime as ort

    if a.images:
        img_paths = [Path(p) for p in a.images.split(",")]
    else:
        img_paths = sorted((find_data_root() / "images" / "test").glob("*.jpg"))[:3]

    so = ort.SessionOptions()
    if a.threads:
        so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.onnx, sess_options=so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name

    img = cv2.imread(str(img_paths[0]))
    x0, _ = letterbox_rgb(img, a.imgsz)
    for _ in range(a.warmup):
        sess.run(None, {inp: x0})[0]

    pre, inf, post, e2e = [], [], [], []
    for _ in range(a.runs):
        t0 = time.perf_counter()
        x, _ = letterbox_rgb(img, a.imgsz)
        t1 = time.perf_counter()
        y = sess.run(None, {inp: x})[0]
        t2 = time.perf_counter()
        boxes, scores, _ = decode_onnx(y, a.conf, a.iou)
        t3 = time.perf_counter()
        pre.append((t1 - t0) * 1000)
        inf.append((t2 - t1) * 1000)
        post.append((t3 - t2) * 1000)
        e2e.append((t3 - t0) * 1000)

    res = {
        "onnx": a.onnx,
        "size_mb": round(Path(a.onnx).stat().st_size / 1e6, 2),
        "imgsz": a.imgsz,
        "image": img_paths[0].name,
        "orig_shape": list(img.shape[:2]),
        "ort_version": ort.__version__,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "providers": ort.get_available_providers(),
        "threads": a.threads or "default",
        "runs": a.runs,
        "latency_ms": {
            "preprocess": stats(pre),
            "inference": stats(inf),
            "postprocess": stats(post),
            "end_to_end": stats(e2e),
        },
        "dets_on_probe_image": int(len(scores)),
        "score_range": [round(float(y[:, 4:].min()), 4), round(float(y[:, 4:].max()), 4)],
    }
    out = a.out or f"report/bench_cpu_{Path(a.onnx).stem}.json"
    Path(out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("onnx", "size_mb", "latency_ms", "dets_on_probe_image")}, ensure_ascii=False))
    print("WROTE", out)


if __name__ == "__main__":
    main()
