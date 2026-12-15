"""Convert the trained YOLO checkpoint to Core ML and benchmark it on Apple hardware.

macOS ONLY (requires `coremltools>=8`; it cannot be installed on Windows, so this
script has not been executed on the Windows dev box yet -- run it on the Mac mini
and report the first error if any).

Steps
  1. export best.pt -> Core ML (.mlpackage) with Ultralytics (no NMS inside the model)
  2. load it with coremltools, print input/output signature and file size
  3. optional: compare raw head output against an ONNX model on the same input
  4. benchmark end-to-end latency (letterbox -> predict -> decode/NMS)

Example:
  python scripts/export_coreml.py --weights runs/detect/baseline-640/weights/best.pt \
      --imgsz 640 --out models/gc10det-yolov8n-640.mlpackage
  python scripts/export_coreml.py --weights runs/detect/baseline-640/weights/best.pt \
      --imgsz 640 --out models/gc10det-yolov8n-640.mlpackage --onnx models/gc10det-yolov8n-640.onnx
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from bench_ort import decode_onnx, letterbox_rgb, stats
from gc10_utils import ROOT, find_data_root


def _as_bcn(out: np.ndarray) -> np.ndarray:
    """Core ML sometimes emits (1, N, 4+nc); decode_onnx expects (1, 4+nc, N)."""
    if out.ndim == 3 and out.shape[1] >= 4 + 1 and out.shape[2] < out.shape[1]:
        return np.transpose(out, (0, 2, 1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", required=True, help="output .mlpackage path")
    ap.add_argument("--onnx", default=None, help="optional ONNX model for raw-output parity check")
    ap.add_argument("--compute-units", default="all", choices=["all", "cpu", "cpu_ne", "gpu"])
    ap.add_argument("--image", default=None)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--skip-export", action="store_true", help="reuse --out if it already exists")
    a = ap.parse_args()
    os.chdir(ROOT)

    if sys.platform != "darwin":
        raise SystemExit("Core ML export/prediction requires macOS (coremltools). Run this on the Mac mini.")

    import coremltools as ct
    from ultralytics import YOLO

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # --- 1. export ---------------------------------------------------------
    t0 = time.time()
    if not (a.skip_export and out.exists()):
        exported = YOLO(a.weights).export(
            format="coreml",
            imgsz=a.imgsz,
            nms=False,
            half=False,
            int8=False,
            device="cpu",
        )
        exported = Path(exported)
        if exported.resolve() != out.resolve():
            if out.exists():
                shutil.rmtree(out) if out.is_dir() else out.unlink()
            shutil.move(str(exported), str(out))
    export_seconds = round(time.time() - t0, 1)

    # --- 2. inspect ----------------------------------------------------------
    cu = {
        "all": ct.ComputeUnit.ALL,
        "cpu": ct.ComputeUnit.CPU_ONLY,
        "cpu_ne": ct.ComputeUnit.CPU_AND_NE,
        "gpu": ct.ComputeUnit.CPU_AND_GPU,
    }[a.compute_units]
    mlmodel = ct.models.MLModel(str(out), compute_units=cu)
    spec = mlmodel.get_spec()
    inp_name = spec.description.input[0].name
    out_name = spec.description.output[0].name

    size_mb = round(sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6, 2)

    # --- 3. probe one image ---------------------------------------------------
    try:
        test_dir = find_data_root() / "images" / "test"
        img_path = Path(a.image) if a.image else sorted(test_dir.glob("*.jpg"))[0]
    except FileNotFoundError:
        img_path = Path(a.image) if a.image else None
        if img_path is None:
            raise
    img = cv2.imread(str(img_path))
    x, _ = letterbox_rgb(img, a.imgsz)
    x = np.ascontiguousarray(x, dtype=np.float32)

    pred = mlmodel.predict({inp_name: x})
    y_cml = np.asarray(pred[out_name], dtype=np.float32)
    y_cml = _as_bcn(y_cml)

    parity = None
    if a.onnx:
        import onnxruntime as ort
        sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
        y_ox = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        d = float(np.abs(y_ox - y_cml).max()) if y_ox.shape == y_cml.shape else None
        parity = {
            "onnx": a.onnx,
            "onnx_shape": list(y_ox.shape),
            "coreml_shape": list(y_cml.shape),
            "max_abs_diff": None if d is None else round(d, 4),
            "onnx_dets": int(len(decode_onnx(y_ox, 0.25, 0.45)[1])),
            "coreml_dets": int(len(decode_onnx(y_cml, 0.25, 0.45)[1])),
        }

    # --- 4. latency -----------------------------------------------------------
    for _ in range(a.warmup):
        mlmodel.predict({inp_name: x})

    pre, inf, post, e2e = [], [], [], []
    for _ in range(a.runs):
        t0 = time.perf_counter()
        xb, _ = letterbox_rgb(img, a.imgsz)
        t1 = time.perf_counter()
        yb = np.asarray(mlmodel.predict({inp_name: np.ascontiguousarray(xb, dtype=np.float32)})[out_name], dtype=np.float32)
        t2 = time.perf_counter()
        _ = decode_onnx(_as_bcn(yb), 0.25, 0.45)
        t3 = time.perf_counter()
        pre.append((t1 - t0) * 1000)
        inf.append((t2 - t1) * 1000)
        post.append((t3 - t2) * 1000)
        e2e.append((t3 - t0) * 1000)

    res = {
        "mlpackage": str(out).replace("\\", "/"),
        "size_mb": size_mb,
        "imgsz": a.imgsz,
        "inputs": [(i.name, [d.value if d.WhichOneof("value") else None for d in i.type.multiArrayType.shape]) for i in spec.description.input],
        "outputs": [(o.name, [d.value if d.WhichOneof("value") else None for d in o.type.multiArrayType.shape]) for o in spec.description.output],
        "compute_units": a.compute_units,
        "chip": platform.processor(),
        "macos": platform.mac_ver()[0],
        "coremltools": ct.__version__,
        "export_seconds": export_seconds,
        "image": img_path.name if img_path else None,
        "parity_vs_onnx": parity,
        "dets_on_probe_image": int(len(decode_onnx(y_cml, 0.25, 0.45)[1])),
        "latency_ms": {
            "preprocess": stats(pre),
            "predict": stats(inf),
            "postprocess": stats(post),
            "end_to_end": stats(e2e),
        },
        "note": "latency is measured on the Mac mini with the selected compute units; B=1.",
    }
    Path("report").mkdir(exist_ok=True)
    rpt = Path(f"report/coreml_{out.name.split('.')[0]}.json")
    rpt.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("mlpackage", "size_mb", "inputs", "outputs", "parity_vs_onnx", "dets_on_probe_image", "latency_ms")}, ensure_ascii=False))
    print("WROTE", rpt)


if __name__ == "__main__":
    main()
