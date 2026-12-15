"""Export a trained YOLO checkpoint to ONNX and verify it with ONNX Runtime.

Example:
  python scripts/export_onnx.py --weights runs/detect/baseline-640/weights/best.pt --imgsz 640 --out models/gc10det-yolov8n-640.onnx
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import onnx

from gc10_utils import ROOT


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=12)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-simplify", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)  # run from the repo root so relative paths behave the same everywhere

    from ultralytics import YOLO
    import onnxruntime as ort
    import numpy as np

    t0 = time.time()
    exported = YOLO(a.weights).export(
        format="onnx",
        imgsz=a.imgsz,
        opset=a.opset,
        simplify=not a.no_simplify,
        dynamic=False,
        half=False,
        device=a.device,
    )
    export_seconds = round(time.time() - t0, 1)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(exported, out)

    model = onnx.load(str(out))
    onnx.checker.check_model(model)
    inputs = [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in model.graph.input]
    outputs = [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output]
    ops = sorted({n.op_type for n in model.graph.node})
    for o in model.graph.output:
        dims = [d.dim_value for d in o.type.tensor_type.shape.dim]
        if dims and dims[-1] in (300, 5, 6) and len(dims) == 3:
            print("WARNING: output looks like it already contains NMS:", o.name, dims)

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    x = np.zeros((1, 3, a.imgsz, a.imgsz), dtype=np.float32)
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0]

    info = {
        "onnx": str(out).replace("\\", "/"),
        "size_mb": round(out.stat().st_size / 1e6, 2),
        "sha256": sha256(out),
        "inputs": inputs,
        "outputs": outputs,
        "dummy_output_shape": list(y.shape),
        "opset": a.opset,
        "simplify": not a.no_simplify,
        "export_seconds": export_seconds,
        "node_count": len(model.graph.node),
        "op_types": ops,
        "gpu_node_count": sum(1 for n in model.graph.node if "NonMaxSuppression" in n.op_type),
    }
    Path("report").mkdir(exist_ok=True)
    tag = out.stem
    Path(f"report/export_{tag}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("onnx", "size_mb", "inputs", "outputs", "dummy_output_shape", "node_count")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
