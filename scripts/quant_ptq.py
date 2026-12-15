"""Post-training static INT8 quantization of the exported ONNX model (ONNX Runtime).

This is a PC-side stand-in for board-side INT8 (RKNN/Ascend): it shows how much
accuracy a static INT8 calibration costs before any NPU-specific work.

Example:
  python scripts/quant_ptq.py --onnx models/gc10det-yolov8n-640.onnx --imgsz 640 \
      --data configs/gc10det.yaml --n-calib 200
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from bench_ort import letterbox_rgb
from gc10_utils import ROOT, find_data_root, resolve_data_yaml


def build_calib_reader(onnx_path: str, img_paths: list[Path], imgsz: int):
    from onnxruntime.quantization import CalibrationDataReader

    class Reader(CalibrationDataReader):
        def __init__(self):
            import onnxruntime as ort
            self.name = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"]).get_inputs()[0].name
            self.it = iter(img_paths)

        def get_next(self):
            p = next(self.it, None)
            if p is None:
                return None
            img = cv2.imread(str(p))
            x, _ = letterbox_rgb(img, imgsz)
            return {self.name: x}

        def rewind(self):
            self.it = iter(img_paths)

    return Reader()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--data", default="configs/gc10det.yaml")
    ap.add_argument("--images-dir", default=None, help="calibration images; default: <dataset>/images/train")
    ap.add_argument("--n-calib", type=int, default=200)
    ap.add_argument("--out", default=None)
    ap.add_argument("--per-channel", action="store_true", default=True)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--exclude-prefix", default=None, help="comma-separated ONNX node-name prefixes kept in FP32 (e.g. model.22 for the detection head)")
    a = ap.parse_args()
    os.chdir(ROOT)
    a.data = str(resolve_data_yaml(a.data))
    if not a.images_dir:
        a.images_dir = str(find_data_root() / "images" / "train")

    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static

    nodes_exclude = None
    if a.exclude_prefix:
        import onnx
        pref = tuple(p for p in a.exclude_prefix.split(",") if p)
        nodes_exclude = [n.name for n in onnx.load(a.onnx).graph.node if n.name.startswith(pref)]

    out = Path(a.out or Path(a.onnx).with_name(Path(a.onnx).stem + "-int8.onnx"))
    all_imgs = sorted(Path(a.images_dir).glob("*.jpg"))
    step = max(len(all_imgs) // a.n_calib, 1)
    calib = all_imgs[::step][: a.n_calib]
    reader = build_calib_reader(a.onnx, calib, a.imgsz)
    quantize_static(
        model_input=a.onnx,
        model_output=str(out),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=a.per_channel,
        nodes_to_exclude=nodes_exclude,
    )
    info = {"onnx_fp32": a.onnx, "onnx_int8": str(out).replace("\\", "/"),
            "size_mb_fp32": round(Path(a.onnx).stat().st_size / 1e6, 2),
            "size_mb_int8": round(out.stat().st_size / 1e6, 2), "n_calib": len(calib)}

    if not a.no_eval:
        from ultralytics import YOLO
        m = YOLO(str(out)).val(data=a.data, split="test", imgsz=a.imgsz, batch=8, device="cpu",
                               project=str(Path("runs/detect").resolve()), name="quant-int8-test", exist_ok=True, verbose=False)
        info["int8_test_metrics"] = {k: round(float(v), 4) for k, v in m.results_dict.items()}
    Path("report").mkdir(exist_ok=True)
    Path(f"report/quant_{Path(a.onnx).stem}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
