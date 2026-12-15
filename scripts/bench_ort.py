"""Preprocessing reference (letterbox) + ONNX Runtime benchmark + parity check.

Compares, on identical input tensors:
  PyTorch (CUDA, FP32) vs ONNX Runtime (CPU, FP32): max |diff| of raw head output
and measures end-to-end latency (preprocess + inference + decode/NMS) for B=1.

Example:
  python scripts/bench_ort.py --weights runs/detect/baseline-640/weights/best.pt \
      --onnx models/gc10det-yolov8n-640.onnx --imgsz 640
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from gc10_utils import ROOT, find_data_root

MEAN = 0.0
STD = 255.0
PAD_VALUE = 114


def letterbox_rgb(img_bgr: np.ndarray, new_shape: int = 640, stride: int = 32):
    """Ultralytics-compatible letterbox: resize preserving aspect, pad with 114.

    Returns (tensor NCHW RGB float32 in [0,1], meta) where meta lets you map
    boxes from input space back to the original image.
    """
    h, w = img_bgr.shape[:2]
    r = min(new_shape / h, new_shape / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    dw, dh = (new_shape - nw) / 2, (new_shape - nh) / 2  # pad split evenly
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_shape, new_shape, 3), PAD_VALUE, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    rgb = canvas[:, :, ::-1]  # BGR -> RGB (matches ultralytics training loader)
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)).astype(np.float32)[None] / STD
    meta = {"ratio": r, "pad": (left, top), "orig_shape": (h, w), "input": new_shape}
    return tensor, meta


def scale_boxes(boxes_xyxy: np.ndarray, meta: dict) -> np.ndarray:
    """Map xyxy boxes from letterboxed input space back to original pixels."""
    left, top = meta["pad"]
    r = meta["ratio"]
    out = boxes_xyxy.copy().astype(np.float32)
    out[:, [0, 2]] = (out[:, [0, 2]] - left) / r
    out[:, [1, 3]] = (out[:, [1, 3]] - top) / r
    return out


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> np.ndarray:
    order = scores.argsort()[::-1]
    keep: list[int] = []
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1, yy1 = np.maximum(x1[i], x1[rest]), np.maximum(y1[i], y1[rest])
        xx2, yy2 = np.minimum(x2[i], x2[rest]), np.minimum(y2[i], y2[rest])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return np.array(keep, dtype=np.int64)


def decode_onnx(out: np.ndarray, conf_thr: float = 0.25, iou_thr: float = 0.45):
    """out: (1, 4+nc, N) -> (boxes xyxy in input space, scores, classes)."""
    o = out[0].T  # (N, 4+nc)
    cls_scores = o[:, 4:]
    cls = cls_scores.argmax(1)
    scores = cls_scores[np.arange(o.shape[0]), cls]
    m = scores >= conf_thr
    if not m.any():
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)
    b = o[m, :4]
    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    keep = nms_numpy(xyxy, scores[m], iou_thr)
    return xyxy[keep], scores[m][keep], cls[m][keep]


def stats(times_ms: list[float]) -> dict:
    a = np.array(times_ms, dtype=np.float64)
    return {"mean": round(float(a.mean()), 2), "median": round(float(np.median(a)), 2),
            "p95": round(float(np.percentile(a, 95)), 2), "min": round(float(a.min()), 2),
            "n": int(a.size)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--images", help="comma list of test images; default: first 3 of data/gc10det/images/test")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--threads", type=int, default=0, help="ORT intra-op threads, 0 = default")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.chdir(ROOT)

    import onnxruntime as ort
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.autobackend import AutoBackend

    try:
        test_dir = find_data_root() / "images" / "test"
    except FileNotFoundError:
        test_dir = Path("data/gc10det/images/test")
    img_paths = ([Path(p) for p in a.images.split(",")] if a.images
                 else sorted(test_dir.glob("*.jpg"))[:3])

    # --- 1. Parity on identical tensors -------------------------------------
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    yolo = YOLO(a.weights)
    pt_model = yolo.model.to(dev).eval().float()

    so = ort.SessionOptions()
    if a.threads:
        so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.onnx, sess_options=so, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    parity = []
    for p in img_paths:
        img = cv2.imread(str(p))
        x, meta = letterbox_rgb(img, a.imgsz)
        with torch.inference_mode():
            y_pt = pt_model(torch.from_numpy(x).to(dev))
            if isinstance(y_pt, (list, tuple)):
                y_pt = y_pt[0]
            y_pt = y_pt.float().cpu().numpy()
        y_ox = sess.run(None, {inp_name: x})[0]
        if y_pt.shape != y_ox.shape:
            raise SystemExit(f"shape mismatch torch {y_pt.shape} vs onnx {y_ox.shape}")
        diff = float(np.abs(y_pt - y_ox).max())
        # decoded detections parity
        b1, s1, c1 = decode_onnx(y_ox, a.conf, a.iou)
        pt_flat = y_pt  # (1, 4+nc, N)
        from ultralytics.utils.nms import non_max_suppression
        preds = non_max_suppression(torch.from_numpy(pt_flat).to(dev), a.conf, a.iou, max_det=300)[0].cpu().numpy()
        parity.append({"image": p.name, "max_abs_diff": round(diff, 6),
                       "onnx_dets": int(len(s1)), "torch_dets": int(len(preds))})
    max_parity = max(x["max_abs_diff"] for x in parity)

    # --- 2. Latency ----------------------------------------------------------
    img = cv2.imread(str(img_paths[0]))
    x, meta = letterbox_rgb(img, a.imgsz)

    def bench(fn, n_warm=a.warmup, n_run=a.runs):
        for _ in range(n_warm):
            fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts = []
        for _ in range(n_run):
            t = time.perf_counter()
            fn()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1000)
        return stats(ts)

    # ORT stages
    for _ in range(a.warmup):
        y = sess.run(None, {inp_name: x})[0]
    pre_t, inf_t, post_t, e2e_t = [], [], [], []
    for _ in range(a.runs):
        t0 = time.perf_counter()
        xb, _ = letterbox_rgb(img, a.imgsz)
        t1 = time.perf_counter()
        yb = sess.run(None, {inp_name: xb})[0]
        t2 = time.perf_counter()
        _ = decode_onnx(yb, a.conf, a.iou)
        t3 = time.perf_counter()
        pre_t.append((t1 - t0) * 1000)
        inf_t.append((t2 - t1) * 1000)
        post_t.append((t3 - t2) * 1000)
        e2e_t.append((t3 - t0) * 1000)

    # PyTorch GPU end-to-end with ultralytics wrapper (includes its own preprocess/postprocess)
    yolo.predictor = None
    def pt_predict():
        YOLO(a.weights).predict(str(img_paths[0]), imgsz=a.imgsz, conf=a.conf, iou=a.iou, device=dev, verbose=False, save=False)

    xt = torch.from_numpy(x).to(dev)
    with torch.inference_mode():
        pt_inf = bench(lambda: pt_model(xt))
    torch_e2e = bench(pt_predict, n_warm=5, n_run=20)

    res = {
        "onnx": a.onnx,
        "imgsz": a.imgsz,
        "image": img_paths[0].name,
        "orig_shape": list(img.shape[:2]),
        "providers": ort.get_available_providers(),
        "device_torch": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "parity": parity,
        "max_abs_diff": max_parity,
        "latency_ms": {
            "ort_cpu_preprocess": stats(pre_t),
            "ort_cpu_inference": stats(inf_t),
            "ort_cpu_postprocess": stats(post_t),
            "ort_cpu_end_to_end": stats(e2e_t),
            "torch_inference_only": pt_inf,
            "torch_predict_end_to_end": torch_e2e,
        },
        "note": "ORT benchmark on CPU; PyTorch reference on CUDA. Batch=1, single image, clock as measured.",
    }
    out = a.out or f"report/bench_{Path(a.onnx).stem}.json"
    Path(out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"max_abs_diff": max_parity, "parity": parity,
                      "ort_cpu_e2e_median_ms": res["latency_ms"]["ort_cpu_end_to_end"]["median"],
                      "ort_cpu_inf_median_ms": res["latency_ms"]["ort_cpu_inference"]["median"],
                      "torch_gpu_inf_median_ms": pt_inf["median"]}, ensure_ascii=False))
    print("WROTE", out)


if __name__ == "__main__":
    main()
