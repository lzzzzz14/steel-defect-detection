"""Audit the GC10-DET YOLO-format dataset.

Checks split sizes, label/image pairing, class distribution, box size stats and
image resolution. Writes report/data_audit.json and prints a compact summary.

Usage: python scripts/audit_data.py --data data/gc10det
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image

from gc10_utils import ROOT, find_data_root

SPLITS = ["train", "valid", "test"]


def load_names(data: Path) -> list[str]:
    cfg = yaml.safe_load((data / "data.yaml").read_text(encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names, key=int)]
    assert len(names) == cfg["nc"], (len(names), cfg["nc"])
    return names


def clean_classes(names: list[str]) -> list[str]:
    """Return short, consistent class names (strip and lowercase)."""
    return [str(n).strip().lower().replace(" ", "_") for n in names]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/gc10det")
    ap.add_argument("--out", default="report/data_audit.json")
    a = ap.parse_args()
    os.chdir(ROOT)
    data = Path(a.data)
    if not (data / "data.yaml").exists():
        data = find_data_root()
    names = clean_classes(load_names(data))
    nc = len(names)

    summary: dict = {"classes": names, "splits": {}}
    all_boxes: list[float] = []
    all_w: list[float] = []
    all_h: list[float] = []
    img_sizes: Counter = Counter()
    total_boxes = 0
    total_imgs = 0
    for sp in SPLITS:
        img_dir, lbl_dir = data / "images" / sp, data / "labels" / sp
        imgs = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        lbls = sorted(lbl_dir.glob("*.txt"))
        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}
        missing_lbl = sorted(img_stems - lbl_stems)
        orphan_lbl = sorted(lbl_stems - img_stems)
        cls_cnt = Counter()
        per_img_cls = defaultdict(set)
        empty = 0
        bad_lines = 0
        for lp in lbls:
            lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty += 1
                continue
            for ln in lines:
                parts = ln.split()
                if len(parts) != 5:
                    bad_lines += 1
                    continue
                c = int(float(parts[0]))
                x, y, w, h = map(float, parts[1:])
                if not (0 <= c < nc):
                    bad_lines += 1
                    continue
                if not all(0.0 <= v <= 1.0001 for v in (x, y, w, h)) or w <= 0 or h <= 0:
                    bad_lines += 1
                    continue
                cls_cnt[c] += 1
                per_img_cls[c].add(lp.stem)
                all_boxes.append(w * h)
                all_w.append(w)
                all_h.append(h)
        for ip in imgs:
            with Image.open(ip) as im:
                img_sizes[im.size] += 1
        n_boxes = sum(cls_cnt.values())
        total_boxes += n_boxes
        total_imgs += len(imgs)
        summary["splits"][sp] = {
            "images": len(imgs),
            "label_files": len(lbls),
            "empty_label_files": empty,
            "missing_labels": len(missing_lbl),
            "orphan_labels": len(orphan_lbl),
            "bad_lines": bad_lines,
            "boxes": n_boxes,
            "boxes_per_image": round(n_boxes / max(len(imgs), 1), 3),
            "class_counts": {names[i]: cls_cnt.get(i, 0) for i in range(nc)},
            "images_with_class": {names[i]: len(per_img_cls.get(i, ())) for i in range(nc)},
        }

    c = Counter()
    for sp in SPLITS:
        c.update(summary["splits"][sp]["class_counts"])
    areas = sorted(all_boxes)
    n = len(areas)

    def pct(p: float) -> float:
        return areas[min(n - 1, int(p * n))]

    summary["overall"] = {
        "images": total_imgs,
        "boxes": total_boxes,
        "class_counts": dict(c),
        "imbalance_max_over_min": round(max(c.values()) / max(min(c.values()), 1), 1),
        "box_area_pct": {k: round(pct(p), 5) for k, p in
                         [("p10", .10), ("p25", .25), ("p50", .50), ("p75", .75), ("p90", .90)]},
        "small_boxes_area_lt_1pct": round(sum(a < 0.01 for a in areas) / n, 3),
        "small_boxes_area_lt_0.25pct": round(sum(a < 0.0025 for a in areas) / n, 3),
        "image_sizes": {f"{k[0]}x{k[1]}": v for k, v in img_sizes.most_common(6)},
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    o = summary["overall"]
    print(f"images={o['images']} boxes={o['boxes']} imbalance={o['imbalance_max_over_min']}x")
    print("image sizes:", o["image_sizes"])
    for sp in SPLITS:
        s = summary["splits"][sp]
        print(f"[{sp}] imgs={s['images']} boxes={s['boxes']} missing_lbl={s['missing_labels']} "
              f"orphan_lbl={s['orphan_labels']} bad_lines={s['bad_lines']} empty={s['empty_label_files']}")
    print("class boxes:", json.dumps(o["class_counts"], ensure_ascii=False))
    print("box area p50=", o["box_area_pct"]["p50"], " area<1%:", o["small_boxes_area_lt_1pct"],
          " area<0.25%:", o["small_boxes_area_lt_0.25pct"])


if __name__ == "__main__":
    main()
