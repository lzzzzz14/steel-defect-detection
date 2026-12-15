"""Download the GC10-DET (YOLO layout) mirror from the Hugging Face mirror.

Usage:  python scripts/fetch_gc10det.py [--out data/gc10det] [--workers 8]

The source is an unofficial redistribution:
  https://hf-mirror.com/datasets/dronefreak/GC10-DET  (CC-BY-4.0 declared by uploader)
Files are fetched from the mirror endpoint; re-running resumes incomplete files.
On a network where huggingface.co is reachable directly you may change ENDPOINT
to https://huggingface.co.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = "dronefreak/GC10-DET"
ENDPOINT = "https://hf-mirror.com"
API = f"{ENDPOINT}/api/datasets/{REPO}/tree/main"
RESOLVE = f"{ENDPOINT}/datasets/{REPO}/resolve/main"
WANT_DIRS = ["data/images", "data/labels"]
WANT_FILES = ["data/data.yaml", "README.md"]
UA = {"User-Agent": "Mozilla/5.0"}


def _get(url: str, timeout: int = 40):
    req = urllib.request.Request(url, headers=UA)
    return urllib.request.urlopen(req, timeout=timeout)


def _get_retry(url: str, timeout: int = 40, attempts: int = 7):
    for i in range(attempts):
        try:
            return _get(url, timeout)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise
            time.sleep(8 * (i + 1))
        except Exception:  # noqa: BLE001
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"give up: {url}")


def list_dir(sub: str) -> list[dict]:
    out, url = [], f"{API}/{sub}"
    while url:
        with _get_retry(url) as r:
            out.extend(json.load(r))
            link = r.headers.get("Link", "")
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return out


def _walk(sub: str, items: list[tuple[str, int]]) -> None:
    for e in list_dir(sub):
        if e.get("type") == "directory":
            _walk(e["path"], items)
        else:
            items.append((e["path"], e.get("size") or 0))


def collect() -> list[tuple[str, int]]:
    items: list[tuple[str, int]] = []
    for sub in WANT_DIRS:
        _walk(sub, items)
    for f in WANT_FILES:
        items.append((f, -1))
    return items


def fetch_one(args: tuple[str, str, int]) -> tuple[str, bool, str]:
    path, out_root, size = args
    dst = os.path.join(out_root, path.replace("/", os.sep))
    if path.startswith("data/"):
        dst = os.path.join(out_root, path[len("data/"):].replace("/", os.sep))
    if path == "README.md":
        dst = os.path.join(out_root, "README.upstream.md")
    if os.path.exists(dst) and (size <= 0 or os.path.getsize(dst) == size):
        return path, True, "skip"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    url = f"{RESOLVE}/{path}"
    err = "unknown"
    for attempt in range(6):
        try:
            with _get(url, timeout=45) as r, open(tmp, "wb") as f:
                while True:
                    buf = r.read(1 << 16)
                    if not buf:
                        break
                    f.write(buf)
            got = os.path.getsize(tmp)
            if size > 0 and got != size:
                raise IOError(f"size mismatch {got} != {size}")
            os.replace(tmp, dst)
            return path, True, "ok"
        except urllib.error.HTTPError as exc:
            err = f"HTTP {exc.code}"
            if exc.code == 404:
                break
            # 429: the mirror throttles bursts; back off hard
            time.sleep((12 if exc.code == 429 else 3) * (attempt + 1))
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
            time.sleep(2 * (attempt + 1))
    return path, False, err


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/gc10det")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--relist", action="store_true")
    a = ap.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    cache = os.path.join(os.path.dirname(os.path.abspath(a.out)), "gc10det_listing.json")
    if os.path.exists(cache) and not a.relist:
        items = [tuple(x) for x in json.load(open(cache, encoding="utf-8"))]
    else:
        items = collect()
        json.dump(items, open(cache, "w", encoding="utf-8"))
    total = sum(s for _, s in items if s > 0)
    print(f"listed {len(items)} files, {total / 1e6:.1f} MB", flush=True)
    tasks = [(p, a.out, s) for p, s in items]
    done = fails = 0
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for path, ok, msg in ex.map(fetch_one, tasks):
            done += 1
            if not ok:
                fails += 1
                print("FAIL", path, msg, flush=True)
            if done % 100 == 0 or done == len(tasks):
                print(f"progress {done}/{len(tasks)} fails={fails}", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
