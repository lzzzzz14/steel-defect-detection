"""Generate a self-refreshing HTML progress page (and a terminal bar) for a running YOLO training job.

Usage:
    python scripts/progress.py                 # render once to report/progress.html
    python scripts/progress.py --watch 3       # keep refreshing every 3 s
    python scripts/progress.py --log report/train_960.log --run runs/detect/baseline-960
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
PROG = re.compile(
    r"^\s*(\d+)/(\d+)\s+([\d.]+G)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+"
    r"(\d+):\s+(\d+)%\s+\S+\s+(\d+)/(\d+)\s+([\d.]+)it/s\s+([\d.]+)s<([\d.]+)s"
)


def read_tail(path: Path, nbytes: int = 400_000) -> str:
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(size - nbytes, 0))
        raw = f.read().decode("utf-8", "replace")
    return raw.replace("\r", "\n")


def parse_log(log_path: Path, epochs_default: int) -> dict:
    st = {"running": False, "epoch": 0, "epochs": epochs_default, "it": 0, "its": 0,
          "pct": 0, "speed": 0.0, "eta_epoch": 0.0, "mem": "", "losses": [],
          "finished": False, "message": ""}
    if not log_path.exists():
        st["message"] = f"日志不存在: {log_path}"
        return st
    text = read_tail(log_path)
    lines = text.split("\n")
    latest = None
    for ln in lines:
        clean = ANSI.sub("", ln)
        m = PROG.match(clean.strip())
        if m:
            latest = m
    if latest:
        st["epoch"] = int(latest.group(1))
        st["epochs"] = int(latest.group(2))
        st["mem"] = latest.group(3)
        st["box"] = float(latest.group(4))
        st["cls"] = float(latest.group(5))
        st["dfl"] = float(latest.group(6))
        st["pct"] = int(latest.group(9))
        st["it"] = int(latest.group(10))
        st["its"] = int(latest.group(11))
        st["speed"] = float(latest.group(12))
        st["eta_epoch"] = float(latest.group(14))
    joined = "\n".join(ANSI.sub("", l) for l in lines[-80:])
    if re.search(r"\d+ epochs completed", joined) or "Results saved to" in joined:
        st["finished"] = True
    if latest:
        st["running"] = True
    return st


def read_results(run_dir: Path) -> list[dict]:
    f = run_dir / "results.csv"
    if not f.exists():
        return []
    rows = []
    try:
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                r = {k.strip(): v for k, v in r.items()}
                try:
                    rows.append({
                        "epoch": int(float(r["epoch"])),
                        "time": float(r["time"]),
                        "box": float(r["train/box_loss"]),
                        "cls": float(r["train/cls_loss"]),
                        "dfl": float(r["train/dfl_loss"]),
                        "p": float(r["metrics/precision(B)"]),
                        "r": float(r["metrics/recall(B)"]),
                        "map50": float(r["metrics/mAP50(B)"]),
                        "map5095": float(r["metrics/mAP50-95(B)"]),
                    })
                except (KeyError, ValueError):
                    continue
    except OSError:
        return []
    return rows


def read_summary(run_dir: Path) -> dict | None:
    f = run_dir / "summary.json"
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def sparkline(rows: list[dict], total_epochs: int, width: int = 640, height: int = 150) -> str:
    """SVG line chart of mAP50 and mAP50-95 per epoch."""
    if not rows:
        return "<p class='muted'>暂无验证指标（第 1 轮结束后出现）</p>"
    pad_l, pad_r, pad_t, pad_b = 34, 10, 10, 22
    w, h = width - pad_l - pad_r, height - pad_t - pad_b
    ymax = 0.8

    def tx(e: int) -> float:
        return pad_l + (e - 1) / max(total_epochs - 1, 1) * w

    def ty(v: float) -> float:
        return pad_t + h - min(v / ymax, 1.0) * h

    def path(key: str) -> str:
        return " ".join(f"{tx(r['epoch']):.1f},{ty(r[key]):.1f}" for r in rows)

    grid = []
    for v in (0.0, 0.2, 0.4, 0.6, 0.8):
        y = ty(v)
        grid.append(f"<line x1='{pad_l}' y1='{y:.1f}' x2='{pad_l + w}' y2='{y:.1f}' stroke='#2a3340' stroke-width='1'/>")
        grid.append(f"<text x='{pad_l - 6}' y='{y + 3:.1f}' text-anchor='end' font-size='10' fill='#7d8799'>{v:.1f}</text>")
    xt = []
    for e in range(1, total_epochs + 1, max(total_epochs // 8, 1)):
        xt.append(f"<text x='{tx(e):.1f}' y='{height - 6}' text-anchor='middle' font-size='10' fill='#7d8799'>{e}</text>")

    best = max(rows, key=lambda r: r["map5095"])
    bx, by = tx(best["epoch"]), ty(best["map5095"])
    last = rows[-1]
    return f"""<svg viewBox="0 0 {width} {height}" width="100%" role="img">
  {''.join(grid)}{''.join(xt)}
  <polyline points="{path('map50')}" fill="none" stroke="#4f9dff" stroke-width="2"/>
  <polyline points="{path('map5095')}" fill="none" stroke="#f2b84b" stroke-width="2"/>
  <circle cx="{bx:.1f}" cy="{by:.1f}" r="3.5" fill="#3ddc97"/>
  <text x="{bx:.1f}" y="{by - 8:.1f}" text-anchor="middle" font-size="10" fill="#3ddc97">best {best['map5095']:.3f} @ ep{best['epoch']}</text>
  <text x="{pad_l + 4}" y="{pad_t + 10}" font-size="10" fill="#4f9dff">mAP50 {last['map50']:.3f}</text>
  <text x="{pad_l + 100}" y="{pad_t + 10}" font-size="10" fill="#f2b84b">mAP50-95 {last['map5095']:.3f}</text>
</svg>"""


def fmt_dur(sec: float) -> str:
    sec = int(max(sec, 0))
    if sec < 60:
        return f"{sec} 秒"
    if sec < 3600:
        return f"{sec // 60} 分 {sec % 60:02d} 秒"
    h, m = divmod(sec // 60, 60)
    return f"{h} 小时 {m:02d} 分"


def terminal_bar(st: dict, rows: list[dict]) -> str:
    ep = st["epoch"]
    it_frac = st["it"] / st["its"] if st["its"] else 0
    overall = ((ep - 1) + it_frac) / max(st["epochs"], 1)
    n = 36
    filled = int(overall * n)
    bar = "█" * filled + "░" * (n - filled)
    sec_per_epoch = 0.0
    if len(rows) >= 2:
        sec_per_epoch = (rows[-1]["time"] - rows[0]["time"]) / max(rows[-1]["epoch"] - rows[0]["epoch"], 1)
    left = (st["epochs"] - ep) * sec_per_epoch + st["eta_epoch"] if sec_per_epoch else 0
    extra = ""
    if rows:
        b = max(rows, key=lambda r: r["map5095"])
        extra = f" | 当前 mAP50 {rows[-1]['map50']:.3f}  mAP50-95 {rows[-1]['map5095']:.3f} | best {b['map5095']:.3f} @ep{b['epoch']}"
    return (f"[{bar}] {overall * 100:5.1f}%  epoch {ep}/{st['epochs']} "
            f"iter {st['it']}/{st['its']} ({st['pct']}%) {st['speed']:.1f} it/s "
            f"剩余约 {fmt_dur(left)}{extra}")


def render_html(st: dict, rows: list[dict], run_name: str, summary: dict | None, refresh: bool) -> str:
    ep = st["epoch"]
    it_frac = st["it"] / st["its"] if st["its"] else 0
    overall = ((ep - 1) + it_frac) / max(st["epochs"], 1) if ep else 0
    overall = min(max(overall, 0), 1)
    sec_per_epoch = 0.0
    if len(rows) >= 2:
        sec_per_epoch = (rows[-1]["time"] - rows[0]["time"]) / max(rows[-1]["epoch"] - rows[0]["epoch"], 1)
    left = (st["epochs"] - ep) * sec_per_epoch + st["eta_epoch"] if sec_per_epoch else 0
    now = datetime.now()
    finish_at = now + timedelta(seconds=left) if left else None

    best = max(rows, key=lambda r: r["map5095"]) if rows else None
    last = rows[-1] if rows else None

    status = "已完成" if st["finished"] else "训练中"
    dot = "#3ddc97" if st["finished"] else "#4f9dff"

    cards = [
        ("总进度", f"{overall * 100:.1f}%", f"{st['epoch']}/{st['epochs']} 轮"),
        ("当前轮", f"{st['epoch']}/{st['epochs']}",
         f"iter {st['it']}/{st['its']} · {st['pct']}% · {st['speed']:.1f} it/s" if st["running"] else "—"),
        ("预计剩余", fmt_dur(left) if left else "—", f"约 {finish_at:%H:%M} 结束" if finish_at else ""),
        ("显存", st.get("mem", "—"), f"box {st.get('box', 0):.3f} · cls {st.get('cls', 0):.3f} · dfl {st.get('dfl', 0):.3f}" if st["running"] else ""),
    ]
    cards_html = "".join(
        f"<div class='card'><div class='k'>{html.escape(k)}</div><div class='v'>{html.escape(v)}</div><div class='s'>{html.escape(s)}</div></div>"
        for k, v, s in cards
    )

    rows_tail = rows[-8:][::-1]
    trs = "".join(
        f"<tr{' class=best' if best and r['epoch'] == best['epoch'] else ''}><td>{r['epoch']}</td>"
        f"<td>{r['p']:.3f}</td><td>{r['r']:.3f}</td><td>{r['map50']:.3f}</td><td>{r['map5095']:.3f}</td>"
        f"<td>{fmt_dur(r['time'])}</td></tr>"
        for r in rows_tail
    )

    test_block = ""
    if summary:
        tm = summary.get("test_metrics", {})
        gm = lambda k: tm.get("metrics/" + k + "(B)", 0.0)
        test_block = (
            "<div class='panel'><div class='ph'>测试集最终指标（230 图 / 366 框）</div>"
            f"<div class='tm'><span>P <b>{gm('precision'):.3f}</b></span><span>R <b>{gm('recall'):.3f}</b></span>"
            f"<span>mAP50 <b>{gm('mAP50'):.3f}</b></span><span>mAP50-95 <b>{gm('mAP50-95'):.3f}</b></span></div></div>"
        )

    refresh_tag = "<meta http-equiv='refresh' content='3'>" if refresh and not st["finished"] else ""
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">{refresh_tag}
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(run_name)} 训练进度</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #0e1318; color: #e6edf3; font: 14px/1.5 -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; }}
  .wrap {{ max-width: 860px; margin: 0 auto; padding: 22px 18px 30px; }}
  h1 {{ font-size: 17px; margin: 0 0 2px; font-weight: 600; }}
  .sub {{ color: #7d8799; font-size: 12px; margin-bottom: 16px; }}
  .pill {{ display:inline-block; padding: 1px 9px; border-radius: 99px; background: #16202b; color: {dot}; font-size: 12px; margin-left: 6px; }}
  .bar {{ height: 26px; border-radius: 8px; background: #1a222c; overflow: hidden; position: relative; }}
  .fill {{ height: 100%; width: {overall * 100:.2f}%; background: linear-gradient(90deg, #2f6fd6, #4f9dff); border-radius: 8px; transition: width .6s; }}
  .bar .lab {{ position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; font-weight: 600; font-size: 13px; color: #fff; text-shadow: 0 1px 2px #0008; }}
  .row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 14px 0; }}
  .card {{ background: #161d26; border: 1px solid #232d3a; border-radius: 10px; padding: 11px 12px; }}
  .k {{ color: #7d8799; font-size: 12px; }} .v {{ font-size: 22px; font-weight: 650; margin: 2px 0; }} .s {{ color: #98a2b3; font-size: 11.5px; min-height: 16px; }}
  .panel {{ background: #161d26; border: 1px solid #232d3a; border-radius: 10px; padding: 13px 14px; margin-top: 12px; }}
  .ph {{ font-size: 13px; color: #b9c4d2; margin-bottom: 8px; font-weight: 600; }}
  .chart-lg {{ display:flex; gap:16px; font-size:12px; color:#98a2b3; margin-top:4px; }}
  .dot {{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; vertical-align:middle; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ text-align: right; padding: 5px 6px; border-bottom: 1px solid #1f2937; font-variant-numeric: tabular-nums; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: #7d8799; font-weight: 500; }}
  tr.best td {{ color: #3ddc97; }}
  .muted {{ color: #6b7686; font-size: 12px; }}
  .tm {{ display: flex; gap: 22px; flex-wrap: wrap; font-size: 13px; }} .tm b {{ font-size: 17px; color: #e6edf3; }}
  .foot {{ color:#5b6574; font-size:11px; margin-top:14px; }}
</style></head>
<body><div class="wrap">
  <h1>{html.escape(run_name)}<span class="pill">{status}</span></h1>
  <div class="sub">YOLOv8n · 960 输入 · batch 8 · 自动刷新于 {now:%H:%M:%S}</div>
  <div class="bar"><div class="fill"></div><div class="lab">{overall * 100:.1f}%</div></div>
  <div class="row">{cards_html}</div>
  <div class="panel">
    <div class="ph">验证集指标（每轮验证后更新）</div>
    {sparkline(rows, st['epochs'])}
    <div class="chart-lg"><span><i class="dot" style="background:#4f9dff"></i>mAP50</span><span><i class="dot" style="background:#f2b84b"></i>mAP50-95</span><span><i class="dot" style="background:#3ddc97"></i>最佳 mAP50-95</span></div>
    <table style="margin-top:10px"><thead><tr><th>轮次</th><th>P</th><th>R</th><th>mAP50</th><th>mAP50-95</th><th>累计耗时</th></tr></thead>
    <tbody>{trs or '<tr><td colspan=6 class=muted>暂无</td></tr>'}</tbody></table>
  </div>
  {test_block}
  <div class="foot">数据源：{html.escape(str(st.get('log', 'report/train_960.log')))} · {html.escape(str(st.get('run', '')))} · 每 3 秒刷新，关闭页面不影响训练</div>
</div></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(REPO / "report" / "train_960.log"))
    ap.add_argument("--run", default=str(REPO / "runs" / "detect" / "baseline-960"))
    ap.add_argument("--out", default=str(REPO / "report" / "progress.html"))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--watch", type=float, default=0)
    a = ap.parse_args()
    log_p, run_p, out_p = Path(a.log), Path(a.run), Path(a.out)
    while True:
        st = parse_log(log_p, a.epochs)
        st["log"] = "report/" + log_p.name
        st["run"] = "runs/detect/" + run_p.name
        rows = read_results(run_p)
        summary = read_summary(run_p)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(render_html(st, rows, run_p.name, summary, refresh=True), encoding="utf-8")
        if a.watch:
            print(terminal_bar(st, rows), flush=True)
            if st["finished"]:
                print("训练已结束。", flush=True)
                break
            time.sleep(a.watch)
        else:
            print(terminal_bar(st, rows))
            print(f"已写入 {out_p}")
            break


if __name__ == "__main__":
    main()
