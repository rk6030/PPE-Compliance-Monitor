"""
03_temporal_filter_eval.py - Quantitative evaluation of the temporal confirmation filter
(reviewer request #1).

The paper's Eq. (3) confirms violation v at frame t only if v was detected in each of the
last W frames, with a 2 s cooldown. This script measures what that buys you on real video:

  * false alarms per hour      (alerts that do not fall inside any annotated violation)
  * event recall               (annotated violation events that raised at least one alert)
  * alert precision            (alerts that fall inside an annotated violation / all alerts)
  * median detection delay     (alert time - event start, seconds)

for several filter settings:
  - "consecutive-W"  : your rule, W in {1, 3, 5, 7, 10}  (W = 1 = no filter, the baseline)
  - "k-of-N"         : a sliding-window ratio rule,
                       e.g. 3-of-5, 6-of-10, so the paper can compare against prior work.

STEP 1 - run the detector on each video and cache per-frame detections (needs a GPU):
  pip install -U ultralytics opencv-python pandas
  python 03_temporal_filter_eval.py detect --weights best.pt --videos videos/ --out dets/

STEP 2 - annotate ground-truth violation intervals (any spreadsheet), save as gt.csv:
  video,cls,start_s,end_s
  site01.mp4,NO-Hardhat,12.4,31.0
  site01.mp4,NO-Safety Vest,40.2,58.9
  (one row per continuous period in which a worker visibly lacks the item; 5-10 videos,
   2-5 min each, from sites/cameras not in the training data is enough for a strong section)

NO ANNOTATION? Use the annotation-free analysis instead of STEP 2-3:
  python 03_temporal_filter_eval.py analyze --dets dets/ --out temporal_analysis.csv
  (reports detection runs, % of runs suppressed as transient, alerts per minute per rule)

STEP 3 - evaluate all filter settings (CPU only, seconds):
  python 03_temporal_filter_eval.py evaluate --dets dets/ --gt gt.csv --out temporal_results.csv

Self-test of the evaluation logic (no GPU, no videos):
  python 03_temporal_filter_eval.py selftest
"""
import argparse
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

VIOLATION_CLASSES = ("NO-Hardhat", "NO-Safety Vest")


# ---------------------------------------------------------------- filters
def consecutive_filter(present: np.ndarray, w: int) -> np.ndarray:
    """Eq. (3): True at frame t if present[t-w+1 .. t] are all True."""
    out = np.zeros_like(present, dtype=bool)
    run = 0
    for t, p in enumerate(present):
        run = run + 1 if p else 0
        out[t] = run >= w
    return out


def k_of_n_filter(present: np.ndarray, k: int, n: int) -> np.ndarray:
    """True at frame t if at least k of the last n frames had the class."""
    out = np.zeros_like(present, dtype=bool)
    win = deque(maxlen=n)
    s = 0
    for t, p in enumerate(present):
        if len(win) == n:
            s -= win[0]
        win.append(int(p))
        s += int(p)
        out[t] = s >= k
    return out


def alerts_from_confirmed(confirmed: np.ndarray, fps: float, cooldown_s: float = 2.0):
    """Rising edges of the confirmed signal become alerts; a cooldown suppresses repeats."""
    times, last = [], -1e9
    prev = False
    for t, c in enumerate(confirmed):
        ts = t / fps
        if c and not prev and ts - last >= cooldown_s:
            times.append(ts)
            last = ts
        prev = c
    return times


# ---------------------------------------------------------------- scoring
def score(alerts, events, duration_s, tolerance_s=1.0):
    """alerts: list of times; events: list of (start, end). Returns metrics dict."""
    matched_events = set()
    tp_alerts = fp_alerts = 0
    delays = []
    for a in alerts:
        hit = None
        for i, (s, e) in enumerate(events):
            if s - tolerance_s <= a <= e + tolerance_s:
                hit = i
                break
        if hit is None:
            fp_alerts += 1
        else:
            tp_alerts += 1
            if hit not in matched_events:
                matched_events.add(hit)
                delays.append(max(0.0, a - events[hit][0]))
    n_ev = len(events)
    return {
        "alerts": len(alerts),
        "true_alerts": tp_alerts,
        "false_alarms": fp_alerts,
        "events": n_ev,
        "events_detected": len(matched_events),
        "duration_h": duration_s / 3600.0,
        "delays": delays,
    }


SETTINGS = [("consecutive", w, None) for w in (1, 3, 5, 7, 10)] + \
           [("k_of_n", 3, 5), ("k_of_n", 6, 10), ("k_of_n", 10, 15)]


def evaluate(dets_dir: Path, gt_csv: Path, conf: float, cooldown: float, tolerance: float):
    gt = pd.read_csv(gt_csv)
    rows = []
    for meta_file in sorted(dets_dir.glob("*_meta.csv")):
        meta = pd.read_csv(meta_file).iloc[0]
        video, fps, n_frames = meta["video"], float(meta["fps"]), int(meta["frames"])
        dets = pd.read_csv(dets_dir / f"{Path(video).stem}_dets.csv")
        dets = dets[dets.conf >= conf]
        duration = n_frames / fps
        for cls in VIOLATION_CLASSES:
            present = np.zeros(n_frames, dtype=bool)
            present[dets[dets.cls_name == cls].frame.unique()] = True
            g = gt[(gt.video == video) & (gt.cls == cls)]
            events = list(zip(g.start_s, g.end_s))
            for kind, a, b in SETTINGS:
                confirmed = consecutive_filter(present, a) if kind == "consecutive" else k_of_n_filter(present, a, b)
                al = alerts_from_confirmed(confirmed, fps, cooldown)
                m = score(al, events, duration, tolerance)
                m.update(video=video, cls=cls, setting=f"{kind}-{a}" if kind == "consecutive" else f"{a}-of-{b}")
                rows.append(m)
    if not rows:
        sys.exit(f"No *_meta.csv files in {dets_dir}. Run the 'detect' step first.")
    return summarise(pd.DataFrame(rows))


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for setting, g in df.groupby("setting", sort=False):
        hours = g.drop_duplicates(["video"]).duration_h.sum()
        delays = [d for ds in g.delays for d in ds]
        alerts = g.alerts.sum()
        out.append({
            "setting": setting,
            "alerts": int(alerts),
            "false_alarms": int(g.false_alarms.sum()),
            "false_alarms_per_hour": round(g.false_alarms.sum() / max(hours, 1e-9), 1),
            "alert_precision": round(g.true_alerts.sum() / max(alerts, 1), 3),
            "event_recall": round(g.events_detected.sum() / max(g.events.sum(), 1), 3),
            "median_delay_s": round(float(np.median(delays)), 2) if delays else None,
        })
    return pd.DataFrame(out)



# ---------------------------------------------------------------- annotation-free analysis
def runs_of(present: np.ndarray):
    """Lengths (in frames) of consecutive runs where the class is detected."""
    out, n = [], 0
    for p in present:
        if p:
            n += 1
        elif n:
            out.append(n); n = 0
    if n:
        out.append(n)
    return out


def analyze(dets_dir: Path, conf: float, cooldown: float, out_csv: str):
    """No ground truth needed. For each violation class and filter setting reports how many
    detection runs exist, how many are transient (shorter than W frames) and therefore suppressed,
    and how many alerts per minute each rule would raise."""
    rows, runs_rows = [], []
    total_min = 0.0
    per_video = []
    for meta_file in sorted(dets_dir.glob("*_meta.csv")):
        meta = pd.read_csv(meta_file).iloc[0]
        video, fps, n_frames = meta["video"], float(meta["fps"]), int(meta["frames"])
        dets = pd.read_csv(dets_dir / f"{Path(video).stem}_dets.csv")
        dets = dets[dets.conf >= conf]
        minutes = n_frames / fps / 60
        total_min += minutes
        for cls in VIOLATION_CLASSES:
            present = np.zeros(n_frames, dtype=bool)
            if len(dets):
                present[dets[dets.cls_name == cls].frame.unique()] = True
            r = runs_of(present)
            runs_rows += [{"video": video, "cls": cls, "run_frames": x, "run_s": x / fps} for x in r]
            for kind, a, b in SETTINGS:
                c = consecutive_filter(present, a) if kind == "consecutive" else k_of_n_filter(present, a, b)
                per_video.append({"video": video, "cls": cls, "minutes": minutes,
                                  "setting": f"{kind}-{a}" if kind == "consecutive" else f"{a}-of-{b}",
                                  "alerts": len(alerts_from_confirmed(c, fps, cooldown)),
                                  "violation_frames": int(present.sum()), "confirmed_frames": int(c.sum())})
    if not per_video:
        sys.exit(f"No *_meta.csv files in {dets_dir}. Run the 'detect' step first.")
    pv = pd.DataFrame(per_video)
    runs = pd.DataFrame(runs_rows)
    for setting, g in pv.groupby("setting", sort=False):
        w = int(setting.split("-")[1]) if setting.startswith("consecutive") else None
        n_runs = len(runs)
        transient = int((runs.run_frames < w).sum()) if (w and n_runs) else None
        rows.append({
            "setting": setting,
            "alerts": int(g.alerts.sum()),
            "alerts_per_min": round(g.alerts.sum() / max(total_min, 1e-9), 2),
            "violation_frames_kept_pct": round(100 * g.confirmed_frames.sum() / max(g.violation_frames.sum(), 1), 1),
            "detection_runs": n_runs,
            "runs_suppressed_as_transient": transient,
            "runs_suppressed_pct": round(100 * transient / n_runs, 1) if transient is not None and n_runs else None,
        })
    table = pd.DataFrame(rows)
    table.to_csv(out_csv, index=False)
    runs.to_csv(Path(out_csv).with_name("detection_runs.csv"), index=False)
    if len(runs):
        print(f"{len(runs)} violation detection runs over {total_min:.1f} min of video; "
              f"median run {runs.run_s.median():.2f} s; "
              f"{(runs.run_frames == 1).mean()*100:.1f}% last a single frame")
    return table

# ---------------------------------------------------------------- detection
def detect(weights: str, videos: Path, out: Path, imgsz=640):
    import cv2
    from ultralytics import YOLO
    model = YOLO(weights)
    names = model.names
    out.mkdir(parents=True, exist_ok=True)
    for v in sorted(p for p in videos.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}):
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        rows, f = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            r = model.predict(frame, imgsz=imgsz, conf=0.10, iou=0.45, half=True, verbose=False)[0]
            for b in r.boxes:
                c = int(b.cls)
                rows.append({"frame": f, "cls_id": c, "cls_name": names[c], "conf": float(b.conf),
                             **dict(zip(("x1", "y1", "x2", "y2"), map(float, b.xyxy[0])))})
            f += 1
        cap.release()
        pd.DataFrame(rows).to_csv(out / f"{v.stem}_dets.csv", index=False)
        pd.DataFrame([{"video": v.name, "fps": fps, "frames": f}]).to_csv(out / f"{v.stem}_meta.csv", index=False)
        print(f"{v.name}: {f} frames at {fps:.1f} fps, {len(rows)} boxes")


# ---------------------------------------------------------------- self-test
def selftest():
    rng = np.random.default_rng(0)
    fps, n = 25.0, 25 * 600  # 10 minutes
    events = [(60, 90), (200, 215), (400, 460)]
    present = np.zeros(n, dtype=bool)
    for s, e in events:  # true violations detected in 85% of frames
        idx = np.arange(int(s * fps), int(e * fps))
        present[idx] = rng.random(len(idx)) < 0.85
    flicker = rng.random(n) < 0.02  # 2% single-frame false positives elsewhere
    present |= flicker
    res = []
    for kind, a, b in SETTINGS:
        c = consecutive_filter(present, a) if kind == "consecutive" else k_of_n_filter(present, a, b)
        m = score(alerts_from_confirmed(c, fps), events, n / fps)
        m.update(video="synthetic", cls="NO-Hardhat", setting=f"{kind}-{a}" if kind == "consecutive" else f"{a}-of-{b}")
        res.append(m)
    table = summarise(pd.DataFrame(res))
    print(table.to_string(index=False))
    fa = dict(zip(table.setting, table.false_alarms_per_hour))
    rec = dict(zip(table.setting, table.event_recall))
    assert fa["consecutive-5"] < fa["consecutive-1"], "filter should reduce false alarms"
    assert rec["consecutive-5"] == 1.0, "all synthetic events should still be detected"
    assert consecutive_filter(np.array([1, 1, 0, 1, 1, 1], bool), 3).tolist() == [0, 0, 0, 0, 0, 1]
    assert k_of_n_filter(np.array([1, 0, 1, 0, 1], bool), 3, 5).tolist() == [0, 0, 0, 0, 1]
    print("\nself-test passed")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect")
    d.add_argument("--weights", required=True)
    d.add_argument("--videos", required=True, type=Path)
    d.add_argument("--out", default="dets", type=Path)
    e = sub.add_parser("evaluate")
    e.add_argument("--dets", required=True, type=Path)
    e.add_argument("--gt", required=True, type=Path)
    e.add_argument("--conf", type=float, default=0.40)
    e.add_argument("--cooldown", type=float, default=2.0)
    e.add_argument("--tolerance", type=float, default=1.0)
    e.add_argument("--out", default="temporal_results.csv")
    an = sub.add_parser("analyze")
    an.add_argument("--dets", required=True, type=Path)
    an.add_argument("--conf", type=float, default=0.40)
    an.add_argument("--cooldown", type=float, default=2.0)
    an.add_argument("--out", default="temporal_analysis.csv")
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "detect":
        detect(a.weights, a.videos, a.out)
    elif a.cmd == "evaluate":
        t = evaluate(a.dets, a.gt, a.conf, a.cooldown, a.tolerance)
        t.to_csv(a.out, index=False)
        print(t.to_string(index=False))
    elif a.cmd == "analyze":
        print(analyze(a.dets, a.conf, a.cooldown, a.out).to_string(index=False))
    else:
        selftest()


if __name__ == "__main__":
    main()
