"""
02_baselines.py - Same-split baseline comparison (reviewer request #2).

Trains several detectors on exactly the same data.yaml, budget and seed as your
YOLO11m run, evaluates them on the held-out test split, and measures batch-1
latency (the number that matters for a live camera stream).

Usage (Kaggle, 2x T4):
  pip install -U ultralytics
  python 02_baselines.py --data /kaggle/working/data.yaml --hours 0.70 --device 0,1

Outputs: baselines_out/baselines.csv  (paste into Table "Baseline comparison")
         baselines_out/<model>/...    (Ultralytics run folders)

Tip: if the Kaggle session limit is a problem, run one model per session with
     --models yolo11s.pt and merge the CSVs afterwards.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ultralytics import RTDETR, YOLO

DEFAULT_MODELS = ["yolov8m.pt", "yolov10m.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "rtdetr-l.pt"]


def batch1_latency(weights: str, img_dir: Path, n: int = 200, half: bool = True, device: str = "0"):
    """Median end-to-end latency (pre + inference + NMS) at batch size 1 on one GPU."""
    model = RTDETR(weights) if "rtdetr" in Path(weights).name else YOLO(weights)
    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])[:n]
    for p in imgs[:10]:  # warm-up
        model.predict(str(p), imgsz=640, half=half, device=device, verbose=False)
    times = []
    for p in imgs:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.predict(str(p), imgsz=640, half=half, device=device, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    ms = float(np.median(times))
    return ms, 1000.0 / ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--test-images", default=None, type=Path,
                    help="test/images folder for the latency benchmark (defaults to <data dir>/test/images)")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--hours", type=float, default=0.70)
    ap.add_argument("--device", default="0,1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="baselines_out")
    args = ap.parse_args()

    test_imgs = args.test_images or Path(args.data).parent / "test" / "images"
    rows = []
    for m in args.models:
        name = Path(m).stem
        is_detr = name.startswith("rtdetr")
        model = RTDETR(m) if is_detr else YOLO(m)
        model.train(data=args.data, imgsz=640, epochs=200, time=args.hours, batch=16 if not is_detr else 8,
                    device=args.device, seed=args.seed, deterministic=True, project=args.out, name=name,
                    exist_ok=True, amp=True, cache=False, close_mosaic=10, patience=100)
        best = Path(args.out) / name / "weights" / "best.pt"
        ev = (RTDETR(str(best)) if is_detr else YOLO(str(best))).val(
            data=args.data, split="test", imgsz=640, half=True, batch=16, device="0",
            project=args.out, name=f"{name}_test", exist_ok=True)
        mdl = (RTDETR(str(best)) if is_detr else YOLO(str(best))).model
        params = sum(x.numel() for x in mdl.parameters())
        try:
            from ultralytics.utils.torch_utils import get_flops
            gflops = get_flops(mdl, 640)
        except Exception:
            gflops = None
        lat_ms, fps = batch1_latency(str(best), test_imgs, device="0")
        p, r = float(ev.box.mp), float(ev.box.mr)
        # map class index -> AP50 (ap50 is ordered by ap_class_index, not by class id)
        ap50_by_cls = {int(c): float(a) for c, a in zip(ev.box.ap_class_index, ev.box.ap50)}
        rows.append({
            "model": name,
            "params_M": round(params / 1e6, 2) if params else None,
            "GFLOPs": round(gflops, 1) if gflops else None,
            "mAP50": round(float(ev.box.map50), 4),
            "mAP50_95": round(float(ev.box.map), 4),
            "precision": round(p, 4),
            "recall": round(r, 4),
            "F1": round(2 * p * r / (p + r + 1e-9), 4),
            "AP50_NO-Hardhat": round(ap50_by_cls.get(2, float("nan")), 4),
            "AP50_NO-SafetyVest": round(ap50_by_cls.get(4, float("nan")), 4),
            "batch1_ms_T4_fp16": round(lat_ms, 2),
            "batch1_FPS": round(fps, 1),
        })
        pd.DataFrame(rows).to_csv(Path(args.out) / "baselines.csv", index=False)
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
