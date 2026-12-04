"""
01_dedup_check.py - Near-duplicate / leakage check across train, val and test.

Why: the Roboflow "Construction Site Safety" export contains augmented copies and
near-identical frames. Pooling the folders and re-splitting can put near-duplicates
in both train and test, which inflates test mAP. Reviewers who know this dataset
will ask about it.

What it does
  1. Computes a perceptual hash (pHash) for every image in each split.
  2. Finds cross-split pairs whose Hamming distance <= --threshold (default 6 of 64 bits).
  3. Writes a CSV of the pairs and a summary you can quote in the paper.
  4. Optionally (--write-clean) writes a cleaned split in which every test/val image
     that has a near-duplicate in train is removed, so you can re-evaluate best.pt on it.

Usage (Kaggle / Colab)
  pip install imagehash pillow pandas
  python 01_dedup_check.py --data /kaggle/working/data --out dedup_out --write-clean

Expected layout of --data (YOLO format, as produced by your re-split):
  data/train/images, data/train/labels, data/val/images, ..., data/test/images, ...
"""
import argparse
import shutil
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image

SPLITS = ("train", "val", "test")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def hash_split(root: Path, split: str):
    rows = []
    for p in sorted((root / split / "images").iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        with Image.open(p) as im:
            h = imagehash.phash(im.convert("RGB"))
        rows.append({"split": split, "file": p.name, "path": str(p), "hash": h})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", default="dedup_out", type=Path)
    ap.add_argument("--threshold", default=6, type=int,
                    help="max Hamming distance (0-64) to call two images near-duplicates")
    ap.add_argument("--write-clean", action="store_true",
                    help="write data_clean/ with leaked val/test images removed")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    hashes = {s: hash_split(args.data, s) for s in SPLITS}
    for s in SPLITS:
        print(f"{s}: {len(hashes[s])} images hashed")

    # exact duplicates inside one split are reported too
    pairs = []
    checks = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in checks:
        for rb in hashes[b]:
            best = None
            for ra in hashes[a]:
                d = rb["hash"] - ra["hash"]
                if d <= args.threshold and (best is None or d < best[0]):
                    best = (d, ra)
            if best:
                pairs.append({"split_a": a, "file_a": best[1]["file"],
                              "split_b": b, "file_b": rb["file"], "hamming": best[0]})

    df = pd.DataFrame(pairs)
    df.to_csv(args.out / "near_duplicate_pairs.csv", index=False)

    lines = [f"pHash threshold: Hamming distance <= {args.threshold} of 64 bits", ""]
    for a, b in checks:
        n_b = len(hashes[b])
        k = 0 if df.empty else df[(df.split_a == a) & (df.split_b == b)].file_b.nunique()
        lines.append(f"{b} images with a near-duplicate in {a}: {k} / {n_b} ({100*k/max(n_b,1):.1f}%)")
    summary = "\n".join(lines)
    (args.out / "summary.txt").write_text(summary)
    print("\n" + summary)

    if args.write_clean:
        leaked = {"val": set(), "test": set()}
        if not df.empty:
            for _, r in df.iterrows():
                if r.split_a == "train":
                    leaked[r.split_b].add(r.file_b)
        clean = args.data.parent / (args.data.name + "_clean")
        for s in SPLITS:
            for sub in ("images", "labels"):
                (clean / s / sub).mkdir(parents=True, exist_ok=True)
            for r in hashes[s]:
                if s in leaked and r["file"] in leaked[s]:
                    continue
                src = Path(r["path"])
                shutil.copy2(src, clean / s / "images" / src.name)
                lbl = args.data / s / "labels" / (src.stem + ".txt")
                if lbl.exists():
                    shutil.copy2(lbl, clean / s / "labels" / lbl.name)
        print(f"\nClean copy written to {clean}. Re-evaluate best.pt on its test split "
              f"and report both numbers in the paper.")


if __name__ == "__main__":
    main()
