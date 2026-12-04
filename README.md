# Real-Time PPE Compliance Monitoring for Construction Sites

Code, notebooks and trained weights for the paper

> Mital, P., Patel, J., & Kumar N, R. *Real-Time PPE Compliance Monitoring System for Construction Sites Using Computer Vision and Temporal Violation Confirmation.* Submitted to the Journal of Information Technology in Construction (ITcon).

## Contents

| File | Purpose |
|---|---|
| `ITcon_experiments_kaggle.ipynb` | Main notebook. Rebuilds the stratified 80/10/10 split (seed 42), trains YOLO11m, evaluates it on the validation and test splits (with and without TTA), runs the near-duplicate check and trains the baselines. |
| `01_dedup_check.py` | Perceptual-hash (pHash, Hamming distance ≤ 6) check for near-duplicate images across splits. |
| `02_baselines.py` | Trains and evaluates YOLOv8m, YOLO11s and RT-DETR-l on the same split and time budget; measures batch-1 latency. |
| `03_temporal_filter_eval.py` | Runs the detector on video and applies the consecutive-frame temporal confirmation rule (W = 5, 2 s cooldown) and k-of-N variants. |
| `ITcon_video_quick_kaggle.ipynb` | Notebook for running the temporal filter on your own videos. |
| `gt_template.csv` | Template for annotating violation intervals in video (`video,cls,start_s,end_s`). |

The trained weights (`best.pt`) and all result files (`itcon_results.zip`) are attached to the **Releases** page of this repository (tag `v1.0-itcon`).

## Dataset

Construction Site Safety Image Dataset (Roboflow), available on Kaggle:
https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow

Ten classes: Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest, Person, Safety Cone, Safety Vest, machinery, vehicle.

## Reproducing the results

1. Create a Kaggle notebook, choose **File → Import Notebook** and import `ITcon_experiments_kaggle.ipynb`.
2. Add the dataset above as input, and set the accelerator to **GPU T4 x2**.
3. Click **Save Version → Save & Run All**. The full run takes about 3 hours.
4. The results are written to `itcon_results.zip` in the notebook output.

Environment used for the paper: Ultralytics 8.4.220, PyTorch 2.11.0, CUDA 13.0, Python 3.13, 2 × NVIDIA T4.

## Main results (held-out test split, 281 images)

| Model | mAP@0.5 | mAP@0.5:0.95 | AP50 NO-Hardhat | AP50 NO-Safety Vest | FPS (batch 1, T4) |
|---|---|---|---|---|---|
| YOLO11m (ours) | 0.8514 | 0.6101 | 0.8717 | 0.8831 | 59.2 |
| YOLOv8m | 0.8525 | 0.6287 | 0.8647 | 0.8690 | 71.9 |
| YOLO11s | 0.8427 | 0.6133 | 0.8689 | 0.8665 | 75.8 |
| RT-DETR-l | 0.8538 | 0.5891 | 0.8677 | 0.8723 | 23.0 |

## Running the temporal filter on video

```
pip install ultralytics pandas
python 03_temporal_filter_eval.py detect   --weights best.pt --videos videos/ --out dets/
python 03_temporal_filter_eval.py analyze  --dets dets/
python 03_temporal_filter_eval.py evaluate --dets dets/ --gt gt.csv   # needs annotated gt.csv
python 03_temporal_filter_eval.py selftest
```

## Contact

Rajesh Kumar N (corresponding author), Vellore Institute of Technology — rajeshkumar.n@vit.ac.in
