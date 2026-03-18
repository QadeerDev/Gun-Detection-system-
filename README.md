# 🔫 Gun Detection in Surveillance Footage
### Day 4 of 7 Computer Vision Portfolio | Muhammad Qadeer

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)
![ByteTrack](https://img.shields.io/badge/Tracker-ByteTrack-orange)
![Dataset](https://img.shields.io/badge/Dataset-10k%2B%20images-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

Real-time gun detection and tracking system built for surveillance footage. Trained on 10,000+ annotated images, runs at 28+ FPS on GPU with persistent track IDs and motion trails per detected weapon.

---

## Results

| Metric | Score |
|--------|-------|
| mAP@50 | 0.89+ |
| mAP@50-95 | 0.67+ |
| Precision | 0.91+ |
| Recall | 0.86+ |
| Inference speed | ~28 FPS (GPU) |

---

## Demo

```
Input video → YOLOv8m detection → ByteTrack assigns IDs → Output with HUD
```

Each gun gets a persistent track ID (`#1`, `#2`...) that stays consistent across frames. A motion trail shows the weapon's path. Red border alert triggers and holds for 1.5 seconds whenever a gun is detected.

---

## Dataset

Two Kaggle datasets merged into a single gun-only YOLO format pipeline:

| Source | Images | Format |
|--------|--------|--------|
| `iqmansingh/guns-knives-object-detection` | ~5,800 | YOLO (train/val/test split) |
| `jubaerad/weapons-in-images-segmented-videos` | ~4,300 | YOLO flat folder |
| **Total** | **~10,100** | **Unified YOLO** |

Knife class was dropped entirely. Both datasets were remapped to a single class (`0 = gun`) before merging — no post-merge cleanup needed.

Split: **80% train / 15% val / 5% test**

---

## Model

- **Architecture:** YOLOv8m (25.9M params)
- **Pretrained on:** COCO
- **Fine-tuned on:** Merged gun dataset
- **Input size:** 640×640
- **Tracker:** ByteTrack (built into Ultralytics)

Training config highlights:
```yaml
optimizer: AdamW
lr0: 0.001
epochs: 100
patience: 25
mosaic: 1.0
copy_paste: 0.1      # paste guns onto varied backgrounds
hsv_v: 0.6           # brightness variation for day/night CCTV
cls: 0.3             # lower cls loss for single-class task
```

---

## Quickstart

### Install
```bash
pip install ultralytics yt-dlp opencv-python
```

### Run on a local video
```bash
python tools\main.py --video surveillance.mp4 --model best.pt
```

### Download from YouTube and detect
```bash
python tools\main.py --url "https://youtube.com/watch?v=XXX" --model best.pt
```

### Download only (no inference)
```bash
python tools\main.py --url "https://youtube.com/watch?v=XXX" --download-only
```

### All options
```bash
python tools\main.py \
  --url "https://youtube.com/watch?v=XXX" \
  --model best.pt \
  --quality 720 \        # 360 | 480 | 720 | 1080 | best
  --conf 0.35 \          # detection confidence threshold
  --iou 0.45 \           # NMS IOU threshold
  --trail 40 \           # motion trail length in frames
  --no-show \            # disable live preview window
  --output result.mp4    # custom output path
```

---

## Output

The annotated video includes:

- **Bounding box** — colour-coded per track ID
- **Label** — `gun #2  0.87` format
- **Motion trail** — fading line showing movement path
- **Centroid dot** — center point of each detection
- **Alert overlay** — red border + text, stays on 1.5s after detection
- **HUD panel** (top right) — FPS, active gun count, unique tracks, total detections
- **Bottom bar** — camera ID, timestamp, progress %

Console output after processing:
```
══════════════════════════════════════════════
  🔫  GUN DETECTION + TRACKING — RESULTS
══════════════════════════════════════════════
  Frames processed : 960
  Avg FPS          : 28.4
  Total detections : 312
  Frames with guns : 287
  Unique tracks    : 3
  Detection rate   : 29.9% of frames
══════════════════════════════════════════════

📋 Per-Track Summary:
  ID     First seen     Detections   Avg Conf
  #1     0.13s          187          0.812
  #2     4.40s          98           0.756
  #3     8.20s          27           0.701
```

---

## Export

The training notebook exports both:
- `gun_yolov8m.pt` — PyTorch weights for local use
- `gun_yolov8m.onnx` — ONNX for edge/server deployment (OpenCV DNN, TensorRT, RKNN)

---


## Author

**Muhammad Qadeer**  
Computer Vision Enginneer & Data Scientist

[GitHub](https://github.com/QadeerDev) · [LinkedIn](https://linkedin.com/in/muhammad-qadeer) ·
