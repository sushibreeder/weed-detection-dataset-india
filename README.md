# 🌱 Real-Time Weed Detection Dataset for Indian Field Crops — Kharif 2026

> A from-scratch, labelled computer-vision **dataset** — and the full pipeline that builds it —
> for detecting and segmenting weeds (broadleaf, grassy, sedge) vs. the crop in top-down field
> imagery of Indian field crops. Built to enable **targeted, plant-level weed management** and
> cut blanket herbicide use.

**Stack:** PyTorch · YOLOv8 (CNN) · SAM2 (transformer foundation model) · OpenCV · SAHI · CVAT · Docker · Python

![Weed detection on a field image](docs/img/hero_detection.png)

---

## The problem
There's no good public weed-detection dataset for **Indian field crops**, and blanket herbicide
spraying wastes chemicals because weeds grow in patches, not everywhere. So I'm building a **novel
labelled dataset** (Kharif 2026 season) and the end-to-end pipeline that turns raw field footage
into a deployable model that segments **weeds (broadleaf, grassy, sedge) vs. the crop** — the
foundation for targeted, plant-level weed management.

## What I built (end-to-end)
```
field capture (video + photos)
   -> frame extraction -> quality filtering
   -> annotation (CVAT) -> box -> SAM2 mask
   -> YOLO segmentation training -> evaluation -> backup
```
A config-driven, idempotent, logged pipeline — re-runnable and reproducible at every stage.

## Engineering highlights

### 1 · Model-assisted active-learning labelling (data-centric AI)
Hand-labelling thousands of dense field images is the bottleneck. So I built a loop: **train a
detector -> auto pre-annotate new images -> a human only *corrects* -> retrain.** It cut per-image
labelling time ~40% and *compounds* — correcting ~30 frames measurably improved 36 frames the model
had never seen.

![Model auto-labels that a human then corrects](docs/img/autolabel.png)

### 2 · Bounding box -> SAM2 -> pixel-accurate mask
Labellers draw quick **boxes**; SAM2 (a transformer foundation model) turns each box into a
pixel-accurate **mask** — no slow manual polygon tracing.

![Box (left) to SAM2 mask (right)](docs/img/box_to_mask.png)

### 3 · SAHI / tiled inference for tiny objects
High-resolution field photos (4096 px) lose their tiny seedlings when downscaled for the model. I
diagnosed this small-object recall failure and added **tiled (SAHI) inference** — slicing each image
and detecting at native scale — so even tiny early-stage weeds are caught.

![Tiled inference on a 4096px field photo](docs/img/tiled_inference.png)

### 4 · Reproducible evaluation
Per-class **mAP**, **chronological** train/val/test splits, and versioned datasets — so model
changes are measured honestly across data versions, not eyeballed.

### 5 · MLOps for a distributed team
Self-hosted **CVAT** (Docker) exposed to a **remote labelling team** via a secure tunnel; local
**GPU training (RTX 3090)**; a 3-copy backup policy; and a live, auto-generated **data-progress
tracker** ([STATS.md](STATS.md)) committed to the repo so git history *is* the project log.

## Dataset progress
See **[STATS.md](STATS.md)** — auto-generated, **human-verified** label counts, updated each
session. *Snapshot: 4 sessions · 1,052 frames in CVAT · 338 annotated · 10,245 human-verified
boxes (broadleaf, sedge, grassy, cotton).*

## Tech
`Python` · `PyTorch` · `Ultralytics YOLOv8` · `SAM2` · `OpenCV` · `SAHI` · `CVAT` · `Docker` · `rclone`

---

> **Note:** This page is a project *overview*. The full pipeline code and field data are kept
> private (proprietary, and the data includes collaborators' information). Happy to walk through
> the implementation in detail on request.
