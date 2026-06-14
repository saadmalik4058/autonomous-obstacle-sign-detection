"""
preprocess.py
=============
Downloads COCO (persons + cars) and GTSRB (traffic signs) datasets,
filters the relevant classes, converts labels to YOLO format,
and splits into train / val / test sets.

Run:
    python src/preprocess.py

Author: Saad Latif, Ahmad Afroz, Muhammad Adeel
Supervisor: Abdullah Soomro
Course: Computer Vision — Islamia University of Bahawalpur
"""

import os
import shutil
import random
import json
import yaml
import numpy as np
from pathlib import Path
from tqdm import tqdm
import urllib.request
import zipfile

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "dataset"
RAW_DIR    = DATA_DIR / "raw"
IMAGES_DIR = DATA_DIR / "images"
LABELS_DIR = DATA_DIR / "labels"

for split in ["train", "val", "test"]:
    (IMAGES_DIR / split).mkdir(parents=True, exist_ok=True)
    (LABELS_DIR / split).mkdir(parents=True, exist_ok=True)

# ── Class Mapping ─────────────────────────────────────────────────────────────
# Our 3 classes  →  index
CLASS_MAP = {
    "person":         0,
    "car":            1,
    "traffic_signal": 2,
}

# COCO category IDs that map to our classes
COCO_ID_TO_CLASS = {
    1:  "person",   # COCO: person
    3:  "car",      # COCO: car
    10: "traffic_signal",  # COCO: traffic light
}

# ── Split ratios ──────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# TEST_RATIO  = 0.15  (remainder)


# =============================================================================
# STEP 1 — Download COCO 2017 val annotations (lightweight for demo)
# =============================================================================

def download_coco_annotations():
    """Downloads COCO 2017 val annotations JSON (~241 MB unzipped)."""
    ann_dir = RAW_DIR / "coco_annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    ann_file = ann_dir / "instances_val2017.json"

    if ann_file.exists():
        print("[COCO] Annotations already downloaded.")
        return ann_file

    url = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    zip_path = RAW_DIR / "coco_annotations.zip"
    print("[COCO] Downloading annotations (this may take a few minutes)...")
    urllib.request.urlretrieve(url, zip_path)

    print("[COCO] Extracting...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extract("annotations/instances_val2017.json", RAW_DIR / "coco_annotations")
    zip_path.unlink()
    return ann_file


def convert_coco_bbox_to_yolo(img_w, img_h, bbox):
    """Converts COCO [x,y,w,h] (top-left origin) → YOLO [cx,cy,w,h] normalised."""
    x, y, w, h = bbox
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    # Clamp to [0, 1]
    cx, cy = min(max(cx, 0), 1), min(max(cy, 0), 1)
    nw, nh = min(max(nw, 0), 1), min(max(nh, 0), 1)
    return cx, cy, nw, nh


def prepare_coco_labels(ann_file: Path, out_label_dir: Path, max_images=6000):
    """
    Parses COCO annotations and writes YOLO .txt label files.
    Only keeps images that contain at least one of our 3 target classes.
    Returns list of image_ids used.
    """
    print("[COCO] Parsing annotations...")
    with open(ann_file) as f:
        coco = json.load(f)

    # Build lookup: image_id → image info
    id_to_img = {img["id"]: img for img in coco["images"]}

    # Build lookup: image_id → list of relevant annotations
    img_to_anns = {}
    for ann in coco["annotations"]:
        cat_id = ann["category_id"]
        if cat_id not in COCO_ID_TO_CLASS:
            continue
        iid = ann["image_id"]
        img_to_anns.setdefault(iid, []).append(ann)

    # Filter to images with at least one relevant annotation
    valid_ids = [iid for iid, anns in img_to_anns.items() if len(anns) > 0]
    random.shuffle(valid_ids)
    valid_ids = valid_ids[:max_images]

    out_label_dir.mkdir(parents=True, exist_ok=True)
    kept = []

    for iid in tqdm(valid_ids, desc="[COCO] Writing labels"):
        img_info = id_to_img[iid]
        img_w, img_h = img_info["width"], img_info["height"]
        file_name = img_info["file_name"]  # e.g. "000000001234.jpg"

        lines = []
        for ann in img_to_anns[iid]:
            cls_name = COCO_ID_TO_CLASS[ann["category_id"]]
            cls_idx  = CLASS_MAP[cls_name]
            cx, cy, nw, nh = convert_coco_bbox_to_yolo(img_w, img_h, ann["bbox"])
            if nw > 0 and nh > 0:
                lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        if lines:
            label_file = out_label_dir / (Path(file_name).stem + ".txt")
            label_file.write_text("\n".join(lines))
            kept.append(file_name)

    print(f"[COCO] Kept {len(kept)} images with relevant annotations.")
    return kept


# =============================================================================
# STEP 2 — GTSRB traffic sign labels (Kaggle)
# =============================================================================

def prepare_gtsrb_instructions():
    """
    GTSRB is best downloaded via Kaggle CLI.
    This function prints the commands the user should run.
    """
    print("""
[GTSRB] To download the German Traffic Sign dataset, run:

    pip install kaggle
    kaggle datasets download -d meowmeowmeow/gtsrb-german-traffic-sign
    unzip gtsrb-german-traffic-sign.zip -d dataset/raw/gtsrb/

Then re-run this script — it will detect the GTSRB folder automatically.
""")


def prepare_gtsrb_labels(gtsrb_dir: Path, out_label_dir: Path):
    """
    Converts GTSRB images to YOLO format.
    All GTSRB images are treated as class 2 (traffic_signal).
    Bounding box = full image (cx=0.5, cy=0.5, w=1.0, h=1.0).
    """
    if not gtsrb_dir.exists():
        prepare_gtsrb_instructions()
        return []

    image_files = list(gtsrb_dir.rglob("*.png")) + list(gtsrb_dir.rglob("*.jpg"))
    random.shuffle(image_files)
    image_files = image_files[:3500]  # cap at 3500

    out_label_dir.mkdir(parents=True, exist_ok=True)
    kept = []

    for img_path in tqdm(image_files, desc="[GTSRB] Writing labels"):
        label_file = out_label_dir / (img_path.stem + ".txt")
        # Full-image bounding box for traffic signal class
        label_file.write_text("2 0.500000 0.500000 1.000000 1.000000")
        kept.append(str(img_path))

    print(f"[GTSRB] Prepared {len(kept)} traffic sign images.")
    return kept


# =============================================================================
# STEP 3 — Split into train / val / test
# =============================================================================

def split_dataset(file_list, label_src_dir, img_src_dir=None):
    """
    Splits a file list into train/val/test and copies label files
    to the appropriate dataset/labels/{split}/ folder.
    Image copying is skipped if img_src_dir is None (COCO images
    are downloaded on-the-fly during training by Ultralytics).
    """
    n = len(file_list)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    splits = {
        "train": file_list[:n_train],
        "val":   file_list[n_train:n_train + n_val],
        "test":  file_list[n_train + n_val:],
    }

    for split, files in splits.items():
        for f in files:
            stem = Path(f).stem
            src_label = label_src_dir / (stem + ".txt")
            dst_label = LABELS_DIR / split / (stem + ".txt")
            if src_label.exists():
                shutil.copy2(src_label, dst_label)
            if img_src_dir:
                src_img = Path(f)
                if src_img.exists():
                    shutil.copy2(src_img, IMAGES_DIR / split / src_img.name)

    for split, files in splits.items():
        print(f"  {split:5s}: {len(files)} samples")


# =============================================================================
# STEP 4 — Write dataset.yaml for Ultralytics YOLO
# =============================================================================

def write_dataset_yaml():
    cfg = {
        "path":  str(DATA_DIR),
        "train": "images/train",
        "val":   "images/val",
        "test":  "images/test",
        "nc":    3,
        "names": ["person", "car", "traffic_signal"],
    }
    yaml_path = DATA_DIR / "dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    print(f"[YAML] Dataset config written to {yaml_path}")
    return yaml_path


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  TeslaVisionCV — Dataset Preparation")
    print("=" * 60)

    # --- COCO ---
    ann_file = download_coco_annotations()
    coco_label_dir = RAW_DIR / "coco_labels"
    coco_files = prepare_coco_labels(ann_file, coco_label_dir, max_images=6000)

    print("\n[SPLIT] COCO files →")
    split_dataset(coco_files, coco_label_dir)

    # --- GTSRB ---
    gtsrb_dir = RAW_DIR / "gtsrb"
    gtsrb_label_dir = RAW_DIR / "gtsrb_labels"
    gtsrb_files = prepare_gtsrb_labels(gtsrb_dir, gtsrb_label_dir)

    if gtsrb_files:
        print("\n[SPLIT] GTSRB files →")
        split_dataset(gtsrb_files, gtsrb_label_dir, img_src_dir=gtsrb_dir)

    # --- YAML ---
    write_dataset_yaml()

    print("\n[DONE] Dataset preparation complete!")
    print(f"  Images  → {IMAGES_DIR}")
    print(f"  Labels  → {LABELS_DIR}")
    print(f"  Config  → {DATA_DIR / 'dataset.yaml'}")
