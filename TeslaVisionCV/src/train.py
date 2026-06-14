"""
train.py
========
Fine-tunes a pretrained YOLOv8s model on the TeslaVisionCV dataset
(persons, cars, traffic signals).

Run:
    python src/train.py

Or with custom options:
    python src/train.py --epochs 50 --batch 8 --imgsz 640

Author: Saad Latif, Ahmad Afroz, Muhammad Adeel
Supervisor: Abdullah Soomro
Course: Computer Vision — Islamia University of Bahawalpur
"""

import os
import random
import argparse
import numpy as np
import torch
from pathlib import Path
from ultralytics import YOLO

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_YAML  = BASE_DIR / "dataset" / "dataset.yaml"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 for TeslaVisionCV")
    parser.add_argument("--model",   type=str,   default="yolov8s.pt",
                        help="Pretrained model weights (yolov8n.pt / yolov8s.pt / yolov8m.pt)")
    parser.add_argument("--epochs",  type=int,   default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch",   type=int,   default=16,
                        help="Batch size (reduce to 8 if GPU memory is low)")
    parser.add_argument("--imgsz",   type=int,   default=640,
                        help="Input image size (pixels)")
    parser.add_argument("--lr0",     type=float, default=0.01,
                        help="Initial learning rate")
    parser.add_argument("--device",  type=str,   default="",
                        help="Device: '' = auto, 'cpu', '0' = GPU 0")
    parser.add_argument("--workers", type=int,   default=4,
                        help="DataLoader worker threads")
    parser.add_argument("--resume",  action="store_true",
                        help="Resume training from last checkpoint")
    return parser.parse_args()


def train(args):
    print("=" * 60)
    print("  TeslaVisionCV — YOLOv8 Training")
    print("=" * 60)
    print(f"  Model   : {args.model}")
    print(f"  Epochs  : {args.epochs}")
    print(f"  Batch   : {args.batch}")
    print(f"  ImgSz   : {args.imgsz}")
    print(f"  LR      : {args.lr0}")
    device = args.device if args.device else ("0" if torch.cuda.is_available() else "cpu")
    print(f"  Device  : {device}")
    print("=" * 60)

    # ── Load pretrained YOLOv8 model ─────────────────────────────────────────
    model = YOLO(args.model)

    # ── Training hyperparameters ──────────────────────────────────────────────
    results = model.train(
        data        = str(DATA_YAML),
        epochs      = args.epochs,
        imgsz       = args.imgsz,
        batch       = args.batch,
        lr0         = args.lr0,           # initial learning rate
        lrf         = 0.01,               # final LR = lr0 * lrf (cosine decay)
        momentum    = 0.937,              # SGD momentum
        weight_decay= 0.0005,            # L2 regularisation
        warmup_epochs    = 3,            # warmup epochs
        warmup_momentum  = 0.8,
        warmup_bias_lr   = 0.1,
        box         = 7.5,               # box loss weight
        cls         = 0.5,               # class loss weight
        dfl         = 1.5,               # distribution focal loss weight
        # ── Augmentation ──────────────────────────────────────────────────
        hsv_h       = 0.015,             # HSV hue jitter
        hsv_s       = 0.7,               # HSV saturation jitter
        hsv_v       = 0.4,               # HSV value jitter
        degrees     = 10.0,              # rotation ±degrees
        translate   = 0.1,               # translation fraction
        scale       = 0.5,               # scale gain
        shear       = 0.0,
        perspective = 0.0,
        flipud      = 0.0,               # vertical flip probability
        fliplr      = 0.5,               # horizontal flip probability
        mosaic      = 1.0,               # mosaic augmentation
        mixup       = 0.15,              # mixup augmentation
        copy_paste  = 0.3,               # copy-paste (helps class imbalance)
        # ── Training settings ─────────────────────────────────────────────
        patience    = 20,                # early stopping patience (epochs)
        device      = device,
        workers     = args.workers,
        seed        = SEED,
        resume      = args.resume,
        project     = str(BASE_DIR / "runs"),
        name        = "tesla_vision",
        exist_ok    = True,
        pretrained  = True,
        optimizer   = "SGD",
        verbose     = True,
        save        = True,
        save_period = 10,                # save checkpoint every N epochs
        plots       = True,              # save training plots
        val         = True,              # validate after each epoch
    )

    # ── Copy best weights to models/ ─────────────────────────────────────────
    best_weights = BASE_DIR / "runs" / "tesla_vision" / "weights" / "best.pt"
    if best_weights.exists():
        import shutil
        dst = MODELS_DIR / "tesla_yolov8s_best.pt"
        shutil.copy2(best_weights, dst)
        print(f"\n[DONE] Best weights saved to: {dst}")
    else:
        print("\n[WARN] best.pt not found — check runs/tesla_vision/weights/")

    print(f"\n[RESULTS SUMMARY]")
    print(f"  mAP@0.5     : {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.4f}")
    print(f"  mAP@0.5:0.95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
    print(f"  Precision   : {results.results_dict.get('metrics/precision(B)', 'N/A'):.4f}")
    print(f"  Recall      : {results.results_dict.get('metrics/recall(B)', 'N/A'):.4f}")

    return results


if __name__ == "__main__":
    args = parse_args()
    train(args)
