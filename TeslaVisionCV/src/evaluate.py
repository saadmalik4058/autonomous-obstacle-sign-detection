"""
evaluate.py
===========
Evaluates the trained YOLOv8 model on the test set.
Generates:
  - mAP@0.5 and mAP@0.5:0.95
  - Per-class precision, recall, F1
  - Confusion matrix (normalised)
  - Precision-Recall curve
  - Training loss/mAP curves (from training CSV)

Run:
    python src/evaluate.py
    python src/evaluate.py --weights models/tesla_yolov8s_best.pt

Author: Saad Latif, Ahmad Afroz, Muhammad Adeel
Supervisor: Abdullah Soomro
Course: Computer Vision — Islamia University of Bahawalpur
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from ultralytics import YOLO
import torch
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_YAML   = BASE_DIR / "dataset" / "dataset.yaml"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CLASS_NAMES = ["person", "car", "traffic_signal"]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate TeslaVisionCV model")
    parser.add_argument("--weights", type=str,
                        default=str(BASE_DIR / "models" / "tesla_yolov8s_best.pt"),
                        help="Path to model weights (.pt)")
    parser.add_argument("--imgsz",  type=int, default=640)
    parser.add_argument("--conf",   type=float, default=0.25,
                        help="Confidence threshold")
    parser.add_argument("--iou",    type=float, default=0.50,
                        help="IoU threshold for mAP")
    parser.add_argument("--device", type=str, default="",
                        help="'' = auto, 'cpu', '0' = GPU")
    return parser.parse_args()


# =============================================================================
# Evaluation
# =============================================================================

def run_evaluation(args):
    print("=" * 60)
    print("  TeslaVisionCV — Model Evaluation")
    print("=" * 60)

    device = args.device if args.device else ("0" if torch.cuda.is_available() else "cpu")
    model  = YOLO(args.weights)

    metrics = model.val(
        data    = str(DATA_YAML),
        imgsz   = args.imgsz,
        conf    = args.conf,
        iou     = args.iou,
        device  = device,
        split   = "test",        # evaluate on test split
        plots   = True,
        save_json = False,
        project = str(RESULTS_DIR),
        name    = "eval",
        exist_ok= True,
        verbose = True,
    )
    return metrics


# =============================================================================
# Confusion Matrix Plot
# =============================================================================

def plot_confusion_matrix(metrics):
    """Plots a normalised confusion matrix from YOLO validation results."""
    try:
        cm = metrics.confusion_matrix.matrix  # shape (nc+1, nc+1)
        # Exclude background class (last row/col)
        cm = cm[:len(CLASS_NAMES), :len(CLASS_NAMES)]
        # Normalise rows to percentages
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm  = np.divide(cm, row_sums, where=row_sums != 0) * 100

        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(
            cm_norm, annot=True, fmt=".1f", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            linewidths=0.5, ax=ax, vmin=0, vmax=100,
            cbar_kws={"label": "Percentage (%)"}
        )
        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("True Label", fontsize=12)
        ax.set_title("Figure 6: Normalised Confusion Matrix — Test Set", fontsize=13, fontweight="bold")
        plt.tight_layout()
        out = RESULTS_DIR / "confusion_matrix.png"
        fig.savefig(out, dpi=150)
        plt.close()
        print(f"[PLOT] Confusion matrix saved to {out}")
    except Exception as e:
        print(f"[WARN] Could not plot confusion matrix: {e}")


# =============================================================================
# Training Curve Plot (reads CSV from training run)
# =============================================================================

def plot_training_curves():
    """Reads results.csv from the training run and plots loss & mAP curves."""
    csv_path = BASE_DIR / "runs" / "tesla_vision" / "results.csv"
    if not csv_path.exists():
        print(f"[WARN] Training results CSV not found at {csv_path}")
        return

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Loss curve ───────────────────────────────────────────────────────────
    ax = axes[0]
    if "train/box_loss" in df.columns:
        ax.plot(df["epoch"], df["train/box_loss"], label="Train Box Loss", color="#1a1a2e")
        ax.plot(df["epoch"], df["val/box_loss"],   label="Val Box Loss",   color="#e63946", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Figure 4: Training & Validation Loss vs Epoch", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)

    # ── mAP curve ────────────────────────────────────────────────────────────
    ax = axes[1]
    if "metrics/mAP50(B)" in df.columns:
        ax.plot(df["epoch"], df["metrics/mAP50(B)"],       label="mAP@0.5",      color="#1a1a2e")
        ax.plot(df["epoch"], df["metrics/mAP50-95(B)"],    label="mAP@0.5:0.95", color="#457b9d", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP")
    ax.set_title("Figure 5: mAP vs Epoch", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out = RESULTS_DIR / "training_curves.png"
    fig.savefig(out, dpi=150)
    plt.close()
    print(f"[PLOT] Training curves saved to {out}")


# =============================================================================
# Per-class summary table
# =============================================================================

def print_results_table(metrics):
    """Prints a formatted per-class results table."""
    print("\n" + "=" * 60)
    print("  PER-CLASS RESULTS")
    print("=" * 60)
    print(f"{'Class':<18} {'Precision':>10} {'Recall':>10} {'F1':>8} {'mAP@0.5':>10}")
    print("-" * 60)

    try:
        prec   = metrics.box.p          # per-class precision array
        rec    = metrics.box.r          # per-class recall array
        maps   = metrics.box.ap50       # per-class AP@0.5 array
        f1s    = 2 * prec * rec / (prec + rec + 1e-9)

        for i, name in enumerate(CLASS_NAMES):
            print(f"{name:<18} {prec[i]:>10.3f} {rec[i]:>10.3f} {f1s[i]:>8.3f} {maps[i]:>10.3f}")

        print("-" * 60)
        print(f"{'MEAN (all classes)':<18} "
              f"{metrics.box.mp:>10.3f} "
              f"{metrics.box.mr:>10.3f} "
              f"{'—':>8} "
              f"{metrics.box.map50:>10.3f}")
        print(f"\n  mAP@0.5:0.95 = {metrics.box.map:.4f}")
    except Exception as e:
        print(f"[WARN] Could not extract per-class metrics: {e}")

    print("=" * 60)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    args    = parse_args()
    metrics = run_evaluation(args)
    print_results_table(metrics)
    plot_confusion_matrix(metrics)
    plot_training_curves()
    print(f"\n[DONE] All results saved to: {RESULTS_DIR}")
