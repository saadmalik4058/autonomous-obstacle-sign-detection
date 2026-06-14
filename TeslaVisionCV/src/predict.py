"""
predict.py
==========
Runs inference using the trained YOLOv8 model on:
  - A single image
  - A folder of images
  - A video file
  - A webcam stream (--source 0)

Run:
    python src/predict.py --source path/to/image.jpg
    python src/predict.py --source path/to/video.mp4
    python src/predict.py --source 0          # webcam
    python src/predict.py --source dataset/images/test/

Author: Saad Latif, Ahmad Afroz, Muhammad Adeel
Supervisor: Abdullah Soomro
Course: Computer Vision — Islamia University of Bahawalpur
"""

import argparse
import cv2
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
MODELS_DIR  = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results" / "predictions"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Class configuration ───────────────────────────────────────────────────────
CLASS_NAMES  = ["person", "car", "traffic_signal"]
CLASS_COLORS = {
    0: (0,   255,  80),   # person      → bright green
    1: (30,  144, 255),   # car         → dodger blue
    2: (255,  60,  60),   # traffic sig → red
}


def parse_args():
    parser = argparse.ArgumentParser(description="TeslaVisionCV — Inference")
    parser.add_argument("--source",  type=str,
                        default=str(BASE_DIR / "dataset" / "images" / "test"),
                        help="Image/video path, folder, or webcam index (0)")
    parser.add_argument("--weights", type=str,
                        default=str(MODELS_DIR / "tesla_yolov8s_best.pt"),
                        help="Path to model weights")
    parser.add_argument("--conf",    type=float, default=0.40,
                        help="Confidence threshold (0-1)")
    parser.add_argument("--iou",     type=float, default=0.45,
                        help="NMS IoU threshold")
    parser.add_argument("--imgsz",   type=int,   default=640,
                        help="Inference image size")
    parser.add_argument("--device",  type=str,   default="",
                        help="'' = auto, 'cpu', '0' = GPU")
    parser.add_argument("--show",    action="store_true",
                        help="Display results in a window (requires display)")
    parser.add_argument("--save",    action="store_true", default=True,
                        help="Save annotated output to results/predictions/")
    parser.add_argument("--max_det", type=int,   default=300,
                        help="Maximum detections per image")
    return parser.parse_args()


# =============================================================================
# Draw custom bounding boxes
# =============================================================================

def draw_detections(frame, boxes, class_ids, confs):
    """Draws bounding boxes with Tesla-style labels on a frame."""
    overlay = frame.copy()

    for box, cls_id, conf in zip(boxes, class_ids, confs):
        x1, y1, x2, y2 = map(int, box)
        color  = CLASS_COLORS.get(int(cls_id), (200, 200, 200))
        label  = f"{CLASS_NAMES[int(cls_id)]} {conf:.2f}"

        # Semi-transparent filled rectangle
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        alpha = 0.15
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        # Solid border
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)

        # Label text
        cv2.putText(frame, label, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    return frame


def draw_hud(frame, fps=None, count_dict=None):
    """Draws a HUD overlay showing FPS and detection counts."""
    h, w = frame.shape[:2]
    # Dark top bar
    cv2.rectangle(frame, (0, 0), (w, 38), (20, 20, 40), -1)
    cv2.putText(frame, "TeslaVisionCV — Real-Time Detection",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 230, 255), 1, cv2.LINE_AA)
    if fps:
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 80), 1, cv2.LINE_AA)
    if count_dict:
        y = 65
        for cls_name, count in count_dict.items():
            color = list(CLASS_COLORS.values())[list(CLASS_NAMES).index(cls_name)]
            cv2.putText(frame, f"{cls_name}: {count}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
            y += 22
    return frame


# =============================================================================
# Image inference
# =============================================================================

def predict_images(model, source, args):
    """Runs inference on images (single file or folder)."""
    results = model.predict(
        source   = source,
        conf     = args.conf,
        iou      = args.iou,
        imgsz    = args.imgsz,
        max_det  = args.max_det,
        device   = args.device if args.device else ("0" if torch.cuda.is_available() else "cpu"),
        stream   = True,
        verbose  = False,
    )

    saved_count = 0
    for result in results:
        frame = result.orig_img.copy()
        boxes, cls_ids, confs = [], [], []

        if result.boxes is not None and len(result.boxes):
            boxes   = result.boxes.xyxy.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy()
            confs   = result.boxes.conf.cpu().numpy()

        frame = draw_detections(frame, boxes, cls_ids, confs)

        # Count per class
        count_dict = {n: 0 for n in CLASS_NAMES}
        for c in cls_ids:
            count_dict[CLASS_NAMES[int(c)]] += 1

        frame = draw_hud(frame, count_dict=count_dict)

        if args.show:
            cv2.imshow("TeslaVisionCV", frame)
            cv2.waitKey(0)

        if args.save:
            src_name = Path(result.path).name
            out_path = RESULTS_DIR / f"pred_{src_name}"
            cv2.imwrite(str(out_path), frame)
            saved_count += 1

    print(f"[DONE] {saved_count} predictions saved to {RESULTS_DIR}")
    if args.show:
        cv2.destroyAllWindows()


# =============================================================================
# Video / webcam inference
# =============================================================================

def predict_video(model, source, args):
    """Runs inference on a video file or webcam stream."""
    device = args.device if args.device else ("0" if torch.cuda.is_available() else "cpu")

    # Try to open source as integer (webcam) first, then as file path
    try:
        src = int(source)
    except ValueError:
        src = source

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {source}")
        return

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = RESULTS_DIR / "output_video.mp4"
    writer   = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h)
    )

    import time
    frame_count  = 0
    fps_display  = 0.0
    t_prev       = time.time()

    print(f"[VIDEO] Processing {source} — press Q to quit early.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(
            frame,
            conf    = args.conf,
            iou     = args.iou,
            imgsz   = args.imgsz,
            max_det = args.max_det,
            device  = device,
            verbose = False,
        )

        boxes, cls_ids, confs = [], [], []
        if results[0].boxes is not None and len(results[0].boxes):
            boxes   = results[0].boxes.xyxy.cpu().numpy()
            cls_ids = results[0].boxes.cls.cpu().numpy()
            confs   = results[0].boxes.conf.cpu().numpy()

        frame = draw_detections(frame, boxes, cls_ids, confs)

        count_dict = {n: 0 for n in CLASS_NAMES}
        for c in cls_ids:
            count_dict[CLASS_NAMES[int(c)]] += 1

        frame_count += 1
        if frame_count % 10 == 0:
            t_now       = time.time()
            fps_display = 10 / (t_now - t_prev + 1e-9)
            t_prev      = t_now

        frame = draw_hud(frame, fps=fps_display, count_dict=count_dict)
        writer.write(frame)

        if args.show:
            cv2.imshow("TeslaVisionCV", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    print(f"[DONE] Output video saved to {out_path}")
    print(f"[INFO] Processed {frame_count} frames.")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    args   = parse_args()
    device = args.device if args.device else ("0" if torch.cuda.is_available() else "cpu")
    model  = YOLO(args.weights)

    print("=" * 60)
    print("  TeslaVisionCV — Inference")
    print("=" * 60)
    print(f"  Source  : {args.source}")
    print(f"  Weights : {args.weights}")
    print(f"  Conf    : {args.conf}   IoU: {args.iou}")
    print(f"  Device  : {device}")
    print("=" * 60)

    source = args.source
    # Detect if source is video or webcam
    VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    is_video   = (source.isdigit() or Path(source).suffix.lower() in VIDEO_EXTS)

    if is_video:
        predict_video(model, source, args)
    else:
        predict_images(model, source, args)
