# TeslaVisionCV — Autonomous Obstacle & Traffic Sign Detection

**Computer Vision Course Project**
Islamia University of Bahawalpur

**Group:** Saad Latif (F23BDOCS1M01214) | Ahmad Afroz (F23BDOCS1M01209) | Muhammad Adeel (F23BDOCS1M01196)
**Supervisor:** Abdullah Soomro

---

## Project Overview
This project implements a YOLOv8-based real-time object detection system that detects:
- **Persons** (pedestrians)
- **Cars** (vehicles)
- **Traffic Signals** (traffic lights & signs)

---

## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset
```bash
python src/preprocess.py
```

### 3. Train the Model
```bash
python src/train.py
```

### 4. Evaluate
```bash
python src/evaluate.py
```

### 5. Run Inference on an Image or Video
```bash
python src/predict.py --source your_image.jpg
python src/predict.py --source your_video.mp4
```

---

## Folder Structure
```
TeslaVisionCV/
├── dataset/          ← images and YOLO label .txt files
├── models/           ← saved model weights (.pt files)
├── notebooks/        ← Jupyter/Colab notebooks
├── src/
│   ├── preprocess.py ← dataset download & preparation
│   ├── train.py      ← YOLOv8 training script
│   ├── evaluate.py   ← mAP, confusion matrix, metrics
│   └── predict.py    ← inference on images/video
├── results/          ← plots, confusion matrices, outputs
├── requirements.txt
└── README.md
```

---

## Random Seed
All experiments use **seed = 42** for reproducibility.
