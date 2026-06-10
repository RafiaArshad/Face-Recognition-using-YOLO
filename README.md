# Image based Facial Recognition System using YOLO and FaceNet

A face recognition system that detects and identifies multiple faces from an image using a hybrid pipeline combining YOLOv8 Face Detection, MediaPipe Face Alignment, FaceNet Embeddings, and KNN Classification.

## Features

* Multi-face detection using YOLO11
* Face alignment with MediaPipe Face Mesh
* Face embedding extraction using FaceNet
* Identity prediction using KNN
* Cosine similarity fallback verification
* GPU acceleration with PyTorch CUDA support
* Annotated output image generation

## Tech Stack

* Python
* OpenCV
* YOLOv8
* FaceNet (facenet-pytorch)
* MediaPipe
* PyTorch
* Scikit-Learn

## Pipeline

Image → Face Detection → Face Alignment → FaceNet Embeddings → KNN/Cosine Similarity → Identity Prediction

## Run

```bash
pip install -r requirements.txt
python ImageRecognition.py
```

## Note
Datasets, embeddings, trained models, and personal images are excluded from this repository for privacy reasons.
