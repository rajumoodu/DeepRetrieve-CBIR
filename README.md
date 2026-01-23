# DeepRetrieve: Content-Based Image Retrieval System

## Overview
DeepRetrieve is a full-stack CBIR platform designed for academic and research purposes. It uses deep learning models (VGG16, ResNet50, MobileNetV2) to extract visual features from images and retrieve similar images from a dataset based on feature similarity.

## Core Features
- **Multi-Model Support**: Switch between VGG16, ResNet50, and MobileNetV2 instantly.
- **Advanced Metrics**: Cosine Similarity and Euclidean Distance.
- **Performance Evaluation**: Built-in calculation of mAP, Precision, and Recall.
- **Modern UI**: Dark-themed, responsive interface using React and Tailwind CSS.
- **Efficient Backend**: FastAPI-powered REST API with persistent feature caching.

## Installation & Setup

### Prerequisites
- Python 3.8+
- TensorFlow
- FastAPI
- Uvicorn

### Running the Application
1. **Activate Virtual Environment** (if not already active):
   ```bash
   venv\Scripts\activate
   ```

2. **Start the Backend Server**:
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```

3. **Launch**:
   Open a browser to `http://localhost:8000`.

## Directory Structure
```
c:/thesis/cbirproject/
├── backend/
│   ├── api/            # API Routes
│   ├── core/           # ML and Search Logic
│   ├── data/           # Features and Uploads
│   ├── templates/      # Frontend HTML
│   └── main.py         # Entry Point
├── dataset/            # Image Database
└── venv/               # Dependencies
```

## How It Works
1. **Feature Extraction**: When you select a model, the system extracts a feature vector (embedding) from the designated layer of the CNN.
2. **Indexing**: The dataset images are processed, and their vectors are saved to `.npy` files for speed.
3. **Retrieval**: A query image is processed through the same model. Its vector is compared against the database using the selected metric (e.g., Cosine Similarity).
4. **Ranking**: Images are ranked by score, and the top K are returned.

## Performance
- **VGG16**: High accuracy, slower inference.
- **MobileNetV2**: Fast inference, good for mobile/web.
- **ResNet50**: Balanced performance.

## Authors
Implemented for Thesis Project.
