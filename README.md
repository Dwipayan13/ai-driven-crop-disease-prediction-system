---
title: AI Crop Disease Predictor
emoji: 🌱
colorFrom: green
colorTo: emerald
sdk: docker
app_port: 7860
pinned: false
---

# AI-Driven Crop Disease Prediction System

An accessible Flask + TensorFlow web application that identifies **38 plant leaf disease and healthy classes** across **14 crops** (`Apple`, `Blueberry`, `Cherry`, `Corn`, `Grape`, `Orange`, `Peach`, `Pepper`, `Potato`, `Raspberry`, `Soybean`, `Squash`, `Strawberry`, `Tomato`) using a fine-tuned CNN (`models/trained_crop_disease_model.h5`), Test-Time Augmentation (TTA), leaf visual heuristics, and structured agronomy guidance.

## Key Features
- **High-Accuracy Classification**: Stage 2 fine-tuned TensorFlow/Keras model (**97.70% validation accuracy**, **99.83% top-3 accuracy**) with **4-view weighted TTA** (achieving **96.02%** on the 528-image validation benchmark and **90.00%** on challenging `Tomato___Early_blight` samples).
- **Rich Diagnostic Insights**: Causal agent, urgency level, affected plant parts, differential diagnosis clues, top-3 class probabilities, organic management, targeted chemical/biological control, and leaf health telemetry.
- **Accessible Web UI**: Keyboard-navigable Bootstrap interface with skip-to-content link, ARIA live regions, High Contrast mode, Larger Text toggle, Read Aloud (`speechSynthesis`) support, and live camera capture.
- **Safety & Reliability**: Non-leaf/blank image rejection (`NON_LEAF_IMAGE`), crop-type mismatch warnings, and optional SQLite + similarity feature matching (`real_photo_features.pkl`).

## Quick Local Run

```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux/macOS:
# source venv/bin/activate

pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000` in your browser.

## Live Deployment

This application runs a Python/TensorFlow backend, so it requires a Docker/Python host rather than GitHub Pages. A production [`Dockerfile`](Dockerfile), [`render.yaml`](render.yaml), and [`Procfile`](Procfile) are included.

### Option 1: Hugging Face Spaces (Free 16 GB RAM CPU Tier)
1. Create a new **Space** on Hugging Face and choose **Docker -> Blank**.
2. Push this repository to your Space git remote (or sync via GitHub Actions).
3. Hugging Face Spaces reads the YAML header above (`sdk: docker`, `app_port: 7860`) and builds automatically from `Dockerfile`.

### Option 2: Render / Railway / Cloud Run (>= 2 GB RAM Recommended)
- **Render**: Create a **New Blueprint Instance** from this repository (uses [`render.yaml`](render.yaml) and `/health`).
- **Railway / Generic Docker**: Deploy directly using `Dockerfile`; Gunicorn automatically binds to `$PORT` (defaulting to `7860`).

## Optional Environment Variables
- `PORT`: Listening port (defaults to `5000` locally, `7860` in Docker).
- `AI_VISION_API_KEY`: Optional external vision API key for uncertain predictions.
- `ENABLE_HTTPS`: Set `true` for ad-hoc local HTTPS camera testing.
