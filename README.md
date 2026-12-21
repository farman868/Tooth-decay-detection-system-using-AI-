# DentalAI View — AI Tooth Decay Detection System

**Live Demo:** https://dentalai-view-455641172649.us-central1.run.app  
**Health Check:** https://dentalai-view-455641172649.us-central1.run.app/health

An AI-powered web application that detects and visualizes potential tooth decay regions on dental X-rays using a **Faster R-CNN (ResNet50-FPN)** model trained on dental radiographs, deployed as a Docker container on **Google Cloud Run**.

## Key Features
- **One-click sample X-rays** built in so anyone can test the model immediately without uploading a file
- Supports **JPG, PNG, WebP, and NRRD** medical image uploads (16 MB limit)
- **Standalone PyTorch + torchvision loader** (no PyTorch Lightning dependency at inference time, auto-detects class count & architecture, CPU-safe)
- Adjustable **confidence threshold slider**
- Crisp RGB bounding-box annotations with confidence scores and **union decay area %** (prevents overlapping boxes from inflating area > 100%)
- **Downloadable PDF Report** generated with ReportLab (works reliably even inside iframes via token-based report lookup)
- Production-ready **Flask + Waitress + Docker** setup with background model warm-up and `/health` endpoint

## Tech Stack
- **ML / Computer Vision:** PyTorch, torchvision (`fasterrcnn_resnet50_fpn`), OpenCV (headless), Pillow, NumPy, PyNRRD
- **Backend:** Flask, Waitress, ReportLab
- **Frontend:** HTML, CSS, Materialize CSS
- **Deployment:** Docker, Google Cloud Run (`us-central1`, 2 vCPU, 2 GiB RAM, scales to zero)

## Model Weights
The trained Faster R-CNN checkpoint (`3.ckpt`, ~471 MB) is excluded from Git via `.gitignore` due to GitHub's 100 MB file size limit. Place `3.ckpt` inside `dental_decay_detection1/` before running locally or building the Docker image.

*(Reported test mAP: `0.8251` on the Faster R-CNN bitewing/dental decay dataset.)*

## Run Locally with Docker
```bash
cd dental_decay_detection1
docker build -t dentalai-view .
docker run -p 8080:8080 -e PORT=8080 dentalai-view
```
Then open `http://localhost:8080`.

## Run Locally with Python
```bash
cd dental_decay_detection1
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
pip install -r requirements.txt
PORT=5000 python web.py
```
Then open `http://127.0.0.1:5000`.

## Deploy to Google Cloud Run
```bash
cd dental_decay_detection1
gcloud run deploy dentalai-view \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --port 8080 \
  --memory 2Gi \
  --cpu 2 \
  --min-instances 0 \
  --max-instances 1 \
  --timeout 120
```

## Disclaimer
For educational and portfolio demonstration purposes only. Not a medical diagnosis. Always consult a licensed dentist for clinical evaluation.
