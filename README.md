# DentalAI View — AI Tooth Decay Detection System

**Live Demo:** https://dentalai-view.onrender.com  
**Health Check:** https://dentalai-view.onrender.com/health

An AI-powered web application that detects and visualizes potential tooth decay regions on dental X-rays using a **Faster R-CNN (ResNet50-FPN)** model optimized with **hybrid INT8 ONNX quantization** (**494 MB → 51.7 MB, 9.1× smaller**, runs smoothly on **free 512 MB RAM tiers** with zero PyTorch runtime overhead).

## Deploy on Render (Free — No Credit Card!)
Click **New → Blueprint** on https://dashboard.render.com and select this repository (`farman868/Tooth-decay-detection-system-using-AI-`). Render reads [`render.yaml`](render.yaml) and deploys automatically!

## Key Features
- **One-click sample X-rays** built in so anyone can test immediately without uploading a file
- Supports **JPG, PNG, WebP, and NRRD** medical image uploads (16 MB limit)
- **Quantized ONNXRuntime engine** (`dental_frcnn_hybrid_fc.onnx`, **51.7 MB**): hybrid INT8 ResNet50 backbone + FC head with FP32 FPN/RPN/ROI heads (~0.2 s load time, ~150 MB idle RAM, ~440 MB peak RAM)
- Adjustable **confidence threshold slider**
- Crisp Pillow-rendered bounding-box annotations with confidence scores and **union decay area %**
- **Downloadable PDF Report** generated with ReportLab (works reliably inside iframes)
- Production-ready **Flask + Waitress + Docker** setup with `/health` endpoint and `render.yaml`

## Tech Stack
- **ML / Computer Vision:** PyTorch & torchvision (training/export), ONNX + ONNXRuntime (INT8 quantized inference), Pillow, NumPy, PyNRRD
- **Backend:** Flask, Waitress, ReportLab
- **Frontend:** HTML, CSS, Materialize CSS
- **Deployment:** Docker, Render Free (`render.yaml`)

## Model Optimization Summary
| Version | File Size | Idle RAM | Peak RAM |
| :--- | :---: | :---: | :---: |
| Original `3.ckpt` (PyTorch + AdamW states) | 494.4 MB | ~1,100 MB | ~1,500 MB |
| Stripped FP32 ONNX | 165.6 MB | ~232 MB | ~558 MB |
| **Hybrid INT8 ONNX (`dental_frcnn_hybrid_fc.onnx`)** | **51.7 MB** | **~150 MB** | **~440 MB** |

*(Original Faster R-CNN reported test mAP: `0.8251`.)*

## Run Locally with Docker
```bash
cd dental_decay_detection1
docker build -t dentalai-view .
docker run -p 10000:10000 -e PORT=10000 dentalai-view
```
Open `http://localhost:10000`.

## Run Locally with Python
```bash
cd dental_decay_detection1
pip install -r requirements.txt
python web.py
```
Open `http://127.0.0.1:10000`.

## Disclaimer
For educational and portfolio demonstration purposes only. Not a medical diagnosis. Always consult a licensed dentist for clinical evaluation.
