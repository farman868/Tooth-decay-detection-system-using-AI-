import base64
import html
import io
import logging
import os
import secrets
import tempfile
import textwrap
import threading
from collections import OrderedDict
from datetime import datetime, timezone

import nrrd
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file, session
from PIL import Image, ImageDraw, ImageFont
from waitress import serve

from smart_infer import get_model_status, load_model, smart_decay_infer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "dental_frcnn_hybrid_fc.onnx"))
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "10000"))

ALLOWED_EXT = {"jpg", "jpeg", "png", "webp", "nrrd"}
SAMPLE_FILES = {
    "tooth-001.jpg": "Panoramic X-Ray 1",
    "tooth-003.jpg": "Panoramic X-Ray 2",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger(__name__)

app = Flask(
    __name__,
    static_folder=os.path.join(BASE_DIR, "static"),
    template_folder=os.path.join(BASE_DIR, "templates"),
)
app.secret_key = os.environ.get("SECRET_KEY", secrets.token_hex(32))
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

# Bounded in-memory report store so PDF downloads work reliably even inside iframes
_REPORTS_LOCK = threading.Lock()
_REPORTS: "OrderedDict[str, dict]" = OrderedDict()
_MAX_REPORTS = 200


def _store_report(payload: dict) -> str:
    token = secrets.token_urlsafe(16)
    with _REPORTS_LOCK:
        _REPORTS[token] = payload
        while len(_REPORTS) > _MAX_REPORTS:
            _REPORTS.popitem(last=False)
    return token


def _get_report(token: str):
    if not token:
        return None
    with _REPORTS_LOCK:
        return _REPORTS.get(token)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def _encode_jpeg_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def read_uploaded_image(file_storage) -> Image.Image:
    """Return a PIL.Image from an uploaded FileStorage (supports standard images and .nrrd)."""
    filename = getattr(file_storage, "filename", "") or ""
    ext = filename.rsplit(".", 1)[1].lower() if "." in filename else ""

    if ext == "nrrd":
        tmp_name = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".nrrd", delete=False) as tmp:
                tmp.write(file_storage.read())
                tmp.flush()
                tmp_name = tmp.name

            pixels, _ = nrrd.read(tmp_name)
            pixels = np.asarray(pixels, dtype=np.float32)
            p_min, p_max = float(pixels.min()), float(pixels.max())
            if p_max > p_min:
                pixels = (pixels - p_min) / (p_max - p_min) * 255.0
            else:
                pixels = np.zeros_like(pixels)
            pixels = pixels.squeeze().astype(np.uint8)

            if pixels.ndim == 2:
                return Image.fromarray(pixels).convert("RGB")
            if pixels.ndim == 3:
                if pixels.shape[0] in (1, 3) and pixels.shape[0] != pixels.shape[-1]:
                    pixels = np.moveaxis(pixels, 0, -1)
                if pixels.shape[-1] == 1:
                    pixels = pixels[:, :, 0]
                return Image.fromarray(pixels).convert("RGB")
            raise ValueError(f"Unsupported NRRD array shape: {pixels.shape}")
        finally:
            if tmp_name and os.path.exists(tmp_name):
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass
    else:
        try:
            file_storage.stream.seek(0)
        except Exception:
            pass
        img = Image.open(file_storage.stream if hasattr(file_storage, "stream") else file_storage)
        return img.convert("RGB")


def _parse_threshold(raw_val) -> float:
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return 0.30
    return max(0.10, min(0.95, val))


@app.route("/health")
def health():
    status = get_model_status()
    return jsonify({"status": "ok", "model": status}), 200


@app.route("/", methods=["GET", "POST"])
def index():
    threshold = _parse_threshold(request.form.get("threshold", 0.30))
    samples = [{"file": k, "label": v} for k, v in SAMPLE_FILES.items()]

    if request.method == "GET":
        return render_template("index.html", samples=samples, threshold=f"{threshold:.2f}")

    try:
        selected_sample = (request.form.get("sample") or "").strip()
        source_label = ""

        if selected_sample:
            if selected_sample not in SAMPLE_FILES:
                return render_template(
                    "index.html",
                    samples=samples,
                    threshold=f"{threshold:.2f}",
                    message="Invalid sample image selected.",
                    message_type="error",
                )
            sample_path = os.path.join(app.static_folder, "samples", selected_sample)
            if not os.path.isfile(sample_path):
                return render_template(
                    "index.html",
                    samples=samples,
                    threshold=f"{threshold:.2f}",
                    message="Sample image file not found on server.",
                    message_type="error",
                )
            img = Image.open(sample_path).convert("RGB")
            source_label = SAMPLE_FILES[selected_sample]
        else:
            if "file" not in request.files:
                return render_template(
                    "index.html",
                    samples=samples,
                    threshold=f"{threshold:.2f}",
                    message="Please choose an X-ray image or click a sample below.",
                    message_type="error",
                )
            file = request.files["file"]
            if not file or file.filename == "":
                return render_template(
                    "index.html",
                    samples=samples,
                    threshold=f"{threshold:.2f}",
                    message="No file selected. Please choose an X-ray image.",
                    message_type="error",
                )
            if not allowed_file(file.filename):
                return render_template(
                    "index.html",
                    samples=samples,
                    threshold=f"{threshold:.2f}",
                    message="Unsupported file type. Upload JPG, PNG, WebP, or NRRD.",
                    message_type="error",
                )
            img = read_uploaded_image(file)
            source_label = file.filename

        image_data_orig = _encode_jpeg_b64(img)
        image_data_np = np.array(img)

        pred_np, decay_percent, advice_text, detections = smart_decay_infer(
            image_data_np, CKPT_PATH, threshold=threshold
        )
        image_data_pred = _encode_jpeg_b64(Image.fromarray(pred_np.astype(np.uint8)))

        report_payload = {
            "source_label": source_label,
            "decay_percent": float(decay_percent),
            "advice_text": str(advice_text),
            "detections": detections,
            "threshold": float(threshold),
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        }
        report_id = _store_report(report_payload)
        session["report_id"] = report_id

        return render_template(
            "index.html",
            samples=samples,
            threshold=f"{threshold:.2f}",
            message=f"Analysis complete for {source_label}",
            message_type="success",
            image_data_orig=image_data_orig,
            image_data=image_data_pred,
            decay_percent=f"{decay_percent:.2f}",
            advice_text=advice_text,
            detections=detections,
            report_id=report_id,
            has_results=True,
        )
    except Exception as exc:
        log.exception("Error while processing image")
        return render_template(
            "index.html",
            samples=samples,
            threshold=f"{threshold:.2f}",
            message=f"Analysis error: {exc}",
            message_type="error",
        )


@app.route("/download_report")
def download_report():
    token = request.args.get("id") or session.get("report_id", "")
    report = _get_report(token) or {
        "source_label": "Dental X-ray",
        "decay_percent": 0.0,
        "advice_text": "No analysis data found. Please run an analysis first.",
        "detections": [],
        "threshold": 0.30,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }

    decay_percent = float(report["decay_percent"])
    advice_text = str(report["advice_text"])
    detections = report.get("detections", [])
    source_label = str(report.get("source_label", "Dental X-ray"))
    timestamp = str(report.get("timestamp", ""))
    threshold = float(report.get("threshold", 0.30))
    doctor_path = os.path.join(app.static_folder, "doctor.webp")

    buf = io.BytesIO()
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.utils import ImageReader
        from reportlab.pdfgen import canvas as pdf_canvas
        from reportlab.platypus import Paragraph

        c = pdf_canvas.Canvas(buf, pagesize=A4)
        width, height = A4

        if os.path.isfile(doctor_path):
            try:
                doc_rgb = Image.open(doctor_path).convert("RGB")
                img_buf = io.BytesIO()
                doc_rgb.save(img_buf, format="PNG")
                img_buf.seek(0)
                c.drawImage(
                    ImageReader(img_buf),
                    40,
                    height - 115,
                    width=72,
                    height=72,
                    preserveAspectRatio=True,
                )
            except Exception:
                pass

        c.setFont("Helvetica-Bold", 20)
        c.setFillColor(colors.HexColor("#1e3a8a"))
        c.drawString(128, height - 62, "DentalAI View — Analysis Report")

        c.setFont("Helvetica", 10)
        c.setFillColor(colors.HexColor("#475569"))
        c.drawString(128, height - 80, f"Generated: {timestamp}")
        c.drawString(128, height - 96, f"Input: {source_label[:65]}  |  Confidence Threshold: {threshold:.2f}")

        c.setStrokeColor(colors.HexColor("#cbd5e1"))
        c.line(40, height - 128, width - 40, height - 128)

        y = height - 160
        c.setFillColor(colors.black)
        c.setFont("Helvetica-Bold", 13)
        c.drawString(40, y, "Summary")
        y -= 22

        c.setFont("Helvetica", 11)
        c.drawString(40, y, f"Detected Regions: {len(detections)}")
        y -= 18
        c.drawString(40, y, f"Estimated Decay Area: {decay_percent:.2f}% of image")
        y -= 26

        styles = getSampleStyleSheet()
        advice_para = Paragraph(
            f"<b>Recommendation:</b> {html.escape(advice_text)}",
            styles["Normal"],
        )
        aw, ah = advice_para.wrap(width - 80, 200)
        advice_para.drawOn(c, 40, y - ah)
        y -= ah + 28

        if detections:
            c.setFont("Helvetica-Bold", 12)
            c.drawString(40, y, "Detected Regions")
            y -= 18
            c.setFont("Helvetica-Bold", 10)
            c.drawString(45, y, "Region")
            c.drawString(125, y, "Confidence")
            c.drawString(225, y, "Box Area %")
            c.drawString(325, y, "Coordinates (x1, y1, x2, y2)")
            y -= 14
            c.line(40, y + 8, width - 40, y + 8)
            c.setFont("Helvetica", 10)
            for det in detections[:20]:
                if y < 90:
                    break
                bx = det["box"]
                c.drawString(45, y, f"Decay #{det['id']}")
                c.drawString(125, y, f"{det['confidence']:.1f}%")
                c.drawString(225, y, f"{det['area_pct']:.2f}%")
                c.drawString(325, y, f"({bx[0]}, {bx[1]}, {bx[2]}, {bx[3]})")
                y -= 16

        disclaimer = Paragraph(
            "<b>Disclaimer:</b> This report is generated by an AI research prototype (Faster R-CNN ResNet50-FPN) "
            "for educational and demonstration purposes only. It is not a medical diagnosis. "
            "Always consult a licensed dentist for clinical evaluation.",
            styles["Normal"],
        )
        _, dh = disclaimer.wrap(width - 80, 120)
        c.setStrokeColor(colors.HexColor("#e2e8f0"))
        c.line(40, 40 + dh + 12, width - 40, 40 + dh + 12)
        disclaimer.drawOn(c, 40, 40)

        c.showPage()
        c.save()
        buf.seek(0)
        return send_file(
            buf,
            as_attachment=True,
            download_name="dental_report.pdf",
            mimetype="application/pdf",
        )
    except Exception:
        log.exception("ReportLab PDF generation failed; using Pillow fallback")
        page = Image.new("RGB", (595, 842), "white")
        draw = ImageDraw.Draw(page)
        font = ImageFont.load_default()
        y = 40
        for line in [
            "DentalAI View - Analysis Report",
            f"Generated: {timestamp}",
            f"Input: {source_label}",
            f"Detected Regions: {len(detections)}",
            f"Decay Area: {decay_percent:.2f}%",
            "",
            "Recommendation:",
        ] + textwrap.wrap(advice_text, width=72):
            draw.text((40, y), line, fill="black", font=font)
            y += 18
        page.save(buf, format="PDF")
        buf.seek(0)
        return send_file(
            buf,
            as_attachment=True,
            download_name="dental_report.pdf",
            mimetype="application/pdf",
        )


def _warmup_model():
    try:
        load_model(CKPT_PATH)
    except Exception:
        log.warning("Model warm-up failed; will retry on first request.")


if __name__ == "__main__":
    if os.environ.get("PRELOAD_MODEL", "1") == "1":
        threading.Thread(target=_warmup_model, daemon=True).start()
    log.info("Starting DentalAI server on http://%s:%s", HOST, PORT)
    serve(app, host=HOST, port=PORT, threads=2)
