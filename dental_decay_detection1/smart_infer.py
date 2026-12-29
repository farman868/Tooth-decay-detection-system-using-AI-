import gc
import logging
import os
import threading
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

log = logging.getLogger(__name__)

_SESSION = None
_MODEL_LOCK = threading.Lock()
_MODEL_ERROR = None
_MODEL_META: Dict[str, object] = {}


def _load_font(size: int):
    for font_path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        if os.path.isfile(font_path):
            try:
                return ImageFont.truetype(font_path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_model(model_path: str):
    global _SESSION, _MODEL_ERROR, _MODEL_META
    if _SESSION is not None:
        return _SESSION

    with _MODEL_LOCK:
        if _SESSION is not None:
            return _SESSION
        try:
            if not os.path.isfile(model_path):
                raise FileNotFoundError(f"Model file not found: {model_path}")

            log.info("Loading quantized Faster R-CNN ONNX model from %s", model_path)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.enable_mem_pattern = False
            opts.enable_cpu_mem_arena = False
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

            _SESSION = ort.InferenceSession(
                model_path,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            _MODEL_ERROR = None
            _MODEL_META = {
                "architecture": "fasterrcnn_resnet50_fpn_hybrid_int8_onnx",
                "num_classes": 1,
                "device": "cpu",
                "size_mb": round(os.path.getsize(model_path) / (1024 * 1024), 1),
            }
            log.info("ONNX model loaded successfully: %s", _MODEL_META)
            return _SESSION
        except Exception as exc:
            _MODEL_ERROR = str(exc)
            log.exception("Failed to load ONNX model")
            raise


def get_model_status() -> Dict[str, object]:
    return {
        "loaded": _SESSION is not None,
        "error": _MODEL_ERROR,
        **_MODEL_META,
    }


def _compute_union_decay_percent(boxes: List[List[int]], img_h: int, img_w: int) -> float:
    if not boxes or img_h <= 0 or img_w <= 0:
        return 0.0

    scale = min(1.0, 512.0 / max(img_h, img_w))
    mh = max(1, int(round(img_h * scale)))
    mw = max(1, int(round(img_w * scale)))
    mask = np.zeros((mh, mw), dtype=np.uint8)

    for x1, y1, x2, y2 in boxes:
        sx1 = max(0, min(mw, int(round(x1 * scale))))
        sy1 = max(0, min(mh, int(round(y1 * scale))))
        sx2 = max(0, min(mw, int(round(x2 * scale))))
        sy2 = max(0, min(mh, int(round(y2 * scale))))
        if sx2 > sx1 and sy2 > sy1:
            mask[sy1:sy2, sx1:sx2] = 1

    return float(mask.sum()) / float(mh * mw) * 100.0


def get_advice(decay_percent: float, num_detections: int) -> str:
    if num_detections == 0:
        return "No significant dental decay regions detected. Maintain regular brushing, flossing, and routine check-ups."
    if decay_percent < 2.0:
        return "Minor potential decay regions detected. Schedule a routine dental check-up for clinical confirmation."
    if decay_percent < 5.0:
        return "Moderate potential decay area detected. A dental consultation is advised for further evaluation."
    return "Significant potential decay area detected. Please consult a qualified dentist promptly for diagnosis and treatment."


def _draw_badge(draw: ImageDraw.ImageDraw, text: str, x1: int, y1: int, img_w: int, img_h: int, fill, font):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 6, 4
    bh = th + pad_y * 2
    bw = tw + pad_x * 2

    by2 = y1 if y1 - bh >= 0 else min(img_h, y1 + bh)
    by1 = max(0, by2 - bh)
    bx1 = max(0, min(img_w - bw, x1))
    bx2 = min(img_w, bx1 + bw)

    draw.rectangle([bx1, by1, bx2, by2], fill=fill)
    draw.text((bx1 + pad_x, by1 + pad_y - bbox[1]), text, fill=(255, 255, 255), font=font)


def smart_decay_infer(
    image: np.ndarray,
    model_path: str = "dental_frcnn_hybrid_fc.onnx",
    threshold: float = 0.30,
) -> Tuple[np.ndarray, float, str, List[Dict[str, object]]]:
    """
    Run quantized Faster R-CNN ONNX inference on an RGB or grayscale image array.
    Returns: (annotated_rgb_image, decay_percent, advice_text, detections)
    """
    threshold = float(max(0.05, min(0.95, threshold)))
    session = load_model(model_path)

    if image.ndim == 2:
        image_rgb = np.stack([image, image, image], axis=-1)
    elif image.shape[2] == 4:
        image_rgb = image[:, :, :3]
    else:
        image_rgb = image

    image_rgb = image_rgb.astype(np.uint8)
    original_h, original_w = image_rgb.shape[:2]

    pil_img = Image.fromarray(image_rgb).convert("RGB")
    pil_resized = pil_img.resize((512, 512), resample=Image.BILINEAR)
    arr = np.asarray(pil_resized, dtype=np.float32) / 255.0
    input_tensor = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, 512, 512)

    # Serialize ONNX inference with lock so concurrent requests never double peak RAM on 512 MB tier
    with _MODEL_LOCK:
        raw_boxes, raw_labels, raw_scores = session.run(None, {"image": input_tensor})

    gc.collect()

    mask = raw_scores >= threshold
    scores = raw_scores[mask]
    labels = raw_labels[mask]
    boxes = raw_boxes[mask]

    order = np.argsort(-scores)
    scores = scores[order]
    labels = labels[order]
    boxes = boxes[order]

    img_area = float(original_h * original_w) if original_h > 0 and original_w > 0 else 1.0
    box_color = (239, 68, 68)
    box_thickness = max(2, int(round(max(original_h, original_w) / 360.0)))
    font_size = max(13, min(26, int(round(original_w / 45.0))))
    font = _load_font(font_size)

    draw = ImageDraw.Draw(pil_img)
    scaled_boxes: List[List[int]] = []
    detections: List[Dict[str, object]] = []

    for idx, (box, score, label) in enumerate(zip(boxes, scores, labels), start=1):
        x1, y1, x2, y2 = box
        sx1 = max(0, min(original_w - 1, int(round(x1 * original_w / 512.0))))
        sy1 = max(0, min(original_h - 1, int(round(y1 * original_h / 512.0))))
        sx2 = max(0, min(original_w, int(round(x2 * original_w / 512.0))))
        sy2 = max(0, min(original_h, int(round(y2 * original_h / 512.0))))
        if sx2 <= sx1 or sy2 <= sy1:
            continue

        scaled_boxes.append([sx1, sy1, sx2, sy2])
        area_pct = ((sx2 - sx1) * (sy2 - sy1)) / img_area * 100.0
        conf = float(score)

        detections.append({
            "id": idx,
            "label": int(label),
            "confidence": round(conf * 100.0, 1),
            "box": [sx1, sy1, sx2, sy2],
            "area_pct": round(area_pct, 2),
        })

        draw.rectangle([sx1, sy1, sx2, sy2], outline=box_color, width=box_thickness)
        _draw_badge(draw, f"Decay {idx} ({conf * 100:.0f}%)", sx1, sy1, original_w, original_h, box_color, font)

    decay_percent = _compute_union_decay_percent(scaled_boxes, original_h, original_w)
    advice = get_advice(decay_percent, len(detections))

    summary = f"Detections: {len(detections)} | Decay Area: {decay_percent:.2f}%"
    pill_color = (16, 185, 129) if len(detections) == 0 else (30, 41, 59)
    _draw_badge(draw, summary, 10, 36, original_w, original_h, pill_color, font)

    return np.asarray(pil_img, dtype=np.uint8), decay_percent, advice, detections
