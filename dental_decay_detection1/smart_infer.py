import logging
import os
import threading
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

log = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL = None
_MODEL_LOCK = threading.Lock()
_MODEL_ERROR = None
_MODEL_META: Dict[str, object] = {}


def _extract_model_state_dict(checkpoint) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        raw_sd = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict):
        raw_sd = checkpoint
    else:
        raise ValueError("Unsupported checkpoint format.")

    cleaned = {}
    for k, v in raw_sd.items():
        if k.startswith("model."):
            cleaned[k[len("model."):]] = v
        else:
            cleaned[k] = v
    return cleaned


def _build_and_load(state_dict: Dict[str, torch.Tensor]):
    cls_key = "roi_heads.box_predictor.cls_score.weight"
    if cls_key not in state_dict:
        raise KeyError(f"Missing expected key '{cls_key}' in checkpoint.")

    num_output_classes = int(state_dict[cls_key].shape[0])  # includes background

    errors = []
    for arch_name, builder in (
        ("fasterrcnn_resnet50_fpn", fasterrcnn_resnet50_fpn),
        ("fasterrcnn_resnet50_fpn_v2", fasterrcnn_resnet50_fpn_v2),
    ):
        try:
            model = builder(weights=None, weights_backbone=None)
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_output_classes)
            model.load_state_dict(state_dict, strict=True)
            model.to(DEVICE)
            model.eval()
            return model, arch_name, max(num_output_classes - 1, 1)
        except Exception as exc:
            errors.append(f"{arch_name}: {exc}")

    raise RuntimeError("Could not match checkpoint to Faster R-CNN architecture. " + " | ".join(errors))


def load_model(ckpt_path: str):
    global _MODEL, _MODEL_ERROR, _MODEL_META
    if _MODEL is not None:
        return _MODEL

    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL
        try:
            if not os.path.isfile(ckpt_path):
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

            log.info("Loading Faster R-CNN checkpoint from %s on %s", ckpt_path, DEVICE)
            checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
            state_dict = _extract_model_state_dict(checkpoint)
            model, arch_name, num_classes = _build_and_load(state_dict)
            _MODEL = model
            _MODEL_ERROR = None
            _MODEL_META = {
                "architecture": arch_name,
                "num_classes": num_classes,
                "device": str(DEVICE),
            }
            log.info("Model loaded successfully: %s (classes=%s, device=%s)", arch_name, num_classes, DEVICE)
            return _MODEL
        except Exception as exc:
            _MODEL_ERROR = str(exc)
            log.exception("Failed to load model checkpoint")
            raise


def get_model_status() -> Dict[str, object]:
    return {
        "loaded": _MODEL is not None,
        "error": _MODEL_ERROR,
        **_MODEL_META,
    }


def _compute_union_decay_percent(boxes: List[List[int]], img_h: int, img_w: int) -> float:
    if not boxes or img_h <= 0 or img_w <= 0:
        return 0.0

    # Downscale mask computation for speed on very large images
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


def _draw_label_badge(img_rgb: np.ndarray, text: str, x1: int, y1: int, color: Tuple[int, int, int]):
    font = cv2.FONT_HERSHEY_SIMPLEX
    h, w = img_rgb.shape[:2]
    font_scale = max(0.45, min(0.85, w / 1200.0))
    thickness = max(1, int(round(font_scale * 2.2)))

    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 4
    by2 = y1 if y1 - th - pad * 2 >= 0 else min(h, y1 + th + pad * 2)
    by1 = max(0, by2 - th - pad * 2)
    bx1 = max(0, min(w - tw - pad * 2, x1))
    bx2 = min(w, bx1 + tw + pad * 2)

    cv2.rectangle(img_rgb, (bx1, by1), (bx2, by2), color, -1)
    cv2.putText(
        img_rgb,
        text,
        (bx1 + pad, by2 - pad - 1),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        lineType=cv2.LINE_AA,
    )


def smart_decay_infer(
    image: np.ndarray,
    ckpt_path: str = "3.ckpt",
    threshold: float = 0.30,
) -> Tuple[np.ndarray, float, str, List[Dict[str, object]]]:
    """
    Run Faster R-CNN dental decay detection on an RGB or grayscale image array.
    Returns: (annotated_rgb_image, decay_percent, advice_text, detections)
    """
    threshold = float(max(0.05, min(0.95, threshold)))
    model = load_model(ckpt_path)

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
    input_tensor = torch.from_numpy(arr).permute(2, 0, 1).to(DEVICE)

    with torch.inference_mode():
        outputs = model([input_tensor])

    result_vis = image_rgb.copy()
    if not outputs:
        advice = get_advice(0.0, 0)
        return result_vis, 0.0, advice, []

    preds = outputs[0]
    raw_scores = preds["scores"].detach().cpu().numpy()
    raw_labels = preds["labels"].detach().cpu().numpy()
    raw_boxes = preds["boxes"].detach().cpu().numpy()

    mask = raw_scores >= threshold
    scores = raw_scores[mask]
    labels = raw_labels[mask]
    boxes = raw_boxes[mask]

    # Sort descending by confidence
    order = np.argsort(-scores)
    scores = scores[order]
    labels = labels[order]
    boxes = boxes[order]

    img_area = float(original_h * original_w) if original_h > 0 and original_w > 0 else 1.0
    box_color = (239, 68, 68)  # Crisp RGB red
    box_thickness = max(2, int(round(max(original_h, original_w) / 380.0)))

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

        cv2.rectangle(result_vis, (sx1, sy1), (sx2, sy2), box_color, box_thickness)
        _draw_label_badge(result_vis, f"Decay {idx} ({conf * 100:.0f}%)", sx1, sy1, box_color)

    decay_percent = _compute_union_decay_percent(scaled_boxes, original_h, original_w)
    advice = get_advice(decay_percent, len(detections))

    # Top-left summary pill
    summary = f"Detections: {len(detections)} | Decay Area: {decay_percent:.2f}%"
    pill_color = (16, 185, 129) if len(detections) == 0 else (30, 41, 59)
    _draw_label_badge(result_vis, summary, 10, 40, pill_color)

    return result_vis, decay_percent, advice, detections
