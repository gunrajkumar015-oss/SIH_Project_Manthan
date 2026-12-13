from pathlib import Path
import cv2
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "ml_models"

MODEL_FILES = {
    "gv-yolo26": MODELS_DIR / "gv-yolo26.onnx",
    "gv-yolo12": MODELS_DIR / "gv-yolo12.onnx",
    "gv-rf-detr": MODELS_DIR / "gv-rf-detr.onnx",
}

GHOSTVISION_CLASSES = {
    0: "Crab-Pot",
    1: "Maybe-Crab-Pot",
}

_SESSION_CACHE = {}


def resolve_onnx_model(preferred_key: str = "auto"):
    candidates = (
        ["gv-yolo26", "gv-yolo12", "gv-rf-detr"]
        if preferred_key == "auto"
        else [preferred_key, "gv-yolo26", "gv-yolo12", "gv-rf-detr"]
    )
    for key in candidates:
        path = MODEL_FILES.get(key)
        if path and path.exists():
            return key, path
    return None, None


def get_onnx_session(model_key: str, model_path: Path):
    if model_key in _SESSION_CACHE:
        return _SESSION_CACHE[model_key]
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        _SESSION_CACHE[model_key] = session
        return session
    except Exception:
        return None


def preprocess_sonar_image(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Unable to read sonar image at {image_path}")

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    denoised_l = cv2.fastNlMeansDenoising(l_ch, h=7, templateWindowSize=7, searchWindowSize=21)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(denoised_l)
    return cv2.cvtColor(cv2.merge((enhanced_l, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def _letterbox(img: np.ndarray, new_shape=(640, 640)):
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw, dh = (new_shape[1] - new_unpad[0]) / 2, (new_shape[0] - new_unpad[1]) / 2

    resized = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, r, (dw, dh)


def run_ghostvision_onnx(processed_bgr: np.ndarray, session, model_key: str, conf_thresh: float = 0.35):
    """
    Runs ONNX inference (supports standard YOLO [1, 4+C, N] or post-NMS [1, N, 6] outputs).
    """
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    shape = input_meta.shape
    img_h = shape[2] if isinstance(shape[2], int) else 640
    img_w = shape[3] if isinstance(shape[3], int) else 640

    orig_h, orig_w = processed_bgr.shape[:2]
    padded, ratio, (dw, dh) = _letterbox(processed_bgr, (img_h, img_w))
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.transpose(rgb, (2, 0, 1))[None, ...]

    outputs = session.run(None, {input_name: blob})
    preds = np.squeeze(outputs[0])

    boxes, scores, class_ids = [], [], []

    # Case A: Post-NMS output [N, 6] -> (x1, y1, x2, y2, score, cls_id)
    if preds.ndim == 2 and preds.shape[1] == 6:
        for row in preds:
            x1, y1, x2, y2, score, cls_id = row
            if score < conf_thresh:
                continue
            boxes.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
            scores.append(float(score))
            class_ids.append(int(cls_id))
    else:
        # Case B: Raw YOLO head [4 + num_classes, N]
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T
        for row in preds:
            cx, cy, w, h = row[:4]
            cls_scores = row[4:]
            cls_id = int(np.argmax(cls_scores))
            score = float(cls_scores[cls_id])
            if score < conf_thresh:
                continue
            x1 = cx - w / 2.0
            y1 = cy - h / 2.0
            boxes.append([float(x1), float(y1), float(w), float(h)])
            scores.append(score)
            class_ids.append(cls_id)

    if not boxes:
        return []

    indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, 0.45)
    detections = []
    for idx in np.array(indices).flatten():
        x, y, w, h = boxes[idx]
        x1 = max(0.0, (x - dw) / ratio)
        y1 = max(0.0, (y - dh) / ratio)
        x2 = min(float(orig_w), (x + w - dw) / ratio)
        y2 = min(float(orig_h), (y + h - dh) / ratio)
        conf = scores[idx]
        cls_id = class_ids[idx]
        label = GHOSTVISION_CLASSES.get(cls_id, f"ghost_gear_{cls_id}")

        detections.append({
            "label": label,
            "detection_type": "SUPERVISED",
            "model_source": model_key,
            "confidence": round(conf, 4),
            "anomaly_score": round(max(0.0, 1.0 - conf), 4),
            "x_min": x1,
            "y_min": y1,
            "x_max": x2,
            "y_max": y2,
        })
    return detections


def detect_texture_anomalies(processed_bgr: np.ndarray, tile_size: int = 128, top_k: int = 5):
    gray = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    if h < tile_size or w < tile_size:
        return []

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(gx**2 + gy**2)

    scores = []
    step = tile_size // 2
    for y in range(0, h - tile_size + 1, step):
        for x in range(0, w - tile_size + 1, step):
            pe = edge_mag[y:y + tile_size, x:x + tile_size]
            pg = gray[y:y + tile_size, x:x + tile_size]
            energy = float(np.mean(pe) + 0.35 * np.std(pg))
            scores.append((energy, x, y, x + tile_size, y + tile_size))

    if not scores:
        return []

    energies = np.array([s[0] for s in scores], dtype=np.float32)
    threshold = float(energies.mean() + 1.5 * (energies.std() + 1e-6))
    candidates = sorted([s for s in scores if s[0] >= threshold], key=lambda s: s[0], reverse=True)

    selected = []
    for energy, x1, y1, x2, y2 in candidates:
        if any(
            max(0, min(x2, sx2) - max(x1, sx1)) * max(0, min(y2, sy2) - max(y1, sy1))
            > 0.35 * tile_size * tile_size
            for _, sx1, sy1, sx2, sy2 in selected
        ):
            continue
        selected.append((energy, x1, y1, x2, y2))
        if len(selected) >= top_k:
            break

    max_e = max([s[0] for s in selected], default=1.0)
    return [
        {
            "label": "candidate_anomaly",
            "detection_type": "ANOMALY",
            "model_source": "heuristic-anomaly",
            "confidence": min(0.95, max(0.55, round(e / (max_e + 1e-6), 2))),
            "anomaly_score": min(0.95, max(0.55, round(e / (max_e + 1e-6), 2))),
            "x_min": float(x1),
            "y_min": float(y1),
            "x_max": float(x2),
            "y_max": float(y2),
        }
        for e, x1, y1, x2, y2 in selected
    ]


def run_detection_pipeline(survey):
    processed = preprocess_sonar_image(survey.sonar_image.path)
    annotated = processed.copy()
    results_data = []
    backend_used = "heuristic-anomaly"

    model_key, model_path = resolve_onnx_model(survey.selected_model)
    if model_key and model_path:
        session = get_onnx_session(model_key, model_path)
        if session is not None:
            results_data = run_ghostvision_onnx(
                processed,
                session,
                model_key=model_key,
                conf_thresh=survey.confidence_threshold,
            )
            backend_used = f"{model_key} (ONNX)"

    # Also run anomaly scorer if supervised returned nothing (unseen debris / missing weights)
    if not results_data:
        results_data = detect_texture_anomalies(processed)
        if backend_used != "heuristic-anomaly":
            backend_used = f"{backend_used} + anomaly-fallback"

    for item in results_data:
        x1, y1, x2, y2 = map(int, (item["x_min"], item["y_min"], item["x_max"], item["y_max"]))
        color = (0, 165, 255) if item["detection_type"] == "ANOMALY" else (0, 220, 120)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            f"{item['label']} {item['confidence']:.2f}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
        )

    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    return Image.fromarray(annotated_rgb), results_data, backend_used
