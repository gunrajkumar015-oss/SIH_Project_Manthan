import cv2
import numpy as np
from PIL import Image
from pathlib import Path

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

def preprocess_sonar_image(image_path: str) -> np.ndarray:
    """
    Loads a sonar scan, reduces speckle noise, and normalizes local contrast
    using CLAHE while preserving fine structures like ghost nets.
    """
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Unable to read image at {image_path}")

    # Convert to grayscale/LAB for contrast equalization without blowing out noise
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    # Light denoising to suppress sonar speckle
    denoised_l = cv2.fastNlMeansDenoising(l_channel, h=7, templateWindowSize=7, searchWindowSize=21)

    # Contrast Limited Adaptive Histogram Equalization (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(denoised_l)

    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def run_detection_pipeline(survey, detector_model=None):
    """
    Runs preprocessed sonar imagery through the detection model,
    saves an annotated preview image, and returns detection dicts.
    """
    processed = preprocess_sonar_image(survey.sonar_image.path)
    annotated = processed.copy()
    results_data = []

    # Example with Ultralytics YOLO (replace with your trained weights path)
    if detector_model is not None:
        preds = detector_model(processed, conf=0.35, verbose=False)
        for r in preds:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = detector_model.names.get(cls_id, "marine_debris")

                results_data.append({
                    "label": label,
                    "detection_type": "SUPERVISED",
                    "confidence": conf,
                    "anomaly_score": round(1.0 - conf, 3),
                    "x_min": x1,
                    "y_min": y1,
                    "x_max": x2,
                    "y_max": y2,
                })

                # Draw bounding box & label
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 255), 2)
                cv2.putText(
                    annotated,
                    f"{label} {conf:.2f}",
                    (int(x1), max(15, int(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 200, 255),
                    1,
                )

    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    return Image.fromarray(annotated_rgb), results_data
