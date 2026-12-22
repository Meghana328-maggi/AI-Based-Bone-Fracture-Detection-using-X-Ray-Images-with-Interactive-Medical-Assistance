"""Body-part classification module supporting Hand, Knee, Elbow, Arm, Shoulder, Ankle, and Wrist."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from PIL import Image, ImageFile
from torchvision import models, transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
CLASSIFIER_WEIGHTS_PATH = MODELS_DIR / "body_part_classifier.pt"
CLASS_MAPPING_PATH = MODELS_DIR / "body_part_classes.json"

DEFAULT_CLASSES = ["Ankle", "Arm", "Elbow", "Hand", "Knee", "Shoulder", "Wrist"]
DEFAULT_UNCERTAINTY_THRESHOLD = 0.60

INFERENCE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def build_classifier_model(num_classes: int = 7, pretrained: bool = False) -> nn.Module:
    """Create a lightweight MobileNetV3-Large model suitable for CPU inference and training."""
    weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_large(weights=weights)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def load_body_part_classifier(
    weights_path: str | Path = CLASSIFIER_WEIGHTS_PATH,
    mapping_path: str | Path = CLASS_MAPPING_PATH,
) -> Tuple[nn.Module, List[str]]:
    """Load trained body-part classifier weights and ordered class list."""
    w_path = Path(weights_path)
    m_path = Path(mapping_path)
    if not w_path.exists():
        raise FileNotFoundError(f"Body-part classifier weights not found: {w_path}")

    checkpoint = torch.load(w_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "classes" in checkpoint and "state_dict" in checkpoint:
        classes = list(checkpoint["classes"])
        state_dict = checkpoint["state_dict"]
    else:
        if not m_path.exists():
            raise FileNotFoundError(f"Body-part class mapping not found: {m_path}")
        mapping_data = json.loads(m_path.read_text(encoding="utf-8"))
        classes = list(mapping_data["classes"])
        state_dict = checkpoint

    model = build_classifier_model(num_classes=len(classes), pretrained=False)
    model.load_state_dict(state_dict)
    model.eval()
    return model, classes


def predict_body_part(
    image: Image.Image,
    model: nn.Module,
    classes: List[str],
    uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Classify an uploaded X-ray image into one of the 7 body regions with uncertainty gating."""
    rgb_image = image.convert("RGB")
    tensor = INFERENCE_TRANSFORM(rgb_image).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    ranked_indices = probs.argsort()[::-1]
    alternatives = [
        {"region": classes[int(idx)], "confidence": float(probs[int(idx)]) * 100.0}
        for idx in ranked_indices[:top_k]
    ]

    best_idx = int(ranked_indices[0])
    best_region = classes[best_idx]
    best_prob = float(probs[best_idx])
    second_prob = float(probs[int(ranked_indices[1])]) if len(ranked_indices) > 1 else 0.0
    margin = best_prob - second_prob

    # Uncertainty check: low top-1 probability or ambiguous margin between top-2 regions
    is_uncertain = (best_prob < uncertainty_threshold) or (margin < 0.12 and best_prob < 0.75)

    return {
        "region": best_region,
        "confidence": best_prob * 100.0,
        "confidence_prob": best_prob,
        "margin": margin * 100.0,
        "is_uncertain": bool(is_uncertain),
        "threshold_pct": uncertainty_threshold * 100.0,
        "alternatives": alternatives,
    }
