"""Separate model-loading utilities for Hand and Leg YOLOv8 fracture models."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from ultralytics import YOLO

APP_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = APP_DIR / "models"

BODY_PART_HAND = "Hand X-Ray"
BODY_PART_LEG = "Leg X-Ray"

MODEL_PATHS: Dict[str, tuple[Path, ...]] = {
    BODY_PART_HAND: (
        MODELS_DIR / "hand_best.pt",
        APP_DIR / "best.pt",
    ),
    BODY_PART_LEG: (
        MODELS_DIR / "leg_best.pt",
    ),
}


def resolve_model_path(body_part: str) -> Path:
    """Return the first existing weights path for the selected body part."""
    candidates = MODEL_PATHS.get(body_part)
    if not candidates:
        raise ValueError(f"Unsupported body part selection: {body_part}")

    for path in candidates:
        if path.exists() and path.is_file():
            return path

    expected = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Model weights for '{body_part}' were not found. Checked: {expected}"
    )


def load_yolo_model(model_path: str | Path) -> YOLO:
    """Load a YOLOv8 model from disk without interfering with other models."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"YOLOv8 model file not found: {path}")
    return YOLO(str(path))
