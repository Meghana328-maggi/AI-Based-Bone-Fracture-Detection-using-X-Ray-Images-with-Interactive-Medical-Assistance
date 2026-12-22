"""Multi-region YOLOv8 fracture detection router with strict validation gating."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from ultralytics import YOLO

from utils.prediction import run_fracture_prediction

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
REGISTRY_PATH = MODELS_DIR / "detector_registry.json"

ALL_REGIONS = ("Hand", "Knee", "Elbow", "Arm", "Shoulder", "Ankle", "Wrist")

DEFAULT_REGION_DETECTORS: Dict[str, Dict[str, Any]] = {
    "Hand": {
        "weights": ["models/hand_best.pt", "best.pt"],
        "validated": True,
        "notes": "Preserved 7-class YOLOv8n hand fracture detector (Class_0..Class_6).",
    },
    "Wrist": {
        "weights": ["models/wrist_best.pt"],
        "validated": False,
        "notes": "ClearWrist patient-split YOLO dataset ready; pending training/validation.",
    },
    "Shoulder": {
        "weights": ["models/shoulder_best.pt"],
        "validated": False,
        "notes": "FracAtlas pure shoulder has only 10 fractured train boxes (0 in val/test); awaiting more bounding-box data.",
    },
    "Knee": {
        "weights": ["models/knee_best.pt"],
        "validated": False,
        "notes": "Classification-only dataset (MultiBoneX); awaiting bounding-box annotations via manual_downloads.",
    },
    "Elbow": {
        "weights": ["models/elbow_best.pt"],
        "validated": False,
        "notes": "Classification-only dataset (MultiBoneX); awaiting bounding-box annotations via manual_downloads.",
    },
    "Arm": {
        "weights": ["models/arm_best.pt"],
        "validated": False,
        "notes": "Classification-only dataset (MultiBoneX Forearm+Humerus); awaiting bounding-box annotations via manual_downloads.",
    },
    "Ankle": {
        "weights": ["models/ankle_best.pt"],
        "validated": False,
        "notes": "Classification-only dataset (MultiBoneX); awaiting bounding-box annotations via manual_downloads.",
    },
}


def load_detector_registry() -> Dict[str, Dict[str, Any]]:
    """Load persisted region detector registry merged with defaults."""
    registry = {k: dict(v) for k, v in DEFAULT_REGION_DETECTORS.items()}
    if REGISTRY_PATH.exists():
        try:
            saved = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
            for reg, cfg in saved.items():
                if reg in registry and isinstance(cfg, dict):
                    registry[reg].update(cfg)
        except Exception:
            pass
    return registry


def save_detector_registry(registry: Dict[str, Dict[str, Any]]) -> None:
    """Persist detector registry status to models/detector_registry.json."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def get_region_detector_status(region: str) -> Dict[str, Any]:
    """Check whether a validated YOLOv8 detector exists for the given body region."""
    canon = region.strip().capitalize()
    registry = load_detector_registry()
    entry = registry.get(canon)
    if not entry:
        return {
            "region": region,
            "available": False,
            "validated": False,
            "model_path": None,
            "reason": f"Unsupported region '{region}'.",
        }

    if not entry.get("validated", False):
        return {
            "region": canon,
            "available": False,
            "validated": False,
            "model_path": None,
            "reason": entry.get("notes", f"No validated detector for {canon}."),
        }

    for rel in entry.get("weights", []):
        candidate = APP_DIR / rel
        if candidate.exists() and candidate.is_file():
            return {
                "region": canon,
                "available": True,
                "validated": True,
                "model_path": candidate,
                "reason": entry.get("notes", ""),
            }

    return {
        "region": canon,
        "available": False,
        "validated": False,
        "model_path": None,
        "reason": f"Model file missing for {canon}. Expected: {entry.get('weights')}",
    }


def load_region_detector(model_path: str | Path) -> YOLO:
    """Load a region-specific YOLOv8 model from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"YOLOv8 detector weights not found: {path}")
    return YOLO(str(path))


def detect_fracture_for_region(
    model: YOLO,
    image_path: str | Path,
    conf: float = 0.25,
) -> Dict[str, Any]:
    """Run YOLOv8 fracture detection for a validated region."""
    return run_fracture_prediction(model, image_path, conf=conf)
