"""Unified evaluation script for Body-Part Classifier and validated YOLOv8 Fracture Detectors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from body_part_classifier import load_body_part_classifier
from fracture_detector import load_detector_registry
from train_body_classifier import build_dataloaders, evaluate_split, save_confusion_matrix_plot

APP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = APP_DIR / "results"
DATASETS_DIR = APP_DIR / "datasets"
HAND_TEST_YAML = Path(r"D:\Major Project\Datasets\bone fracture detection.v4-v4.yolov8\data.yaml")


def evaluate_all() -> dict:
    """Evaluate all trained and validated models on their independent test splits."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"body_part_classifier": None, "fracture_detectors": {}}

    # 1. Evaluate 7-Class Body-Part Classifier
    try:
        clf_model, classes = load_body_part_classifier()
        _, _, test_loader, _, _ = build_dataloaders(batch_size=16)
        test_res = evaluate_split(clf_model, test_loader, classes)
        save_confusion_matrix_plot(
            np.array(test_res["confusion_matrix"]),
            classes,
            RESULTS_DIR / "body_part_classifier_confusion_matrix.png",
        )
        summary["body_part_classifier"] = {
            "accuracy": test_res["accuracy"],
            "macro_precision": test_res["macro_precision"],
            "macro_recall": test_res["macro_recall"],
            "macro_f1": test_res["macro_f1"],
            "per_class": test_res["classification_report"],
        }
        print(
            f"[BODY CLASSIFIER TEST] Acc={test_res['accuracy']:.4f}, "
            f"Macro-F1={test_res['macro_f1']:.4f}"
        )
    except Exception as exc:
        summary["body_part_classifier"] = {"error": str(exc)}
        print("[BODY CLASSIFIER EVAL SKIPPED]", exc)

    # 2. Evaluate validated YOLOv8 detectors
    registry = load_detector_registry()
    for reg, cfg in registry.items():
        if not cfg.get("validated"):
            summary["fracture_detectors"][reg] = {
                "validated": False,
                "status": cfg.get("notes", "Not validated"),
            }
            continue

        weights = next((APP_DIR / w for w in cfg["weights"] if (APP_DIR / w).exists()), None)
        data_yaml = HAND_TEST_YAML if reg == "Hand" else (DATASETS_DIR / reg.lower() / "data.yaml")
        if weights is None or not data_yaml.exists():
            summary["fracture_detectors"][reg] = {"validated": False, "status": "Missing weights or yaml"}
            continue

        y_model = YOLO(str(weights))
        val_m = y_model.val(
            data=str(data_yaml),
            split="test",
            imgsz=512,
            batch=4,
            device="cpu",
            workers=0,
            plots=True,
            project=str(RESULTS_DIR),
            name=f"eval_{reg.lower()}_test",
            exist_ok=True,
            verbose=False,
        )
        summary["fracture_detectors"][reg] = {
            "validated": True,
            "weights": str(weights),
            "precision": float(val_m.box.mp),
            "recall": float(val_m.box.mr),
            "mAP50": float(val_m.box.map50),
            "mAP50_95": float(val_m.box.map),
        }
        print(
            f"[YOLO {reg.upper()} TEST] P={val_m.box.mp:.4f}, R={val_m.box.mr:.4f}, "
            f"mAP50={val_m.box.map50:.4f}, mAP50-95={val_m.box.map:.4f}"
        )

    out_path = RESULTS_DIR / "final_evaluation_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    evaluate_all()
