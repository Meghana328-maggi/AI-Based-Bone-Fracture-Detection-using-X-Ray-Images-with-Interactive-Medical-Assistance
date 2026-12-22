"""CPU-friendly, resumable YOLOv8 fracture detector training for verified bounding-box regions."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

from fracture_detector import load_detector_registry, save_detector_registry

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
DATASETS_DIR = APP_DIR / "datasets"
MODELS_DIR = APP_DIR / "models"
RESULTS_DIR = APP_DIR / "results"
PRETRAINED_YOLO = PROJECT_ROOT / "yolov8n.pt"


def train_region_detector(
    region: str,
    epochs: int = 12,
    imgsz: int = 512,
    batch: int = 4,
    resume: bool = False,
) -> Path:
    """Train and evaluate a region-specific YOLOv8n fracture detector on CPU."""
    reg_lower = region.strip().lower()
    reg_cap = reg_lower.capitalize()
    data_yaml = DATASETS_DIR / reg_lower / "data.yaml"

    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Region '{reg_cap}' has no YOLO data.yaml ({data_yaml}). "
            "Do not train YOLO on classification-only datasets."
        )

    run_project = RESULTS_DIR / "yolo_training"
    run_name = f"{reg_lower}_yolov8n"
    last_ckpt = run_project / run_name / "weights" / "last.pt"

    if resume and last_ckpt.exists():
        print(f"Resuming {reg_cap} YOLOv8 training from: {last_ckpt}")
        model = YOLO(str(last_ckpt))
        results = model.train(resume=True, device="cpu", workers=0)
    else:
        weights_src = str(PRETRAINED_YOLO) if PRETRAINED_YOLO.exists() else "yolov8n.pt"
        print(f"Training {reg_cap} YOLOv8n detector using {data_yaml} (base={weights_src})")
        model = YOLO(weights_src)
        results = model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device="cpu",
            workers=0,
            optimizer="auto",
            patience=5,
            pretrained=True,
            project=str(run_project),
            name=run_name,
            exist_ok=True,
            seed=42,
            save=True,
            save_period=1,
            plots=True,
            val=True,
            cache=False,
            hsv_h=0.0,
            hsv_s=0.0,
            hsv_v=0.2,
            degrees=10.0,
            translate=0.1,
            scale=0.3,
            fliplr=0.5,
            flipud=0.0,
            mosaic=0.8,
            verbose=True,
        )

    save_dir = Path(results.save_dir) if results is not None else (run_project / run_name)
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Training finished without best.pt at: {best_weights}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target_weights = MODELS_DIR / f"{reg_lower}_best.pt"
    shutil.copy2(best_weights, target_weights)

    # Evaluate on validation and independent test split
    eval_model = YOLO(str(target_weights))
    val_metrics = eval_model.val(
        data=str(data_yaml),
        split="val",
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        workers=0,
        plots=True,
        project=str(RESULTS_DIR),
        name=f"eval_{reg_lower}_val",
        exist_ok=True,
        verbose=False,
    )
    test_metrics = eval_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        workers=0,
        plots=True,
        project=str(RESULTS_DIR),
        name=f"eval_{reg_lower}_test",
        exist_ok=True,
        verbose=False,
    )

    metrics_payload = {
        "region": reg_cap,
        "weights_path": str(target_weights),
        "names": eval_model.names,
        "validation": {
            "precision": float(val_metrics.box.mp),
            "recall": float(val_metrics.box.mr),
            "mAP50": float(val_metrics.box.map50),
            "mAP50_95": float(val_metrics.box.map),
        },
        "test": {
            "precision": float(test_metrics.box.mp),
            "recall": float(test_metrics.box.mr),
            "mAP50": float(test_metrics.box.map50),
            "mAP50_95": float(test_metrics.box.map),
        },
    }
    (RESULTS_DIR / f"yolo_{reg_lower}_eval.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )

    registry = load_detector_registry()
    registry[reg_cap] = {
        "weights": [f"models/{reg_lower}_best.pt"],
        "validated": True,
        "notes": (
            f"Validated YOLOv8n {reg_cap} detector "
            f"(Test mAP50={metrics_payload['test']['mAP50']:.4f}, "
            f"P={metrics_payload['test']['precision']:.4f}, "
            f"R={metrics_payload['test']['recall']:.4f})."
        ),
    }
    save_detector_registry(registry)

    print(f"\n[{reg_cap} EVALUATION COMPLETE]", json.dumps(metrics_payload, indent=2))
    return target_weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", required=True, help="Region with YOLO data.yaml (e.g., wrist)")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    train_region_detector(
        region=args.region,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        resume=args.resume,
    )
