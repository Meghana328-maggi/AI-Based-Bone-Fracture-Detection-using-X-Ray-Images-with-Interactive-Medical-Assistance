"""YOLOv8 inference and detection post-processing utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List


def run_fracture_prediction(
    model: Any,
    image_path: str | Path,
    conf: float = 0.25,
) -> Dict[str, Any]:
    """Run YOLOv8 bounding-box prediction on an X-ray and return structured detections."""
    results = model.predict(
        source=str(image_path),
        conf=conf,
        save=False,
        verbose=False,
    )
    if not results:
        return {
            "result": None,
            "detections": [],
            "detection_count": 0,
            "best_detection": None,
        }

    result = results[0]
    boxes = result.boxes
    detections: List[Dict[str, Any]] = []

    if boxes is not None and len(boxes) > 0:
        for i in range(len(boxes)):
            class_id = int(boxes.cls[i].item())
            confidence = float(boxes.conf[i].item()) * 100.0
            coords = [float(v) for v in boxes.xyxy[i].cpu().numpy()]

            if isinstance(result.names, dict):
                class_name = result.names.get(class_id, f"Class_{class_id}")
            elif isinstance(result.names, (list, tuple)) and 0 <= class_id < len(result.names):
                class_name = result.names[class_id]
            else:
                class_name = f"Class_{class_id}"

            detections.append(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                    "bbox": coords,
                }
            )

        detections.sort(key=lambda item: item["confidence"], reverse=True)

    return {
        "result": result,
        "detections": detections,
        "detection_count": len(detections),
        "best_detection": detections[0] if detections else None,
    }
