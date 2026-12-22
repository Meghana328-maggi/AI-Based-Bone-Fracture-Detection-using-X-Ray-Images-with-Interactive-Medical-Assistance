"""Educational fracture metadata lookup across all supported anatomical regions."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fracture_info import fracture_data


def get_fracture_information(
    class_name: str,
    body_part: Optional[str] = None,
) -> Dict[str, Any]:
    """Return structured educational fracture details for a predicted class or region."""
    if body_part:
        region_key = f"{body_part.strip().split()[0].capitalize()} Fracture"
        if class_name in ("fracture", "Fracture", region_key) and region_key in fracture_data:
            info = dict(fracture_data[region_key])
            info["selected_body_part"] = body_part
            return info

    if class_name in fracture_data:
        info = dict(fracture_data[class_name])
        if body_part:
            info["selected_body_part"] = body_part
        return info

    if body_part:
        region_key = f"{body_part.strip().split()[0].capitalize()} Fracture"
        if region_key in fracture_data:
            info = dict(fracture_data[region_key])
            info["selected_body_part"] = body_part
            return info

    return {
        "name": class_name or "Bone Fracture",
        "description": "Potential bone fracture region detected by the YOLOv8 model.",
        "body_part": body_part or "Affected bone",
        "causes": [
            "Trauma or falls",
            "Sports or impact injuries",
            "Bone stress or underlying weakness",
        ],
        "treatment": [
            "Immobilization and rest",
            "Orthopedic specialist evaluation",
            "Clinical imaging confirmation",
        ],
        "recovery": "Recovery depends on fracture location, severity, and medical management.",
        "warning": "Consult a qualified doctor or orthopedic specialist for proper evaluation.",
        "selected_body_part": body_part or "Not specified",
    }
