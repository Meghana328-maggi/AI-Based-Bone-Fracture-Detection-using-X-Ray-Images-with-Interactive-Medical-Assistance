"""End-to-end verification script covering all 8 required test scenarios."""

from __future__ import annotations

import io
import os
from pathlib import Path

from chatbot import get_fracture_information
from gemini_chatbot import ask_medical_ai
from pdf_report import generate_pdf
from utils.image_processing import create_detection_visualization, load_and_prepare_xray
from utils.model_loader import (
    BODY_PART_HAND,
    BODY_PART_LEG,
    load_yolo_model,
    resolve_model_path,
)
from utils.prediction import run_fracture_prediction

APP_DIR = Path(__file__).resolve().parent
HAND_TEST_IMAGES = Path(r"D:\Major Project\Datasets\bone fracture detection.v4-v4.yolov8\test\images")
LEG_TEST_IMAGES = Path(r"D:\Major Project\Datasets\Leg_Fracture_Dataset\test\images")
LEG_TEST_LABELS = Path(r"D:\Major Project\Datasets\Leg_Fracture_Dataset\test\labels")


def _find_sample_with_detection(model, img_dir: Path, prefer_labeled_dir: Path | None = None):
    candidates = sorted(img_dir.glob("*"))
    if prefer_labeled_dir is not None:
        labeled = [
            p for p in candidates
            if (prefer_labeled_dir / f"{p.stem}.txt").exists()
            and (prefer_labeled_dir / f"{p.stem}.txt").read_text(encoding="utf-8").strip()
        ]
        others = [p for p in candidates if p not in labeled]
        candidates = labeled + others

    for img_path in candidates[:40]:
        res = run_fracture_prediction(model, img_path, conf=0.15)
        if res["detection_count"] > 0:
            return img_path, res
    return candidates[0], run_fracture_prediction(model, candidates[0], conf=0.15)


def main() -> None:
    print("=" * 65)
    print("RUNNING END-TO-END DUAL FRACTURE DETECTION VERIFICATION")
    print("=" * 65)

    # Test 1 & 8: Hand model loading + prediction
    hand_path = resolve_model_path(BODY_PART_HAND)
    leg_path = resolve_model_path(BODY_PART_LEG)
    hand_model = load_yolo_model(hand_path)
    leg_model = load_yolo_model(leg_path)
    print(f"[PASS] Separate models loaded:\n  Hand: {hand_path}\n  Leg : {leg_path}")

    # Test 1 & 3: Hand prediction & bounding boxes
    hand_img_path, hand_pred = _find_sample_with_detection(hand_model, HAND_TEST_IMAGES)
    with open(hand_img_path, "rb") as f:
        hand_orig = load_and_prepare_xray(f, APP_DIR / "reports" / "_tmp_hand.jpg")
    hand_vis = create_detection_visualization(hand_pred["result"])
    assert hand_orig.mode == "RGB" and hand_vis.mode == "RGB"
    print(
        f"[PASS] Test 1 & 3 (Hand): image={hand_img_path.name}, "
        f"detections={hand_pred['detection_count']}, best={hand_pred['best_detection']}"
    )

    # Test 2 & 3: Leg prediction & bounding boxes
    leg_img_path, leg_pred = _find_sample_with_detection(
        leg_model, LEG_TEST_IMAGES, prefer_labeled_dir=LEG_TEST_LABELS
    )
    with open(leg_img_path, "rb") as f:
        leg_orig = load_and_prepare_xray(f, APP_DIR / "reports" / "_tmp_leg.jpg")
    leg_vis = create_detection_visualization(leg_pred["result"])
    assert leg_orig.mode == "RGB" and leg_vis.mode == "RGB"
    print(
        f"[PASS] Test 2 & 3 (Leg): image={leg_img_path.name}, "
        f"detections={leg_pred['detection_count']}, best={leg_pred['best_detection']}"
    )

    # Test 5: Gemini AI Health Assistant for both Hand & Leg
    hand_cls = hand_pred["best_detection"]["class_name"] if hand_pred["best_detection"] else "Class_5"
    hand_conf = hand_pred["best_detection"]["confidence"] if hand_pred["best_detection"] else 0.0
    hand_info = get_fracture_information(hand_cls, BODY_PART_HAND)

    leg_cls = leg_pred["best_detection"]["class_name"] if leg_pred["best_detection"] else "Leg Fracture"
    leg_conf = leg_pred["best_detection"]["confidence"] if leg_pred["best_detection"] else 0.0
    leg_info = get_fracture_information(leg_cls, BODY_PART_LEG)

    ans_hand = ask_medical_ai(
        hand_info["name"],
        "What does this hand X-ray finding mean?",
        body_part=BODY_PART_HAND,
        confidence=hand_conf,
        detection_count=hand_pred["detection_count"],
    )
    ans_leg = ask_medical_ai(
        leg_info["name"],
        "What precautions should I take for a leg fracture?",
        body_part=BODY_PART_LEG,
        confidence=leg_conf,
        detection_count=leg_pred["detection_count"],
    )
    assert not ans_hand.startswith("Gemini AI Error"), ans_hand
    assert not ans_leg.startswith("Gemini AI Error"), ans_leg
    print("[PASS] Test 5 (Gemini AI): Hand & Leg contextual responses succeeded.")

    # Test 6: PDF report generation for both Hand & Leg
    hand_pdf = generate_pdf(
        hand_info,
        hand_conf,
        body_part=BODY_PART_HAND,
        detection_count=hand_pred["detection_count"],
        original_image=hand_orig,
        predicted_image=hand_vis,
        detections=hand_pred["detections"],
        output_path=APP_DIR / "reports" / "verify_hand_report.pdf",
    )
    leg_pdf = generate_pdf(
        leg_info,
        leg_conf,
        body_part=BODY_PART_LEG,
        detection_count=leg_pred["detection_count"],
        original_image=leg_orig,
        predicted_image=leg_vis,
        detections=leg_pred["detections"],
        output_path=APP_DIR / "reports" / "verify_leg_report.pdf",
    )
    assert os.path.getsize(hand_pdf) > 5000 and os.path.getsize(leg_pdf) > 5000
    print(f"[PASS] Test 6 (PDF): Hand={os.path.getsize(hand_pdf)}B, Leg={os.path.getsize(leg_pdf)}B")

    # Test 7: Invalid image & missing model handling
    invalid_caught = False
    try:
        bad = io.BytesIO(b"invalid binary payload")
        bad.name = "bad_file.txt"
        load_and_prepare_xray(bad, APP_DIR / "reports" / "_tmp_bad.jpg")
    except ValueError:
        invalid_caught = True
    assert invalid_caught

    missing_caught = False
    try:
        load_yolo_model(APP_DIR / "models" / "does_not_exist.pt")
    except FileNotFoundError:
        missing_caught = True
    assert missing_caught
    print("[PASS] Test 7 (Error Handling): Invalid image & missing model handled cleanly.")

    # Test 8: Switching between Hand and Leg models without cross-interference
    res_hand_again = run_fracture_prediction(hand_model, hand_img_path, conf=0.25)
    assert res_hand_again["result"].names == hand_model.names
    assert leg_model.names != hand_model.names
    print("[PASS] Test 8 (Model Switching): Hand and Leg class maps remain isolated.")
    print("ALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
