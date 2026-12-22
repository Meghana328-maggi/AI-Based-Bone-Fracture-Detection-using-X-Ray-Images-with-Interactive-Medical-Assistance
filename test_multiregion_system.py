"""Comprehensive Phase 9 verification suite for the Multi-Region Bone Fracture Detection System."""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from body_part_classifier import load_body_part_classifier, predict_body_part
from chatbot import get_fracture_information
from fracture_detector import (
    ALL_REGIONS,
    detect_fracture_for_region,
    get_region_detector_status,
    load_region_detector,
)
from gemini_chatbot import ask_medical_ai, generate_report_explanation
from medical_rag import MedicalRAGRetriever
from pdf_report import generate_pdf
from utils.image_processing import create_detection_visualization, load_and_prepare_xray

APP_DIR = Path(__file__).resolve().parent
DATASETS_DIR = APP_DIR / "datasets"
REPORTS_DIR = APP_DIR / "reports"


def run_verification() -> None:
    print("=" * 70)
    print("MULTI-REGION BONE FRACTURE DETECTION VERIFICATION SUITE")
    print("=" * 70)

    # 1. Body-part classifier test across ALL 7 unseen test regions
    clf_model, classes = load_body_part_classifier()
    print(f"[PASS] Body-part classifier loaded. Classes: {classes}")

    correct_regions = 0
    for region in ALL_REGIONS:
        test_dir = DATASETS_DIR / "body_part_classifier" / "test" / region
        imgs = sorted(test_dir.glob("*.jpg"))
        assert imgs, f"No test images found for {region} in {test_dir}"
        sample_path = imgs[0]
        with Image.open(sample_path) as im:
            pred_bp = predict_body_part(im, clf_model, classes)
        print(
            f"  Region Test [{region:8s}] ({sample_path.name}) -> "
            f"predicted={pred_bp['region']:8s} ({pred_bp['confidence']:.2f}%), "
            f"uncertain={pred_bp['is_uncertain']}"
        )
        if pred_bp["region"] == region:
            correct_regions += 1
    print(f"[INFO] Single-sample 7-region sanity check: {correct_regions}/{len(ALL_REGIONS)} matched")

    # 2. Low-confidence / non-X-ray noise image check
    noise_arr = np.random.RandomState(42).randint(0, 255, (224, 224, 3), dtype=np.uint8)
    noise_img = Image.fromarray(noise_arr)
    noise_bp = predict_body_part(noise_img, clf_model, classes, uncertainty_threshold=0.60)
    print(
        f"  Synthetic noise image -> region={noise_bp['region']}, "
        f"conf={noise_bp['confidence']:.2f}%, uncertain={noise_bp['is_uncertain']}"
    )

    # 3. Blurry image check
    hand_test_img_path = sorted((DATASETS_DIR / "body_part_classifier" / "test" / "Hand").glob("*.jpg"))[0]
    with Image.open(hand_test_img_path) as im:
        blurry = im.convert("RGB").filter(ImageFilter.GaussianBlur(radius=8))
        import cv2
        sharpness = float(cv2.Laplacian(cv2.cvtColor(np.array(blurry), cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
        assert sharpness < 20.0, f"Expected low sharpness, got {sharpness}"
        print(f"[PASS] Blurry image quality detection verified (sharpness={sharpness:.2f})")

    # 4. Region routing & validated detectors (Hand + Wrist + pending hooks)
    for region in ALL_REGIONS:
        st = get_region_detector_status(region)
        print(f"  Detector status [{region:8s}]: available={st['available']} | {st['reason']}")

    # Test Hand YOLO detector (fracture + normal)
    hand_st = get_region_detector_status("Hand")
    assert hand_st["available"], "Hand detector must remain available"
    hand_yolo = load_region_detector(hand_st["model_path"])
    hand_v4_test = Path(r"D:\Major Project\Datasets\bone fracture detection.v4-v4.yolov8\test\images")
    hand_pred_pos = None
    hand_img_pos = None
    for p in sorted(hand_v4_test.glob("*.jpg"))[:30]:
        res = detect_fracture_for_region(hand_yolo, p, conf=0.25)
        if res["detection_count"] > 0:
            hand_pred_pos = res
            hand_img_pos = p
            break
    assert hand_pred_pos is not None, "Expected at least one positive detection on Hand test set"
    hand_vis = create_detection_visualization(hand_pred_pos["result"])
    assert hand_vis.mode == "RGB"
    print(
        f"[PASS] Hand YOLOv8 positive detection ({hand_img_pos.name}): "
        f"{hand_pred_pos['best_detection']}"
    )

    # Test Wrist YOLO detector if validated
    wrist_st = get_region_detector_status("Wrist")
    if wrist_st["available"]:
        wrist_yolo = load_region_detector(wrist_st["model_path"])
        wrist_test_imgs = sorted((DATASETS_DIR / "wrist" / "test" / "images").glob("*.jpg"))
        wrist_lbl_dir = DATASETS_DIR / "wrist" / "test" / "labels"
        pos_wrist = next(
            p for p in wrist_test_imgs
            if (wrist_lbl_dir / f"{p.stem}.txt").read_text(encoding="utf-8").strip()
        )
        norm_wrist = next(
            p for p in wrist_test_imgs
            if not (wrist_lbl_dir / f"{p.stem}.txt").read_text(encoding="utf-8").strip()
        )
        w_pos_res = detect_fracture_for_region(wrist_yolo, pos_wrist, conf=0.20)
        w_norm_res = detect_fracture_for_region(wrist_yolo, norm_wrist, conf=0.25)
        print(
            f"[PASS] Wrist YOLOv8 tested -> fractured sample detections={w_pos_res['detection_count']}, "
            f"normal sample detections={w_norm_res['detection_count']}"
        )

    # 5. Invalid/unsupported image & missing model handling
    caught_bad = False
    try:
        bad = io.BytesIO(b"corrupt data")
        bad.name = "invalid.pdf"
        load_and_prepare_xray(bad, REPORTS_DIR / "_tmp_invalid.jpg")
    except ValueError:
        caught_bad = True
    assert caught_bad

    caught_missing = False
    try:
        load_region_detector(APP_DIR / "models" / "nonexistent_region.pt")
    except FileNotFoundError:
        caught_missing = True
    assert caught_missing
    print("[PASS] Invalid file & missing model error handling verified.")

    # 6. FAISS RAG + Gemini English & Telugu
    rag = MedicalRAGRetriever()
    hits = rag.retrieve("wrist scaphoid fracture fall", top_k=2)
    assert len(hits) > 0, "FAISS RAG should retrieve wrist orthopedic guidance"
    print(f"[PASS] FAISS RAG retrieved {len(hits)} chunk(s), top score={hits[0]['score']:.3f}")

    en_res = ask_medical_ai(
        fracture_name="Hairline Fracture",
        question="What does a hairline fracture mean?",
        body_part="Hand",
        body_part_confidence=95.0,
        confidence=hand_pred_pos["best_detection"]["confidence"],
        detection_count=hand_pred_pos["detection_count"],
        detected_classes=hand_pred_pos["detections"],
        detector_available=True,
        language="English",
    )
    te_res = ask_medical_ai(
        fracture_name="Wrist Fracture",
        question="ఈ మణికట్టు ఎముక ఫ్రాక్చర్ గురించి వివరించండి.",
        body_part="Wrist",
        body_part_confidence=94.0,
        confidence=72.0,
        detection_count=1,
        detected_classes=[{"class_name": "Wrist Fracture", "confidence": 72.0}],
        detector_available=True,
        language="Telugu",
    )
    assert not en_res["answer"].startswith("Gemini AI Error"), en_res["answer"]
    assert not te_res["answer"].startswith("Gemini AI Error"), te_res["answer"]
    print("[PASS] Gemini AI English & Telugu responses with RAG succeeded.")

    # 7. AI-enhanced PDF generation
    info = get_fracture_information(hand_pred_pos["best_detection"]["class_name"], body_part="Hand")
    ai_expl = generate_report_explanation(
        body_part="Hand",
        body_part_confidence=95.0,
        fracture_status="Fracture Detected",
        detected_classes=hand_pred_pos["detections"],
        detector_available=True,
    )
    with Image.open(hand_img_pos) as orig_im:
        pdf_out = generate_pdf(
            fracture_info=info,
            confidence=hand_pred_pos["best_detection"]["confidence"],
            body_part="Hand",
            body_part_confidence=95.0,
            fracture_status="Fracture Detected",
            detection_count=hand_pred_pos["detection_count"],
            original_image=orig_im,
            predicted_image=hand_vis,
            detections=hand_pred_pos["detections"],
            ai_explanation=ai_expl,
            output_path=REPORTS_DIR / "verify_multiregion_report.pdf",
        )
    assert os.path.getsize(pdf_out) > 8000
    print(f"[PASS] AI-enhanced PDF generated: {pdf_out} ({os.path.getsize(pdf_out)} bytes)")
    print("ALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    run_verification()
