"""Streamlit application for Multi-Region Bone Fracture Detection (7 Body Regions)."""

from __future__ import annotations

import datetime
import os
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from body_part_classifier import (
    CLASS_MAPPING_PATH,
    CLASSIFIER_WEIGHTS_PATH,
    load_body_part_classifier,
    predict_body_part,
)
from chatbot import get_fracture_information
from fracture_detector import (
    ALL_REGIONS,
    detect_fracture_for_region,
    get_region_detector_status,
    load_detector_registry,
    load_region_detector,
)
from gemini_chatbot import ask_medical_ai, generate_report_explanation
from pdf_report import generate_pdf
from utils.image_processing import create_detection_visualization, load_and_prepare_xray

APP_DIR = Path(__file__).resolve().parent
TEMP_IMAGE_PATH = APP_DIR / "temp_xray.jpg"

st.set_page_config(
    page_title="Multi-Region AI Bone Fracture Detection",
    page_icon="🦴",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .status-banner {
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 12px;
        border-left: 5px solid #2563eb;
        background-color: rgba(37, 99, 235, 0.08);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# CACHED MODEL LOADERS
# ============================================================

@st.cache_resource(show_spinner=False)
def get_cached_body_classifier(weights_mtime: float):
    """Load and cache the 7-class body-part classifier."""
    return load_body_part_classifier(CLASSIFIER_WEIGHTS_PATH, CLASS_MAPPING_PATH)


@st.cache_resource(show_spinner=False)
def get_cached_yolo_detector(model_path_str: str, weights_mtime: float):
    """Load and cache a region-specific YOLOv8 fracture detector."""
    return load_region_detector(model_path_str)


# ============================================================
# IMAGE QUALITY CHECK
# ============================================================

def assess_image_quality(pil_image) -> dict:
    """Check resolution and Laplacian sharpness without blocking valid radiographs."""
    w, h = pil_image.size
    gray = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    warnings = []
    if min(w, h) < 128:
        warnings.append(f"Low image resolution ({w}x{h}px); results may be less reliable.")
    if blur_score < 20.0:
        warnings.append(f"Image appears blurry (sharpness score: {blur_score:.1f}).")
    return {"width": w, "height": h, "sharpness": blur_score, "warnings": warnings}


# ============================================================
# SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "analysis_done": False,
    "last_file_sig": None,
    "body_part_result": None,
    "detector_status": None,
    "fracture_detected": False,
    "fracture_status_label": "",
    "fracture_info": None,
    "confidence": 0.0,
    "detection_count": 0,
    "detected_classes": [],
    "original_image": None,
    "predicted_image": None,
    "quality_info": None,
    "ai_explanation": None,
    "generated_pdf_bytes": None,
    "generated_pdf_name": None,
    "chat_history": [],
    "detection_history": [],
    "uploader_key": 0,
}

for k, v in DEFAULT_STATE.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_current_analysis(clear_all: bool = False) -> None:
    """Clear active prediction state (and optionally full history + uploader)."""
    for key in (
        "analysis_done",
        "last_file_sig",
        "body_part_result",
        "detector_status",
        "fracture_detected",
        "fracture_status_label",
        "fracture_info",
        "confidence",
        "detection_count",
        "detected_classes",
        "original_image",
        "predicted_image",
        "quality_info",
        "ai_explanation",
        "generated_pdf_bytes",
        "generated_pdf_name",
    ):
        st.session_state[key] = DEFAULT_STATE[key]
    if clear_all:
        st.session_state.chat_history = []
        st.session_state.uploader_key += 1


# ============================================================
# SIDEBAR: STATUS, LANGUAGE & CONTROLS
# ============================================================

with st.sidebar:
    st.header("⚙️ Controls & Region Status")

    selected_language = st.radio(
        "🌐 Assistant Language",
        options=["English", "Telugu"],
        horizontal=True,
        help="Choose English or Telugu (తెలుగు) for Gemini AI medical explanations.",
    )

    if st.button("🔄 Clear / Reset Analysis", use_container_width=True):
        reset_current_analysis(clear_all=True)
        st.rerun()

    st.divider()
    st.subheader("🩻 Supported Body Regions (7)")
    registry = load_detector_registry()
    for reg in ALL_REGIONS:
        st_info = get_region_detector_status(reg)
        if st_info["available"]:
            st.success(f"**{reg}**: Classifier + YOLOv8 Detector Ready")
        else:
            st.warning(f"**{reg}**: Classifier Ready | Detector Pending BBox Data")

    st.divider()
    st.caption(
        "Model files are loaded dynamically from `models/` and `models/detector_registry.json`."
    )


# ============================================================
# MAIN HEADER
# ============================================================

st.title(
    "🦴 Multi-Region AI-Based Bone Fracture Detection Using X-Ray Images"
)
st.caption(
    "Automatic 7-Region Body-Part Identification (MobileNetV3) • YOLOv8 Fracture Localization • "
    "FAISS Medical RAG • Gemini AI (English & Telugu) • PDF Reporting"
)
st.write(
    "Upload a plain musculoskeletal X-ray radiograph. The system automatically identifies the "
    "anatomical body region (**Hand, Knee, Elbow, Arm, Shoulder, Ankle, or Wrist**), routes "
    "only to a validated YOLOv8 detector for that region, and provides educational AI assistance."
)


# ============================================================
# LOAD BODY-PART CLASSIFIER
# ============================================================

classifier_model = None
classifier_classes = None

if not CLASSIFIER_WEIGHTS_PATH.exists():
    st.error("❌ Body-part classifier weights (`models/body_part_classifier.pt`) were not found.")
    st.info("Run `python train_body_classifier.py` inside `Bone_Fracture_Detection_App` to train the classifier.")
else:
    try:
        classifier_model, classifier_classes = get_cached_body_classifier(
            CLASSIFIER_WEIGHTS_PATH.stat().st_mtime
        )
    except Exception as exc:
        st.error("❌ Unable to load the body-part classifier.")
        st.exception(exc)


# ============================================================
# STEP 1 & 2: UPLOAD & VALIDATE X-RAY
# ============================================================

st.divider()
st.subheader("📤 Step 1: Upload X-Ray Image")

uploaded_file = st.file_uploader(
    "Choose an X-ray image (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
    key=f"xray_uploader_{st.session_state.uploader_key}",
)

if uploaded_file is not None:
    file_sig = (uploaded_file.name, uploaded_file.size)
    if st.session_state.last_file_sig != file_sig:
        reset_current_analysis(clear_all=False)
        st.session_state.last_file_sig = file_sig

    try:
        image = load_and_prepare_xray(uploaded_file, TEMP_IMAGE_PATH)
    except ValueError as exc:
        st.error(f"❌ Invalid or unsupported image: {exc}")
        st.stop()
    except Exception as exc:
        st.error("❌ Unable to read the uploaded file as an X-ray image.")
        st.exception(exc)
        st.stop()

    quality = assess_image_quality(image)
    for warn in quality["warnings"]:
        st.warning(f"⚠️ {warn}")

    prev_col1, prev_col2 = st.columns([2, 1])
    with prev_col1:
        st.image(image, caption=f"Uploaded X-Ray ({quality['width']}×{quality['height']}px)", use_container_width=True)
    with prev_col2:
        st.markdown("**Image Readiness Check**")
        st.write(f"• Dimensions: `{quality['width']} × {quality['height']} px`")
        st.write(f"• Sharpness metric: `{quality['sharpness']:.1f}`")
        analyze_clicked = st.button(
            "🔍 Identify Body Region & Detect Fracture",
            type="primary",
            use_container_width=True,
            disabled=(classifier_model is None),
        )

    # ========================================================
    # STEP 3 - 6: CLASSIFY BODY PART & ROUTE TO DETECTOR
    # ========================================================
    if analyze_clicked and classifier_model is not None and classifier_classes is not None:
        with st.spinner("Running automatic body-part classification..."):
            bp_res = predict_body_part(image, classifier_model, classifier_classes)

        st.session_state.body_part_result = bp_res
        st.session_state.original_image = image
        st.session_state.quality_info = quality
        st.session_state.analysis_done = True

        detected_region = bp_res["region"]
        bp_conf = bp_res["confidence"]

        if bp_res["is_uncertain"]:
            st.session_state.detector_status = {
                "region": detected_region,
                "available": False,
                "validated": False,
                "reason": "Body-part classification confidence is below the reliability threshold.",
            }
            st.session_state.fracture_detected = False
            st.session_state.fracture_status_label = "Uncertain Body Region — Detector Not Run"
            st.session_state.predicted_image = image
            st.session_state.detection_count = 0
            st.session_state.detected_classes = []
            st.session_state.confidence = 0.0
            st.session_state.fracture_info = get_fracture_information("Uncertain", body_part=detected_region)
        else:
            det_status = get_region_detector_status(detected_region)
            st.session_state.detector_status = det_status

            if not det_status["available"]:
                st.session_state.fracture_detected = False
                st.session_state.fracture_status_label = f"Validated YOLOv8 Detector Unavailable for {detected_region}"
                st.session_state.predicted_image = image
                st.session_state.detection_count = 0
                st.session_state.detected_classes = []
                st.session_state.confidence = 0.0
                st.session_state.fracture_info = get_fracture_information(
                    f"{detected_region} Fracture", body_part=detected_region
                )
            else:
                with st.spinner(f"Running validated YOLOv8 {detected_region} fracture detector..."):
                    model_path = det_status["model_path"]
                    yolo_model = get_cached_yolo_detector(
                        str(model_path), model_path.stat().st_mtime
                    )
                    pred = detect_fracture_for_region(yolo_model, TEMP_IMAGE_PATH, conf=0.25)

                result = pred["result"]
                detections = pred["detections"]
                det_count = pred["detection_count"]

                st.session_state.detection_count = det_count
                st.session_state.detected_classes = detections

                if det_count > 0 and result is not None:
                    best = pred["best_detection"]
                    best_cls = best["class_name"]
                    best_conf = best["confidence"]
                    info = get_fracture_information(best_cls, body_part=detected_region)
                    plotted = create_detection_visualization(result)

                    st.session_state.fracture_detected = True
                    st.session_state.fracture_status_label = "Fracture Detected"
                    st.session_state.fracture_info = info
                    st.session_state.confidence = best_conf
                    st.session_state.predicted_image = plotted
                else:
                    st.session_state.fracture_detected = False
                    st.session_state.fracture_status_label = (
                        "No fracture detected by the model. This does not rule out a fracture."
                    )
                    st.session_state.fracture_info = get_fracture_information(
                        f"{detected_region} Fracture", body_part=detected_region
                    )
                    st.session_state.confidence = 0.0
                    st.session_state.predicted_image = (
                        create_detection_visualization(result) if result is not None else image
                    )

        # Record in Detection History
        st.session_state.detection_history.insert(
            0,
            {
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "filename": uploaded_file.name,
                "region": detected_region if not bp_res["is_uncertain"] else f"Uncertain ({detected_region})",
                "region_conf": f"{bp_conf:.2f}%",
                "status": st.session_state.fracture_status_label,
                "detections": st.session_state.detection_count,
                "top_conf": f"{st.session_state.confidence:.2f}%",
            },
        )


# ============================================================
# STEP 7 - 12: DISPLAY RESULTS
# ============================================================

if st.session_state.analysis_done and st.session_state.body_part_result is not None:
    bp_res = st.session_state.body_part_result
    det_status = st.session_state.detector_status or {}
    region = bp_res["region"]
    bp_conf = bp_res["confidence"]
    orig_img = st.session_state.original_image
    pred_img = st.session_state.predicted_image
    det_count = st.session_state.detection_count
    confidence = st.session_state.confidence
    detections = st.session_state.detected_classes
    info = st.session_state.fracture_info or {}

    st.divider()
    st.subheader("🧠 Step 2: Automatic Body-Part Identification")

    if bp_res["is_uncertain"]:
        st.warning(
            f"⚠️ **Uncertain Body-Region Classification** — Top guess: `{region}` "
            f"({bp_conf:.2f}%, threshold: {bp_res['threshold_pct']:.0f}%). "
            "Please upload a clearer X-ray image of a supported region "
            "(Hand, Knee, Elbow, Arm, Shoulder, Ankle, or Wrist) instead of running an inappropriate detector."
        )
    else:
        st.success(f"✅ **Supported Body Region Detected:** `{region}` ({bp_conf:.2f}% confidence)")

    alt_cols = st.columns(len(bp_res["alternatives"]))
    for col, alt in zip(alt_cols, bp_res["alternatives"]):
        col.metric(f"Candidate: {alt['region']}", f"{alt['confidence']:.2f}%")

    # Fracture Detection Display
    st.divider()
    st.subheader(f"🦴 Step 3: YOLOv8 Fracture Analysis ({region})")

    if bp_res["is_uncertain"]:
        st.info("Fracture detection skipped because the body region could not be identified reliably.")
    elif not det_status.get("available"):
        st.warning(f"⚠️ **Required Fracture Detector Unavailable for `{region}`**")
        st.info(
            f"{det_status.get('reason', 'No validated bounding-box model available.')}\n\n"
            "To enable bounding-box fracture detection for this region, place a YOLO-annotated "
            "dataset into `D:\\Major Project\\Datasets\\manual_downloads\\`, import it via "
            "`import_manual_dataset.py`, and train with `train_fracture_detector.py`."
        )
        if orig_img is not None:
            st.image(orig_img, caption=f"Identified {region} X-Ray", width=420)
    else:
        col_left, col_right = st.columns(2, gap="large")
        with col_left:
            st.markdown("**Original X-Ray**")
            st.image(orig_img, use_container_width=True)
        with col_right:
            st.markdown("**Predicted X-Ray (YOLOv8 Bounding Boxes)**")
            st.image(pred_img, use_container_width=True)

        if st.session_state.fracture_detected:
            st.success(
                f"✅ **Fracture Detected ({region})** — {det_count} region(s) localized."
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("🩻 Body Region", region)
            m2.metric("🦴 Fracture Class", info.get("name", "Fracture"))
            m3.metric("🎯 Top Confidence", f"{confidence:.2f}%")
            m4.metric("📦 Detections", det_count)

            st.progress(min(confidence / 100.0, 1.0))

            with st.expander("🔎 Detection Details"):
                for idx, det in enumerate(detections, start=1):
                    st.write(
                        f"**Region {idx}** | Class: `{det['class_name']}` | "
                        f"Confidence: `{det['confidence']:.2f}%`"
                    )
        else:
            st.info("ℹ️ **No fracture detected by the model. This does not rule out a fracture.**")
            st.warning(
                "If pain, swelling, deformity, or restricted movement is present, consult a "
                "qualified radiologist or orthopedic specialist."
            )

        with st.expander("📚 Fracture Educational Overview"):
            st.write(f"**Description:** {info.get('description', 'N/A')}")
            if info.get("causes"):
                st.write("**Common Causes:** " + ", ".join(info["causes"]))
            if info.get("treatment"):
                st.write("**General Care Approaches:** " + ", ".join(info["treatment"]))
            if info.get("warning"):
                st.warning(info["warning"])

    # ========================================================
    # PDF REPORT GENERATION
    # ========================================================
    with st.expander("📄 Download AI-Enhanced PDF Report"):
        include_ai_summary = st.checkbox(
            "Include Gemini educational summary paragraph in PDF",
            value=True,
        )
        if st.button("🛠️ Generate PDF Report", use_container_width=True):
            with st.spinner("Generating AI-enhanced PDF report..."):
                ai_note = None
                if include_ai_summary:
                    ai_note = generate_report_explanation(
                        body_part=region,
                        body_part_confidence=bp_conf,
                        fracture_status=st.session_state.fracture_status_label,
                        detected_classes=detections,
                        detector_available=bool(det_status.get("available")),
                    )
                    st.session_state.ai_explanation = ai_note

                pdf_file = generate_pdf(
                    fracture_info=info,
                    confidence=confidence,
                    body_part=region,
                    body_part_confidence=bp_conf,
                    fracture_status=st.session_state.fracture_status_label,
                    detection_count=det_count,
                    original_image=orig_img,
                    predicted_image=pred_img,
                    detections=detections,
                    ai_explanation=ai_note,
                )
                with open(pdf_file, "rb") as f_pdf:
                    st.session_state.generated_pdf_bytes = f_pdf.read()
                st.session_state.generated_pdf_name = f"Bone_Fracture_Report_{region}.pdf"

        if st.session_state.generated_pdf_bytes is not None:
            st.download_button(
                label="📥 Download PDF Medical Summary",
                data=st.session_state.generated_pdf_bytes,
                file_name=st.session_state.generated_pdf_name or "Bone_Fracture_Report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )


# ============================================================
# GEMINI AI MEDICAL ASSISTANT (ENGLISH / TELUGU + FAISS RAG)
# ============================================================

st.divider()
st.subheader(f"🤖 Gemini AI Medical Assistant ({selected_language})")

if st.session_state.analysis_done and st.session_state.body_part_result is not None:
    bp_ctx = st.session_state.body_part_result
    st.caption(
        f"Active Context: **{bp_ctx['region']}** ({bp_ctx['confidence']:.2f}%) | "
        f"Status: **{st.session_state.fracture_status_label}** | "
        f"Language: **{selected_language}**"
    )

placeholder_text = (
    "Example: ఈ X-ray ఫలితం గురించి మరియు నేను ఎప్పుడు డాక్టర్‌ను సంప్రదించాలి అనేది వివరించండి."
    if selected_language == "Telugu"
    else "Example: Explain what these bounding boxes and confidence scores mean, and when to see an orthopedist."
)

question = st.text_input("Ask a question about the X-ray findings or bone fractures:", placeholder=placeholder_text)

if st.button("💬 Ask Gemini AI", use_container_width=True):
    if question.strip() == "":
        st.warning("Please enter a question.")
    else:
        with st.spinner(f"Retrieving medical knowledge and generating {selected_language} response..."):
            bp_ctx = st.session_state.body_part_result or {}
            det_status = st.session_state.detector_status or {}
            ctx_region = bp_ctx.get("region", "General Musculoskeletal")
            ctx_bp_conf = bp_ctx.get("confidence")
            ctx_frac_name = (
                st.session_state.fracture_info.get("name", st.session_state.fracture_status_label)
                if st.session_state.fracture_info
                else "General Bone Fracture Question"
            )

            res_ai = ask_medical_ai(
                fracture_name=ctx_frac_name,
                question=question,
                body_part=ctx_region,
                body_part_confidence=ctx_bp_conf,
                confidence=st.session_state.confidence if st.session_state.analysis_done else None,
                detection_count=st.session_state.detection_count if st.session_state.analysis_done else None,
                detected_classes=st.session_state.detected_classes,
                detector_available=bool(det_status.get("available", True)),
                language=selected_language,
                use_rag=True,
            )
            answer_text = res_ai["answer"]
            sources = res_ai.get("sources", [])

            st.session_state.chat_history.append(("user", f"[{selected_language}] {question}"))
            st.session_state.chat_history.append(("assistant", answer_text))

            st.info(answer_text)
            if sources:
                st.caption("📚 Retrieved Medical References (FAISS RAG): " + " | ".join(sources))

if st.session_state.chat_history:
    with st.expander("💬 Conversation History"):
        for role, msg in st.session_state.chat_history:
            st.markdown(f"**{'👤 You' if role == 'user' else '🤖 Gemini'}:** {msg}")

if st.session_state.detection_history:
    with st.expander("🕒 Detection History (This Session)"):
        st.dataframe(st.session_state.detection_history, use_container_width=True)


# ============================================================
# MEDICAL DISCLAIMER
# ============================================================

st.divider()
st.subheader("⚠️ Medical Disclaimer")
st.caption(
    "This application is developed for educational and research purposes only. "
    "Predictions from the body-part classifier and YOLOv8 detectors are NOT a confirmed "
    "medical diagnosis. Always consult a qualified radiologist or orthopedic specialist."
)
