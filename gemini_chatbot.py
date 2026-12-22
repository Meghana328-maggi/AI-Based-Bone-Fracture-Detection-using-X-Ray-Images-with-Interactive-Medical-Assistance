"""Google Gemini medical assistant with structured prediction context, FAISS RAG, and English/Telugu support."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from google import genai
from config import GEMINI_API_KEY
from medical_rag import MedicalRAGRetriever

PREFERRED_MODELS = (
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
)

_RAG_RETRIEVER: Optional[MedicalRAGRetriever] = None


def _get_rag_retriever() -> Optional[MedicalRAGRetriever]:
    """Lazily initialize the FAISS medical retriever if knowledge documents exist."""
    global _RAG_RETRIEVER
    if _RAG_RETRIEVER is None:
        try:
            _RAG_RETRIEVER = MedicalRAGRetriever()
        except Exception:
            _RAG_RETRIEVER = None
    return _RAG_RETRIEVER


def _get_client() -> genai.Client:
    """Create a Gemini client using environment override or config.py API key."""
    api_key = os.getenv("GEMINI_API_KEY") or GEMINI_API_KEY
    if not api_key or api_key == "YOUR_API_KEY_HERE":
        raise ValueError("GEMINI_API_KEY is not configured.")
    return genai.Client(api_key=api_key)


def _call_gemini(prompt: str) -> str:
    """Call Gemini Flash models with fallback and clean error handling."""
    try:
        client = _get_client()
        last_error: Optional[Exception] = None
        for model_name in PREFERRED_MODELS:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                if response and getattr(response, "text", None):
                    return response.text
            except Exception as exc:
                last_error = exc
                continue
        return f"Gemini AI Error: {last_error}"
    except Exception as exc:
        return f"Gemini AI Error: {str(exc)}"


def ask_medical_ai(
    fracture_name: str,
    question: str,
    body_part: Optional[str] = None,
    body_part_confidence: Optional[float] = None,
    confidence: Optional[float] = None,
    detection_count: Optional[int] = None,
    detected_classes: Optional[List[Dict[str, Any]]] = None,
    detector_available: bool = True,
    language: str = "English",
    use_rag: bool = True,
) -> Dict[str, Any]:
    """Generate English or Telugu medical guidance grounded in prediction output and FAISS RAG."""
    anatomy_context = body_part if body_part else "Unspecified extremity"
    bp_conf_text = f"{body_part_confidence:.2f}%" if body_part_confidence is not None else "Not provided"
    det_conf_text = f"{confidence:.2f}%" if confidence is not None else "Not provided"
    count_text = str(detection_count) if detection_count is not None else "Not provided"

    if detected_classes:
        class_summary = "; ".join(
            f"{d.get('class_name', 'Fracture')} ({float(d.get('confidence', 0.0)):.2f}%)"
            for d in detected_classes
        )
    else:
        class_summary = fracture_name or "None"

    rag_chunks: List[Dict[str, Any]] = []
    rag_context_block = "No external reference documents retrieved."
    if use_rag:
        retriever = _get_rag_retriever()
        if retriever is not None:
            rag_query = f"{anatomy_context} {fracture_name} {question}".strip()
            rag_chunks = retriever.retrieve(rag_query, top_k=3)
            if rag_chunks:
                rag_context_block = "\n".join(
                    f"- [{c['source']} | {c['heading']}]: {c['text']}"
                    for c in rag_chunks
                )

    lang_instruction = (
        "Respond clearly in Telugu (తెలుగు) using simple, patient-friendly Telugu phrasing, "
        "while keeping technical labels (e.g., body-region names, YOLOv8 class names, and percentages) clear."
        if language.strip().lower() == "telugu"
        else "Respond clearly in English using simple, patient-friendly language."
    )

    detector_limitation = (
        "A validated YOLOv8 bounding-box fracture detector ran for this body region."
        if detector_available
        else (
            f"Note: A validated YOLOv8 bounding-box fracture detector is NOT yet available for {anatomy_context}. "
            "Do NOT claim or invent a fracture detection result."
        )
    )

    prompt = f"""
You are an educational medical information assistant inside an AI-based multi-region bone fracture detection system.

Structured X-ray Analysis Context:
- Identified Body Region: {anatomy_context} (Classifier Confidence: {bp_conf_text})
- Detector Status: {detector_limitation}
- Detected Fracture Summary: {class_summary}
- Top Detection Confidence: {det_conf_text}
- Number of Detections: {count_text}
- Model Limitations: YOLOv8n edge CPU screening model; bounding boxes highlight visual suspicion and cannot replace radiologist review or detect all subtle/occult fractures.

Retrieved Medical Reference Knowledge:
{rag_context_block}

User Question:
{question}

Strict Instructions:
1. {lang_instruction}
2. Ground your general explanation in the retrieved reference knowledge above when relevant, and mention the reference section when used.
3. Explain what bounding boxes and confidence scores mean if relevant.
4. Do NOT invent or independently confirm a fracture that the detection model did not detect.
5. Do NOT claim a confirmed medical diagnosis, prescribe medications, or provide personalized treatment plans.
6. Emphasize when qualified orthopedic or radiologist evaluation is important and end with a clear medical disclaimer.
"""

    answer_text = _call_gemini(prompt)
    return {
        "answer": answer_text,
        "sources": [f"{c['source']} ({c['heading']})" for c in rag_chunks],
        "language": language,
    }


def generate_report_explanation(
    body_part: str,
    body_part_confidence: float,
    fracture_status: str,
    detected_classes: List[Dict[str, Any]],
    detector_available: bool = True,
) -> str:
    """Generate a brief educational paragraph for inclusion in the PDF report."""
    if not detector_available:
        summary = f"No validated bounding-box detector is currently available for {body_part}."
    elif detected_classes:
        summary = ", ".join(
            f"{d.get('class_name')} ({float(d.get('confidence', 0.0)):.2f}%)"
            for d in detected_classes
        )
    else:
        summary = "No fracture detected by the YOLOv8 model."

    prompt = f"""
Write one concise, clear 3-4 sentence educational paragraph in English summarizing this X-ray screening output for a medical summary report:
- Body Region: {body_part} ({body_part_confidence:.2f}% classifier confidence)
- Fracture Status: {fracture_status}
- Detections: {summary}

Rules:
- Explain in plain language without diagnosing the patient.
- Do not invent findings beyond the detections listed above.
- Recommend clinical review by a qualified radiologist or orthopedic doctor.
"""
    result = _call_gemini(prompt)
    if result.startswith("Gemini AI Error:"):
        return (
            f"Automated screening classified the radiograph as {body_part} ({body_part_confidence:.2f}% confidence). "
            f"Status: {fracture_status}. This AI summary is for educational reference only and requires "
            "confirmation by a qualified radiologist or orthopedic specialist."
        )
    return result.strip()
