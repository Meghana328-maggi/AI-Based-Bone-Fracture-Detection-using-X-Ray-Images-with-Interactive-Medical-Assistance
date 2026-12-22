"""AI-enhanced ReportLab PDF report generator for Multi-Region X-Ray Fracture Analysis."""

from __future__ import annotations

import datetime
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

APP_DIR = Path(__file__).resolve().parent
DEFAULT_REPORTS_DIR = APP_DIR / "reports"
PROJECT_NAME = (
    "AI-Based Multi-Region Bone Fracture Detection Using X-Ray Images with Interactive Medical Assistance"
)


def _pil_or_path_to_rl_image(
    source: Union[PILImage.Image, str, Path],
    max_width: float = 2.8 * inch,
    max_height: float = 2.35 * inch,
) -> RLImage:
    """Convert a PIL Image or path into a scaled ReportLab Image flowable."""
    if isinstance(source, (str, Path)):
        pil_img = PILImage.open(source).convert("RGB")
    else:
        pil_img = source.convert("RGB")

    width_px, height_px = pil_img.size
    scale = min(max_width / max(width_px, 1), max_height / max(height_px, 1))
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=92)
    buf.seek(0)
    return RLImage(buf, width=width_px * scale, height=height_px * scale)


def generate_pdf(
    fracture_info: Dict[str, Any],
    confidence: float,
    body_part: str = "Hand",
    body_part_confidence: Optional[float] = None,
    fracture_status: str = "Fracture Detected",
    detection_count: int = 0,
    original_image: Optional[Union[PILImage.Image, str, Path]] = None,
    predicted_image: Optional[Union[PILImage.Image, str, Path]] = None,
    detections: Optional[List[Dict[str, Any]]] = None,
    ai_explanation: Optional[str] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> str:
    """Generate a structured AI-enhanced PDF report from actual model outputs."""
    DEFAULT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = (
        DEFAULT_REPORTS_DIR / "Bone_Fracture_Report.pdf"
        if output_path is None
        else Path(output_path)
    )
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    subtitle_style = ParagraphStyle(
        "ProjectSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#4B5563"),
        spaceAfter=10,
    )
    disclaimer_style = ParagraphStyle(
        "DisclaimerStyle",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#7F1D1D"),
        leading=13,
    )

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=40,
        rightMargin=40,
        topMargin=36,
        bottomMargin=36,
    )
    story = []

    story.append(Paragraph("<b>Multi-Region Bone Fracture Detection Report</b>", styles["Title"]))
    story.append(Paragraph(escape(PROJECT_NAME), subtitle_style))

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    bp_conf_str = (
        f"{float(body_part_confidence):.2f}%"
        if body_part_confidence is not None
        else "N/A"
    )
    det_classes_str = (
        ", ".join(
            f"{d.get('class_name', 'Fracture')} ({float(d.get('confidence', 0.0)):.2f}%)"
            for d in detections
        )
        if detections
        else fracture_info.get("name", "None")
    )

    summary_rows = [
        ["Date & Time of Analysis", timestamp],
        ["Identified Body Region", escape(str(body_part))],
        ["Body-Region Confidence", bp_conf_str],
        ["Fracture Detection Result", escape(str(fracture_status))],
        ["Detected Fracture Classes", escape(str(det_classes_str))],
        ["Top Detection Confidence", f"{float(confidence):.2f}%"],
        ["Number of Detections", str(int(detection_count))],
    ]
    summary_table = Table(summary_rows, colWidths=[175, 335])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F3F4F6")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#111827")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
                ("PADDING", (0, 0), (-1, -1), 5.5),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 12))

    if original_image is not None or predicted_image is not None:
        story.append(Paragraph("<b>X-Ray Visual Comparison</b>", styles["Heading2"]))
        headers = []
        cells = []
        if original_image is not None:
            headers.append(Paragraph("<b>Uploaded X-Ray</b>", styles["Normal"]))
            cells.append(_pil_or_path_to_rl_image(original_image))
        if predicted_image is not None:
            headers.append(Paragraph("<b>YOLOv8 Bounding-Box Result</b>", styles["Normal"]))
            cells.append(_pil_or_path_to_rl_image(predicted_image))

        col_w = 252 if len(cells) == 2 else 490
        img_table = Table([headers, cells], colWidths=[col_w] * len(cells))
        img_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(img_table)
        story.append(Spacer(1, 10))

    if ai_explanation:
        story.append(Paragraph("<b>AI Educational Explanation</b>", styles["Heading2"]))
        story.append(Paragraph(escape(str(ai_explanation)), styles["Normal"]))
        story.append(Spacer(1, 8))

    story.append(Paragraph("<b>Fracture Information Summary</b>", styles["Heading2"]))
    story.append(
        Paragraph(
            f"<b>Description:</b> {escape(str(fracture_info.get('description', 'N/A')))}",
            styles["Normal"],
        )
    )
    if fracture_info.get("causes"):
        story.append(Paragraph("<b>Common Causes:</b>", styles["Normal"]))
        for c in fracture_info["causes"]:
            story.append(Paragraph(f"• {escape(str(c))}", styles["Normal"]))
    if fracture_info.get("treatment"):
        story.append(Paragraph("<b>General Care Considerations:</b>", styles["Normal"]))
        for t in fracture_info["treatment"]:
            story.append(Paragraph(f"• {escape(str(t))}", styles["Normal"]))
    if fracture_info.get("warning"):
        story.append(
            Paragraph(
                f"<b>Precaution:</b> {escape(str(fracture_info['warning']))}",
                styles["Normal"],
            )
        )

    story.append(Spacer(1, 10))
    story.append(Paragraph("<b>Model Limitations</b>", styles["Heading2"]))
    story.append(
        Paragraph(
            "Automated body-part classification and YOLOv8 fracture localization are screening aids "
            "constrained by training dataset coverage, image quality, and confidence thresholds. "
            "Subtle, hairline, or occult fractures may not be detected, and regions without a validated "
            "bounding-box detector cannot provide localized fracture boxes.",
            styles["Normal"],
        )
    )

    story.append(Spacer(1, 8))
    story.append(Paragraph("<b>Medical Disclaimer</b>", styles["Heading2"]))
    story.append(
        Paragraph(
            "This report is generated for educational and research purposes only and does NOT "
            "constitute a confirmed medical diagnosis. Always consult a qualified radiologist or "
            "orthopedic physician for professional clinical evaluation and treatment.",
            disclaimer_style,
        )
    )

    doc.build(story)
    return str(pdf_path)
