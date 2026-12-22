"""Image validation, RGB/BGR handling, and bounding-box visualization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import IO, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_and_prepare_xray(
    uploaded_file: Union[str, Path, IO[bytes]],
    temp_output_path: str | Path,
) -> Image.Image:
    """Validate an uploaded X-ray file, convert to RGB, and save a clean JPEG for inference."""
    filename = getattr(uploaded_file, "name", None)
    if filename:
        ext = Path(filename).suffix.lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. Please upload a JPG, JPEG, or PNG X-ray image."
            )

    try:
        pil_img = Image.open(uploaded_file)
        pil_img.load()
        arr = np.array(pil_img)
        if arr.dtype != np.uint8 or pil_img.mode.startswith("I"):
            arr_f = arr.astype(np.float32)
            mn, mx = float(arr_f.min()), float(arr_f.max())
            if mx > mn:
                arr_u8 = ((arr_f - mn) * (255.0 / (mx - mn))).clip(0, 255).astype(np.uint8)
            else:
                arr_u8 = np.zeros_like(arr_f, dtype=np.uint8)
            rgb_img = Image.fromarray(arr_u8).convert("RGB")
        else:
            rgb_img = pil_img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(
            "Unable to decode the uploaded file as a valid X-ray image."
        ) from exc

    out_path = Path(temp_output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb_img.save(out_path, format="JPEG", quality=95)
    return rgb_img


def create_detection_visualization(result) -> Image.Image:
    """Render YOLOv8 bounding boxes, class labels, and confidence scores onto an RGB PIL image."""
    # result.orig_img is a BGR NumPy array from OpenCV/Ultralytics; convert BGR -> RGB
    bgr_image = result.orig_img.copy()
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    output_image = Image.fromarray(rgb_image)
    draw = ImageDraw.Draw(output_image)

    img_h, img_w = rgb_image.shape[:2]
    font_size = max(14, min(22, int(min(img_w, img_h) * 0.032)))
    box_width = max(2, min(5, int(min(img_w, img_h) * 0.006)))

    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return output_image

    for i in range(len(boxes)):
        coords = boxes.xyxy[i].cpu().numpy()
        x1, y1, x2, y2 = [int(v) for v in coords]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w - 1, x2), min(img_h - 1, y2)

        confidence = float(boxes.conf[i].item()) * 100.0
        class_id = int(boxes.cls[i].item())

        if isinstance(result.names, dict):
            class_name = result.names.get(class_id, f"Class_{class_id}")
        elif isinstance(result.names, (list, tuple)) and 0 <= class_id < len(result.names):
            class_name = result.names[class_id]
        else:
            class_name = f"Class_{class_id}"

        # Draw bounding box (never segmentation masks)
        draw.rectangle([x1, y1, x2, y2], outline="lime", width=box_width)

        label = f"{class_name} | {confidence:.2f}%"
        try:
            bbox = draw.textbbox((0, 0), label, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
        except Exception:
            text_w, text_h = len(label) * 8, font_size

        pad_x, pad_y = 6, 4
        label_x = min(x1, max(0, img_w - text_w - pad_x * 2))
        label_y = y1 - text_h - pad_y * 2 - 2
        if label_y < 0:
            label_y = min(y2 + 2, max(0, img_h - text_h - pad_y * 2))

        draw.rectangle(
            [label_x, label_y, label_x + text_w + pad_x * 2, label_y + text_h + pad_y * 2],
            fill="black",
        )
        draw.text((label_x + pad_x, label_y + pad_y), label, fill="lime", font=font)

    return output_image
