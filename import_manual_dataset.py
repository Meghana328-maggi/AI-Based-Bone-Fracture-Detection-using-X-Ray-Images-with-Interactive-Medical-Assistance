"""Manual YOLO dataset importer & validator for missing anatomical regions."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from typing import Dict, List

import cv2
import yaml
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
DATASETS_DIR = APP_DIR / "datasets"
MANUAL_DOWNLOADS_DIR = Path(r"D:\Major Project\Datasets\manual_downloads")

SUPPORTED_REGIONS = ("hand", "knee", "elbow", "arm", "shoulder", "ankle", "wrist")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _validate_yolo_label(lbl_path: Path, num_classes: int | None = None) -> List[str]:
    """Return list of valid normalized YOLO lines or raise ValueError on corruption."""
    if not lbl_path.exists():
        return []
    raw_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    valid_lines: List[str] = []
    for idx, ln in enumerate(raw_lines, start=1):
        parts = ln.split()
        if len(parts) != 5:
            raise ValueError(f"Malformed YOLO line in {lbl_path.name}:{idx}: '{ln}'")
        cls_id = int(parts[0])
        if cls_id < 0 or (num_classes is not None and cls_id >= num_classes):
            raise ValueError(f"Invalid class id {cls_id} in {lbl_path.name}:{idx}")
        x, y, w, h = map(float, parts[1:])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            raise ValueError(f"Out-of-bounds box in {lbl_path.name}:{idx}: {x, y, w, h}")
        valid_lines.append(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    return valid_lines


def import_manual_yolo_dataset(
    source_dir: Path,
    target_region: str,
    class_label: str | None = None,
    merge_binary_fracture: bool = True,
) -> Dict[str, int]:
    """Validate and import a manual YOLO dataset into datasets/<target_region>/ safely."""
    region = target_region.strip().lower()
    if region not in SUPPORTED_REGIONS:
        raise ValueError(f"Unsupported region '{target_region}'. Must be one of: {SUPPORTED_REGIONS}")

    if not source_dir.exists():
        raise FileNotFoundError(f"Manual dataset source folder not found: {source_dir}")

    yaml_path = source_dir / "data.yaml"
    num_classes = None
    if yaml_path.exists():
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        names = cfg.get("names")
        if isinstance(names, (list, dict)):
            num_classes = len(names)

    target_dir = DATASETS_DIR / region
    existing_hashes = set()
    for sp in ("train", "valid", "test"):
        img_d = target_dir / sp / "images"
        img_d.mkdir(parents=True, exist_ok=True)
        (target_dir / sp / "labels").mkdir(parents=True, exist_ok=True)
        for p in img_d.glob("*"):
            if p.is_file():
                existing_hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())

    split_aliases = {
        "train": ["train"],
        "valid": ["valid", "val"],
        "test": ["test"],
    }

    counts = {"imported": 0, "skipped_duplicates": 0, "corrupt_skipped": 0, "boxes": 0}

    for target_split, candidates in split_aliases.items():
        src_split_dir = next((source_dir / c for c in candidates if (source_dir / c).exists()), None)
        if src_split_dir is None:
            continue

        src_imgs = src_split_dir / "images"
        src_lbls = src_split_dir / "labels"
        if not src_imgs.exists():
            continue

        for img_path in sorted(src_imgs.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue

            digest = hashlib.sha256(img_path.read_bytes()).hexdigest()
            if digest in existing_hashes:
                counts["skipped_duplicates"] += 1
                continue

            try:
                with Image.open(img_path) as pim:
                    pim.verify()
                cv_img = cv2.imread(str(img_path))
                if cv_img is None or cv_img.size == 0:
                    counts["corrupt_skipped"] += 1
                    continue
            except Exception:
                counts["corrupt_skipped"] += 1
                continue

            lbl_path = src_lbls / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                # Do not silently convert missing annotation into a normal label
                continue

            lines = _validate_yolo_label(lbl_path, num_classes=num_classes)
            if merge_binary_fracture and lines:
                lines = ["0 " + " ".join(ln.split()[1:]) for ln in lines]

            dest_name = f"manual_{digest[:10]}_{img_path.name}"
            shutil.copy2(img_path, target_dir / target_split / "images" / dest_name)
            (target_dir / target_split / "labels" / f"{Path(dest_name).stem}.txt").write_text(
                ("\n".join(lines) + "\n") if lines else "",
                encoding="utf-8",
            )
            existing_hashes.add(digest)
            counts["imported"] += 1
            counts["boxes"] += len(lines)

    out_yaml = target_dir / "data.yaml"
    if not out_yaml.exists():
        label = class_label or f"{region.capitalize()} Fracture"
        out_yaml.write_text(
            f"path: {target_dir.as_posix()}\n"
            "train: train/images\n"
            "val: valid/images\n"
            "test: test/images\n\n"
            "names:\n"
            f"  0: {label}\n",
            encoding="utf-8",
        )

    print(f"[MANUAL IMPORT: {region.upper()}]", counts)
    return counts


if __name__ == "__main__":
    MANUAL_DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(
        description="Validate and import a manual YOLO dataset into Bone_Fracture_Detection_App/datasets/"
    )
    parser.add_argument("--source", required=True, help="Path to manual YOLO dataset directory")
    parser.add_argument("--region", required=True, choices=SUPPORTED_REGIONS)
    parser.add_argument("--class-label", default=None)
    parser.add_argument("--preserve-classes", action="store_true")
    args = parser.parse_args()

    import_manual_yolo_dataset(
        source_dir=Path(args.source),
        target_region=args.region,
        class_label=args.class_label,
        merge_binary_fracture=not args.preserve_classes,
    )
