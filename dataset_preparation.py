"""Phase 2 & 3 dataset preparation, deduplication, and quality auditing."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

APP_DIR = Path(__file__).resolve().parent
DATASETS_DIR = APP_DIR / "datasets"
RESULTS_DIR = APP_DIR / "results"
PUBLIC_DOWNLOADS = Path(r"D:\Major Project\Datasets\public_downloads")
FRAC_ATLAS_ZIP = Path(r"C:\Users\bhagy\Downloads\FracAtlas.zip")
CLEARWRIST_DIR = PUBLIC_DOWNLOADS / "clearwrist"
MULTIBONEX_ZIP = PUBLIC_DOWNLOADS / "MultiBoneX.zip"

SUPPORTED_REGIONS = ("hand", "knee", "elbow", "arm", "shoulder", "ankle", "wrist")
CLASSIFIER_DIR = DATASETS_DIR / "body_part_classifier"
SEED = 42

MULTIBONEX_TO_REGION = {
    "Hand": "hand",
    "LegKNEE": "knee",
    "Elbow": "elbow",
    "Forearm": "arm",
    "Humerus": "arm",
    "Shoulder": "shoulder",
    "LegANKLE": "ankle",
    "Wrist": "wrist",
}


def _to_uint8_rgb(pil_img: Image.Image) -> Image.Image:
    """Safely convert 8-bit or 16-bit (I;16/I) radiographs to 8-bit RGB without clipping to white."""
    arr = np.array(pil_img)
    if arr.dtype != np.uint8 or pil_img.mode.startswith("I"):
        arr_f = arr.astype(np.float32)
        mn = float(arr_f.min())
        mx = float(arr_f.max())
        if mx > mn:
            arr_u8 = ((arr_f - mn) * (255.0 / (mx - mn))).clip(0, 255).astype(np.uint8)
        else:
            arr_u8 = np.zeros_like(arr_f, dtype=np.uint8)
        return Image.fromarray(arr_u8).convert("RGB")
    return pil_img.convert("RGB")


def _save_pil_rgb(img_bytes_or_obj: Any, out_path: Path) -> None:
    """Decode raw bytes or PIL image (including 16-bit X-rays) and save cleanly as RGB JPEG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(img_bytes_or_obj, dict) and "bytes" in img_bytes_or_obj:
        raw = img_bytes_or_obj["bytes"]
        with Image.open(io.BytesIO(raw)) as im:
            _to_uint8_rgb(im).save(out_path, format="JPEG", quality=95)
    elif isinstance(img_bytes_or_obj, (bytes, bytearray)):
        with Image.open(io.BytesIO(img_bytes_or_obj)) as im:
            _to_uint8_rgb(im).save(out_path, format="JPEG", quality=95)
    else:
        _to_uint8_rgb(img_bytes_or_obj).save(out_path, format="JPEG", quality=95)


def prepare_clearwrist_wrist() -> Dict[str, Any]:
    """Extract ClearWrist 16-bit shards into normalized 8-bit RGB JPEGs with YOLO fracture boxes."""
    wrist_dir = DATASETS_DIR / "wrist"
    shard_map = {
        "train": ["train-01028.parquet", "train-01029.parquet"],
        "valid": ["validation-01006.parquet"],
        "test": ["test-01005.parquet"],
    }

    split_patients: Dict[str, set] = {"train": set(), "valid": set(), "test": set()}
    stats: Dict[str, Any] = {"splits": {}, "patient_overlap": {}}

    for split, shards in shard_map.items():
        img_dir = wrist_dir / split / "images"
        lbl_dir = wrist_dir / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        total, frac_imgs, norm_imgs, boxes_cnt = 0, 0, 0, 0
        for shard_name in shards:
            shard_path = CLEARWRIST_DIR / shard_name
            if not shard_path.exists():
                raise FileNotFoundError(f"Missing ClearWrist shard: {shard_path}")

            table = pq.read_table(
                shard_path,
                columns=["image", "bboxes", "patient_id", "study_number", "fracture_visible"],
            )
            df = table.to_pandas()
            for idx, row in df.iterrows():
                pid = str(row["patient_id"])
                split_patients[split].add(pid)
                stem = f"cw_{pid}_{row['study_number']}_{shard_path.stem}_{idx}"
                out_img = img_dir / f"{stem}.jpg"
                out_lbl = lbl_dir / f"{stem}.txt"

                _save_pil_rgb(row["image"], out_img)

                yolo_lines: List[str] = []
                bboxes = row["bboxes"]
                if bboxes is not None:
                    for b in bboxes:
                        if str(b.get("category", "")).lower() == "fracture":
                            xc = float(b["x_center"])
                            yc = float(b["y_center"])
                            w = float(b["width"])
                            h = float(b["height"])
                            if 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0:
                                yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

                if yolo_lines:
                    out_lbl.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
                    frac_imgs += 1
                    boxes_cnt += len(yolo_lines)
                elif int(row["fracture_visible"]) == 0:
                    out_lbl.write_text("", encoding="utf-8")
                    norm_imgs += 1
                else:
                    out_img.unlink(missing_ok=True)
                    continue
                total += 1

        stats["splits"][split] = {
            "images": total,
            "patients": len(split_patients[split]),
            "fractured": frac_imgs,
            "normal": norm_imgs,
            "boxes": boxes_cnt,
        }

    stats["patient_overlap"] = {
        "train_valid": len(split_patients["train"] & split_patients["valid"]),
        "train_test": len(split_patients["train"] & split_patients["test"]),
        "valid_test": len(split_patients["valid"] & split_patients["test"]),
    }

    yaml_text = (
        f"path: {wrist_dir.as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        "names:\n"
        "  0: Wrist Fracture\n"
    )
    (wrist_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print("[WRIST RE-EXTRACTED]", json.dumps(stats, indent=2))
    return stats


def deduplicate_yolo_region(region: str) -> int:
    """Remove duplicate image hashes within/across splits, keeping test > valid > train priority."""
    reg_dir = DATASETS_DIR / region
    seen_hashes: set[str] = set()
    removed = 0

    for sp in ("test", "valid", "train"):
        img_dir = reg_dir / sp / "images"
        lbl_dir = reg_dir / sp / "labels"
        if not img_dir.exists():
            continue
        for img_path in sorted(p for p in img_dir.iterdir() if p.is_file()):
            digest = hashlib.sha256(img_path.read_bytes()).hexdigest()
            if digest in seen_hashes:
                img_path.unlink(missing_ok=True)
                (lbl_dir / f"{img_path.stem}.txt").unlink(missing_ok=True)
                removed += 1
            else:
                seen_hashes.add(digest)
    return removed


def prepare_multibonex_datasets() -> Dict[str, Any]:
    """Extract un-augmented MultiBoneX X-rays into classification datasets (no fake bboxes)."""
    if not MULTIBONEX_ZIP.exists():
        raise FileNotFoundError(f"MultiBoneX.zip not found: {MULTIBONEX_ZIP}")

    # Collect existing hashes per region from FracAtlas/ClearWrist so we avoid duplicates
    region_hashes: Dict[str, set[str]] = {r: set() for r in SUPPORTED_REGIONS}
    for r in ("hand", "shoulder", "wrist"):
        for sp in ("train", "valid", "test"):
            img_d = DATASETS_DIR / r / sp / "images"
            if img_d.exists():
                for p in img_d.glob("*"):
                    if p.is_file():
                        region_hashes[r].add(hashlib.sha256(p.read_bytes()).hexdigest())

    # Prepare classification-only region folders for knee, elbow, arm, ankle (and supplement classifier)
    cls_rows_by_region: Dict[str, List[Dict[str, str]]] = {r: [] for r in SUPPORTED_REGIONS}
    stats: Dict[str, Any] = {r: {"train": 0, "valid": 0, "test": 0, "positive": 0, "negative": 0} for r in SUPPORTED_REGIONS}

    rng = random.Random(SEED)

    with zipfile.ZipFile(MULTIBONEX_ZIP, "r") as zf:
        # Group entries by target_region and split
        grouped: Dict[Tuple[str, str], List[Tuple[str, str, str]]] = {}
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            parts = name.split("/")
            if len(parts) < 5:
                continue
            raw_split, raw_reg, raw_lbl, fname = parts[1], parts[2], parts[3], parts[4]
            if raw_reg not in MULTIBONEX_TO_REGION:
                continue
            # Exclude aug_ files to prevent augmented duplicates across train/valid
            if fname.startswith("aug_"):
                continue
            target_reg = MULTIBONEX_TO_REGION[raw_reg]
            grouped.setdefault((target_reg, raw_split), []).append((name, raw_reg, raw_lbl))

        # Process test split first so test hashes take priority over train/valid
        for target_reg in SUPPORTED_REGIONS:
            seen_for_cls: set[str] = set()

            # 1) Test split (from MultiBoneX/test)
            test_items = grouped.get((target_reg, "test"), [])
            for zip_entry, raw_reg, raw_lbl in sorted(test_items):
                raw_bytes = zf.read(zip_entry)
                digest = hashlib.sha256(raw_bytes).hexdigest()
                if digest in seen_for_cls:
                    continue
                try:
                    with Image.open(io.BytesIO(raw_bytes)) as pim:
                        pim.verify()
                except Exception:
                    continue
                seen_for_cls.add(digest)

                cls_name = target_reg.capitalize()
                cls_out = CLASSIFIER_DIR / "test" / cls_name / f"mbx_{raw_reg}_{digest[:10]}.jpg"
                _save_pil_rgb(raw_bytes, cls_out)

                if target_reg in ("knee", "elbow", "arm", "ankle"):
                    reg_img_out = DATASETS_DIR / target_reg / "test" / "images" / f"mbx_{raw_reg}_{digest[:10]}.jpg"
                    _save_pil_rgb(raw_bytes, reg_img_out)
                    cls_rows_by_region[target_reg].append(
                        {
                            "image": reg_img_out.name,
                            "split": "test",
                            "source_anatomy": raw_reg,
                            "fracture_status": "fractured" if raw_lbl == "positive" else "normal",
                            "has_bbox": "False",
                            "source": "MultiBoneX",
                        }
                    )

                stats[target_reg]["test"] += 1
                stats[target_reg]["positive" if raw_lbl == "positive" else "negative"] += 1

            # 2) Train & Valid split (from MultiBoneX/train_valid originals, 85/15 stratified)
            tv_items = list(grouped.get((target_reg, "train_valid"), []))
            # Stratify by (raw_reg, raw_lbl)
            by_stratum: Dict[Tuple[str, str], List[Tuple[str, str, str]]] = {}
            for item in tv_items:
                by_stratum.setdefault((item[1], item[2]), []).append(item)

            valid_entries: List[Tuple[str, str, str]] = []
            train_entries: List[Tuple[str, str, str]] = []
            for key in sorted(by_stratum):
                bucket = sorted(by_stratum[key])
                rng.shuffle(bucket)
                n_val = max(1, int(round(0.15 * len(bucket))))
                valid_entries.extend(bucket[:n_val])
                train_entries.extend(bucket[n_val:])

            for sp, sp_entries in (("valid", valid_entries), ("train", train_entries)):
                for zip_entry, raw_reg, raw_lbl in sp_entries:
                    raw_bytes = zf.read(zip_entry)
                    digest = hashlib.sha256(raw_bytes).hexdigest()
                    if digest in seen_for_cls:
                        continue
                    try:
                        with Image.open(io.BytesIO(raw_bytes)) as pim:
                            pim.verify()
                    except Exception:
                        continue
                    seen_for_cls.add(digest)

                    cls_name = target_reg.capitalize()
                    cls_out = CLASSIFIER_DIR / sp / cls_name / f"mbx_{raw_reg}_{digest[:10]}.jpg"
                    _save_pil_rgb(raw_bytes, cls_out)

                    if target_reg in ("knee", "elbow", "arm", "ankle"):
                        reg_img_out = DATASETS_DIR / target_reg / sp / "images" / f"mbx_{raw_reg}_{digest[:10]}.jpg"
                        _save_pil_rgb(raw_bytes, reg_img_out)
                        cls_rows_by_region[target_reg].append(
                            {
                                "image": reg_img_out.name,
                                "split": sp,
                                "source_anatomy": raw_reg,
                                "fracture_status": "fractured" if raw_lbl == "positive" else "normal",
                                "has_bbox": "False",
                                "source": "MultiBoneX",
                            }
                        )

                    stats[target_reg][sp] += 1
                    stats[target_reg]["positive" if raw_lbl == "positive" else "negative"] += 1

    # Write classification_labels.csv for classification-only regions
    for reg in ("knee", "elbow", "arm", "ankle"):
        csv_path = DATASETS_DIR / reg / "classification_labels.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["image", "split", "source_anatomy", "fracture_status", "has_bbox", "source"],
            )
            writer.writeheader()
            writer.writerows(cls_rows_by_region[reg])

    print("[MULTIBONEX EXTRACTION DONE]", json.dumps(stats, indent=2))
    return stats


def supplement_classifier_with_wrist_and_shoulder() -> Dict[str, int]:
    """Add verified ClearWrist and FracAtlas Shoulder images into body_part_classifier splits."""
    added = {"Wrist": 0, "Shoulder": 0}
    seen_hashes: set[str] = set()
    for p in CLASSIFIER_DIR.rglob("*.jpg"):
        seen_hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())

    for reg, cls_name, limit_train in (("wrist", "Wrist", 600), ("shoulder", "Shoulder", 150)):
        for sp in ("test", "valid", "train"):
            src_dir = DATASETS_DIR / reg / sp / "images"
            if not src_dir.exists():
                continue
            imgs = sorted(p for p in src_dir.iterdir() if p.is_file())
            if sp == "train" and len(imgs) > limit_train:
                imgs = imgs[:limit_train]
            for p in imgs:
                raw = p.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                out_p = CLASSIFIER_DIR / sp / cls_name / f"{reg}_{p.stem}_{digest[:8]}.jpg"
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(raw)
                added[cls_name] += 1

    print("[CLASSIFIER SUPPLEMENT ADDED]", added)
    return added


def audit_region_dataset(region: str) -> Dict[str, Any]:
    """Audit images, duplicates, corruption, formats, and YOLO/classification labels for a region."""
    reg_dir = DATASETS_DIR / region
    hashes: Dict[str, List[str]] = {}
    formats: Dict[str, int] = {}
    corrupt: List[str] = []
    missing_labels: List[str] = []
    invalid_boxes: List[str] = []
    split_summary: Dict[str, Any] = {}

    cls_csv = reg_dir / "classification_labels.csv"
    cls_df = pd.read_csv(cls_csv) if cls_csv.exists() else None
    has_yolo_yaml = (reg_dir / "data.yaml").exists()

    for sp in ("train", "valid", "test"):
        img_dir = reg_dir / sp / "images"
        lbl_dir = reg_dir / sp / "labels"
        if not img_dir.exists():
            split_summary[sp] = {"images": 0, "fractured": 0, "normal": 0, "boxes": 0}
            continue

        images = sorted(p for p in img_dir.iterdir() if p.is_file())
        sp_frac, sp_norm, sp_boxes = 0, 0, 0

        for img_path in images:
            formats[img_path.suffix.lower()] = formats.get(img_path.suffix.lower(), 0) + 1
            digest = hashlib.sha256(img_path.read_bytes()).hexdigest()
            hashes.setdefault(digest, []).append(f"{sp}/{img_path.name}")

            try:
                with Image.open(img_path) as pim:
                    pim.verify()
                cv_img = cv2.imread(str(img_path))
                if cv_img is None or cv_img.size == 0:
                    corrupt.append(f"{sp}/{img_path.name}")
            except Exception:
                corrupt.append(f"{sp}/{img_path.name}")

            if has_yolo_yaml:
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                if not lbl_path.exists():
                    missing_labels.append(f"{sp}/{img_path.name}")
                    continue
                lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if not lines:
                    sp_norm += 1
                    continue
                sp_frac += 1
                for idx, ln in enumerate(lines, start=1):
                    parts = ln.split()
                    if len(parts) != 5:
                        invalid_boxes.append(f"{sp}/{lbl_path.name}:{idx}")
                        continue
                    try:
                        x, y, w, h = map(float, parts[1:])
                    except ValueError:
                        invalid_boxes.append(f"{sp}/{lbl_path.name}:{idx}")
                        continue
                    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                        invalid_boxes.append(f"{sp}/{lbl_path.name}:{idx}")
                    else:
                        sp_boxes += 1

        if not has_yolo_yaml and cls_df is not None:
            sub = cls_df[cls_df["split"] == sp]
            sp_frac = int((sub["fracture_status"] == "fractured").sum())
            sp_norm = int((sub["fracture_status"] == "normal").sum())

        split_summary[sp] = {
            "images": len(images),
            "fractured": sp_frac,
            "normal": sp_norm,
            "boxes": sp_boxes,
        }

    dups = [paths for paths in hashes.values() if len(paths) > 1]
    total_imgs = sum(v["images"] for v in split_summary.values())
    total_boxes = sum(v["boxes"] for v in split_summary.values())
    annotation_type = (
        "YOLO Bounding Boxes" if has_yolo_yaml else ("Classification Only (No Bounding Boxes)" if cls_df is not None else "Missing")
    )

    return {
        "region": region,
        "annotation_type": annotation_type,
        "total_images": total_imgs,
        "total_boxes": total_boxes,
        "splits": split_summary,
        "formats": formats,
        "duplicate_groups": len(dups),
        "corrupt_images": len(corrupt),
        "missing_labels": len(missing_labels),
        "invalid_boxes": len(invalid_boxes),
        "has_data_yaml": has_yolo_yaml,
    }


def audit_classifier_dataset() -> Dict[str, Any]:
    """Audit the 7-class body_part_classifier dataset for balance and zero split leakage."""
    splits_counts: Dict[str, Dict[str, int]] = {}
    hashes: Dict[str, List[str]] = {}
    corrupt = 0

    for sp in ("train", "valid", "test"):
        sp_dir = CLASSIFIER_DIR / sp
        splits_counts[sp] = {}
        if not sp_dir.exists():
            continue
        for cls_dir in sorted(d for d in sp_dir.iterdir() if d.is_dir()):
            imgs = sorted(p for p in cls_dir.iterdir() if p.is_file())
            splits_counts[sp][cls_dir.name] = len(imgs)
            for p in imgs:
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                hashes.setdefault(digest, []).append(f"{sp}/{cls_dir.name}/{p.name}")
                try:
                    with Image.open(p) as im:
                        im.verify()
                except Exception:
                    corrupt += 1

    dups = [v for v in hashes.values() if len(v) > 1]
    return {
        "splits": splits_counts,
        "duplicate_groups": len(dups),
        "corrupt_images": corrupt,
    }


def run_all_audits() -> Dict[str, Any]:
    """Audit all seven regions plus body-part classifier dataset and save JSON + Markdown reports."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    regions_report = {}
    for region in SUPPORTED_REGIONS:
        regions_report[region] = audit_region_dataset(region)

    classifier_report = audit_classifier_dataset()
    full_report = {
        "regions": regions_report,
        "body_part_classifier": classifier_report,
    }

    (RESULTS_DIR / "dataset_audit_report.json").write_text(
        json.dumps(full_report, indent=2),
        encoding="utf-8",
    )

    print("\n=== REGION DATASET AUDIT SUMMARY ===")
    for reg, info in regions_report.items():
        s = info["splits"]
        print(
            f"{reg:9s} | {info['annotation_type']:38s} | total={info['total_images']:4d} "
            f"(tr={s['train']['images']:4d}/va={s['valid']['images']:3d}/te={s['test']['images']:3d}) | "
            f"boxes={info['total_boxes']:4d} | dups={info['duplicate_groups']} | corrupt={info['corrupt_images']}"
        )

    print("\n=== 7-CLASS BODY-PART CLASSIFIER AUDIT ===")
    for sp, cls_map in classifier_report["splits"].items():
        print(f"  {sp:5s}: {cls_map}")
    print(
        f"  duplicates={classifier_report['duplicate_groups']}, corrupt={classifier_report['corrupt_images']}"
    )
    return full_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-multibonex", action="store_true")
    parser.add_argument("--reextract-wrist", action="store_true")
    parser.add_argument("--dedupe", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()

    if args.reextract_wrist:
        prepare_clearwrist_wrist()
        rem = deduplicate_yolo_region("wrist")
        print(f"[DEDUPED wrist] removed {rem} duplicate image(s)")
        # Refresh wrist_* files inside body_part_classifier/*/Wrist
        for p in CLASSIFIER_DIR.rglob("wrist_*.jpg"):
            p.unlink(missing_ok=True)
        supplement_classifier_with_wrist_and_shoulder()

    if args.dedupe or args.prepare_multibonex:
        for r in ("hand", "shoulder", "wrist"):
            rem = deduplicate_yolo_region(r)
            print(f"[DEDUPED {r}] removed {rem} duplicate image(s)")

    if args.prepare_multibonex:
        prepare_multibonex_datasets()
        supplement_classifier_with_wrist_and_shoulder()

    if args.audit or args.prepare_multibonex or args.dedupe or args.reextract_wrist:
        run_all_audits()
