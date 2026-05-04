from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import tarfile
from collections import Counter
from pathlib import Path

from PIL import Image


RAW_TO_ASCII = {
    "ground": "ground",
    "safebelt": "safebelt",
    "offground": "offground",
    "监护袖章(红only)": "red_armband",
}
RAW_TO_CLASS_ID = {label: idx for idx, label in enumerate(RAW_TO_ASCII)}
CLASS_NAMES = [RAW_TO_ASCII[label] for label in RAW_TO_ASCII]


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare the Tianchi power-worksite dataset for YOLO training.")
    parser.add_argument("--train-csv", default="datasets/raw/3train_rname(1).csv")
    parser.add_argument("--test-csv", default="datasets/raw/3_testa_user.csv")
    parser.add_argument("--train-tar", default="datasets/raw/3_images.tar.gz")
    parser.add_argument("--test-tar", default="datasets/raw/3_test_imagesa.tar.gz")
    parser.add_argument("--output-root", default="datasets/tianchi_power_yolo")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-extract", action="store_true", help="Reuse previously extracted raw images.")
    return parser.parse_args()


def ensure_within_root(root: Path, name: str) -> Path:
    resolved_root = root.resolve()
    target = (resolved_root / name).resolve()
    if target != resolved_root and not str(target).startswith(str(resolved_root) + os.sep):
        raise ValueError(f"Unsafe archive member path: {name}")
    return target


def safe_extract(archive_path: Path, target_dir: Path):
    target_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            ensure_within_root(target_dir, member.name)
        tar.extractall(target_dir)


def reset_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def make_symlink(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    rel_src = os.path.relpath(src, dst.parent)
    dst.symlink_to(rel_src)


def write_data_yaml(path: Path, dataset_root: Path):
    lines = [
        f"path: {dataset_root}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    for idx, name in enumerate(CLASS_NAMES):
        lines.append(f"  {idx}: {name}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_test_csv(path: Path):
    image_urls = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if row:
                image_urls.append(row[0])
    return image_urls


def clip_box(geometry, width: int, height: int):
    if len(geometry) != 4:
        return None
    x1, y1, x2, y2 = map(float, geometry)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1 = min(max(x1, 0.0), float(width))
    x2 = min(max(x2, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    y2 = min(max(y2, 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def bbox_to_yolo(box, width: int, height: int):
    x1, y1, x2, y2 = box
    xc = ((x1 + x2) * 0.5) / width
    yc = ((y1 + y2) * 0.5) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return xc, yc, bw, bh


def load_train_rows(path: Path):
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) != 6:
                raise ValueError(f"Unexpected column count {len(row)} in row: {row[:3]}")
            rows.append(row)
    return rows


def materialize_split(records, image_dir: Path, label_dir: Path):
    seen_names = set()
    for record in records:
        image_name = record["image_name"]
        if image_name in seen_names:
            raise ValueError(f"Duplicate basename found in split: {image_name}")
        seen_names.add(image_name)
        make_symlink(record["image_path"], image_dir / image_name)
        label_path = label_dir / f"{Path(image_name).stem}.txt"
        content = "\n".join(record["label_lines"])
        label_path.write_text(content + ("\n" if content else ""), encoding="utf-8")


def main():
    args = parse_args()
    train_csv = Path(args.train_csv).resolve()
    test_csv = Path(args.test_csv).resolve()
    train_tar = Path(args.train_tar).resolve()
    test_tar = Path(args.test_tar).resolve()
    output_root = Path(args.output_root).resolve()

    raw_train_root = output_root / "_raw" / "train"
    raw_test_root = output_root / "_raw" / "test"
    train_images_dir = output_root / "images" / "train"
    val_images_dir = output_root / "images" / "val"
    test_images_dir = output_root / "images" / "test"
    train_labels_dir = output_root / "labels" / "train"
    val_labels_dir = output_root / "labels" / "val"
    meta_dir = output_root / "meta"

    if not args.skip_extract:
        safe_extract(train_tar, raw_train_root)
        safe_extract(test_tar, raw_test_root)

    raw_train_image_root = raw_train_root / "3_images"
    raw_test_image_root = raw_test_root / "3_test_imagesa"
    if not raw_train_image_root.exists():
        raise FileNotFoundError(f"Missing extracted train images at {raw_train_image_root}")
    if not raw_test_image_root.exists():
        raise FileNotFoundError(f"Missing extracted test images at {raw_test_image_root}")

    for directory in (train_images_dir, val_images_dir, test_images_dir, train_labels_dir, val_labels_dir, meta_dir):
        reset_dir(directory)

    rows = load_train_rows(train_csv)
    random.seed(args.seed)

    valid_records = []
    label_counter = Counter()
    skipped_invalid = 0
    skipped_unknown = 0
    skipped_bad_box = 0
    empty_images = 0

    for row in rows:
        image_rel = row[4]
        payload = json.loads(row[5])
        if str(payload.get("labels", {}).get("invalid", "false")).lower() == "true":
            skipped_invalid += 1
            continue

        image_path = raw_train_root / image_rel
        if not image_path.exists():
            raise FileNotFoundError(f"CSV image is missing after extraction: {image_path}")

        with Image.open(image_path) as image:
            width, height = image.size

        yolo_lines = []
        for item in payload.get("items", []):
            if item.get("meta", {}).get("type") != "BBOX":
                continue
            raw_label = item.get("labels", {}).get("标签")
            if raw_label not in RAW_TO_CLASS_ID:
                skipped_unknown += 1
                continue
            box = clip_box(item.get("meta", {}).get("geometry", []), width, height)
            if box is None:
                skipped_bad_box += 1
                continue
            xc, yc, bw, bh = bbox_to_yolo(box, width, height)
            class_id = RAW_TO_CLASS_ID[raw_label]
            yolo_lines.append(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            label_counter[raw_label] += 1

        if not yolo_lines:
            empty_images += 1

        valid_records.append({"image_path": image_path, "image_name": image_path.name, "label_lines": yolo_lines})

    if not valid_records:
        raise RuntimeError("No valid training records were parsed from the CSV.")

    random.shuffle(valid_records)
    val_count = int(len(valid_records) * args.val_ratio)
    if args.val_ratio > 0 and val_count == 0:
        val_count = 1
    val_records = valid_records[:val_count]
    train_records = valid_records[val_count:]

    materialize_split(train_records, train_images_dir, train_labels_dir)
    materialize_split(val_records, val_images_dir, val_labels_dir)

    for image_path in sorted(raw_test_image_root.iterdir()):
        if image_path.is_file():
            make_symlink(image_path, test_images_dir / image_path.name)

    test_image_urls = load_test_csv(test_csv)
    test_csv_names = {Path(image_url).name for image_url in test_image_urls}
    linked_test_names = {path.name for path in test_images_dir.iterdir() if path.is_symlink()}
    if test_csv_names != linked_test_names:
        raise RuntimeError("Test CSV image list does not match the extracted test archive.")

    write_data_yaml(output_root / "data.yaml", output_root)
    shutil.copy2(train_csv, meta_dir / train_csv.name)
    shutil.copy2(test_csv, meta_dir / test_csv.name)
    (meta_dir / "label_map.json").write_text(
        json.dumps(
            {
                "raw_to_ascii": RAW_TO_ASCII,
                "raw_to_class_id": RAW_TO_CLASS_ID,
                "class_names": CLASS_NAMES,
                "train_images": len(train_records),
                "val_images": len(val_records),
                "test_images": len(test_csv_names),
                "skipped_invalid_rows": skipped_invalid,
                "empty_images": empty_images,
                "skipped_unknown_labels": skipped_unknown,
                "skipped_bad_boxes": skipped_bad_box,
                "label_counter": dict(label_counter),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Prepared dataset at: {output_root}")
    print(f"Train images: {len(train_records)}")
    print(f"Val images: {len(val_records)}")
    print(f"Test images: {len(test_csv_names)}")
    print(f"Skipped invalid rows: {skipped_invalid}")
    print(f"Empty training images kept: {empty_images}")
    print(f"Label counts: {dict(label_counter)}")
    print(f"Data yaml: {output_root / 'data.yaml'}")


if __name__ == "__main__":
    main()
