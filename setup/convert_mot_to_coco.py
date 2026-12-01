#!/usr/bin/env python3
"""
Convert MOT-format datasets to COCO format for SOTA DA baselines.

Most domain adaptation methods (Adaptive Teacher, MIC, SIGMA) expect COCO format:
- images/ directory with all images
- annotations/ with train.json, val.json, test.json

This script converts the CFC22 and AnimalTrack datasets.

Usage:
    # Convert CFC22
    python convert_mot_to_coco.py \
        --dataset cfc22 \
        --frames-root $CFC22_ROOT/frames/cfc++ \
        --annotations-root $CFC22_ROOT/annotations_mot \
        --output-dir $DATA_ROOT/CFC22_COCO \
        --train-domains kenai-train \
        --val-domains kenai-val \
        --test-domains kenai-channel

    # Convert AnimalTrack
    python convert_mot_to_coco.py \
        --dataset animaltrack \
        --frames-root $ANIMALTRACK_ROOT/frames \
        --annotations-root $ANIMALTRACK_ROOT/annotations_mot \
        --output-dir $DATA_ROOT/AnimalTrack_COCO \
        --train-domains train \
        --test-domains test
"""

import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from PIL import Image
from tqdm import tqdm


def parse_mot_gt(gt_path: Path) -> List[Dict]:
    """
    Parse MOT ground truth file.

    MOT format: frame_id, track_id, x, y, w, h, conf, class_id, visibility
    """
    annotations = []
    if not gt_path.exists():
        return annotations

    with open(gt_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 6:
                continue

            frame_id = int(parts[0])
            track_id = int(parts[1])
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
            conf = float(parts[6]) if len(parts) > 6 else 1.0
            class_id = int(parts[7]) if len(parts) > 7 else 1

            # Skip invalid boxes
            if w <= 0 or h <= 0:
                continue

            annotations.append({
                'frame_id': frame_id,
                'track_id': track_id,
                'bbox': [x, y, w, h],  # x, y, w, h format
                'conf': conf,
                'class_id': class_id,
            })

    return annotations


def get_image_info(image_path: Path, image_id: int) -> Dict:
    """Get image info for COCO format."""
    try:
        with Image.open(image_path) as img:
            width, height = img.size
    except Exception as e:
        print(f"Warning: Could not read {image_path}: {e}")
        width, height = 0, 0

    return {
        'id': image_id,
        'file_name': image_path.name,
        'width': width,
        'height': height,
    }


def convert_domain_to_coco(
    frames_dir: Path,
    annotations_dir: Path,
    output_dir: Path,
    split_name: str,
    category_name: str = "object",
    start_image_id: int = 0,
    start_ann_id: int = 0,
    copy_images: bool = True,
) -> Tuple[int, int]:
    """
    Convert a single domain to COCO format.

    Returns:
        Tuple of (next_image_id, next_ann_id)
    """
    images = []
    annotations = []

    image_id = start_image_id
    ann_id = start_ann_id

    # Find all sequences in this domain
    if not frames_dir.exists():
        print(f"Warning: Frames directory not found: {frames_dir}")
        return image_id, ann_id

    sequences = sorted([d for d in frames_dir.iterdir() if d.is_dir()])

    if not sequences:
        # Maybe frames are directly in the domain directory
        sequences = [frames_dir]

    output_images_dir = output_dir / "images" / split_name
    output_images_dir.mkdir(parents=True, exist_ok=True)

    for seq_dir in tqdm(sequences, desc=f"Converting {split_name}"):
        seq_name = seq_dir.name if seq_dir != frames_dir else frames_dir.name

        # Find ground truth file
        if annotations_dir.exists():
            gt_file = annotations_dir / seq_name / "gt.txt"
            if not gt_file.exists():
                gt_file = annotations_dir / "gt.txt"
        else:
            gt_file = None

        # Parse annotations
        frame_annotations = defaultdict(list)
        if gt_file and gt_file.exists():
            mot_anns = parse_mot_gt(gt_file)
            for ann in mot_anns:
                frame_annotations[ann['frame_id']].append(ann)

        # Process all frames. Use 1-based sorted position as the MOT frame_id —
        # MOT gt.txt is always 1-indexed, but on-disk frame filenames vary
        # (AnimalTrack is 0-indexed, CFC22 may be 1-indexed).
        # Parsing the filename directly caused a silent off-by-one for any
        # 0-indexed dataset (first frame dropped, every other frame shifted).
        frame_files = sorted(
            list(seq_dir.glob("*.jpg")) + list(seq_dir.glob("*.png"))
        )

        for pos, frame_path in enumerate(frame_files, start=1):
            frame_num = pos

            # Create unique filename
            unique_filename = f"{seq_name}_{frame_path.name}"

            # Get image info
            img_info = get_image_info(frame_path, image_id)
            img_info['file_name'] = unique_filename
            img_info['seq_name'] = seq_name
            img_info['frame_num'] = frame_num
            images.append(img_info)

            # Make image available under the COCO layout.  We prefer
            # symlinks to avoid duplicating GBs of frames; fall back to
            # copying (e.g. cross-filesystem where symlinks aren't ideal)
            # when the caller explicitly asked for copies.
            dest_path = output_images_dir / unique_filename
            if copy_images and not dest_path.exists():
                if getattr(convert_domain_to_coco, "_symlink_mode", False):
                    os.symlink(os.path.abspath(frame_path), dest_path)
                else:
                    shutil.copy2(frame_path, dest_path)

            # Add annotations for this frame
            for ann in frame_annotations.get(frame_num, []):
                x, y, w, h = ann['bbox']
                annotations.append({
                    'id': ann_id,
                    'image_id': image_id,
                    'category_id': 0,  # Single class (0-indexed for DRU compatibility)
                    'bbox': [x, y, w, h],
                    'area': w * h,
                    'iscrowd': 0,
                    'track_id': ann['track_id'],
                })
                ann_id += 1

            image_id += 1

    # Create COCO annotation file
    coco_data = {
        'images': images,
        'annotations': annotations,
        'categories': [
            {'id': 0, 'name': category_name, 'supercategory': 'object'}
        ],
    }

    output_ann_dir = output_dir / "annotations"
    output_ann_dir.mkdir(parents=True, exist_ok=True)

    ann_file = output_ann_dir / f"{split_name}.json"
    with open(ann_file, 'w') as f:
        json.dump(coco_data, f)

    print(f"  {split_name}: {len(images)} images, {len(annotations)} annotations")

    return image_id, ann_id


def convert_dataset(
    dataset_name: str,
    frames_root: Path,
    annotations_root: Path,
    output_dir: Path,
    train_domains: List[str],
    val_domains: List[str],
    test_domains: List[str],
    copy_images: bool = True,
):
    """Convert entire dataset to COCO format."""
    print(f"\n{'='*60}")
    print(f"Converting {dataset_name} to COCO format")
    print(f"{'='*60}")
    print(f"Frames root: {frames_root}")
    print(f"Annotations root: {annotations_root}")
    print(f"Output dir: {output_dir}")
    print(f"Train domains: {train_domains}")
    print(f"Val domains: {val_domains}")
    print(f"Test domains: {test_domains}")
    print()

    output_dir.mkdir(parents=True, exist_ok=True)

    # Category name based on dataset
    category_map = {
        'cfc22': 'fish',
        'animaltrack': 'animal',
    }
    category_name = category_map.get(dataset_name.lower(), 'object')

    image_id = 0
    ann_id = 0

    # Convert train domains
    if train_domains:
        print("Converting train split...")
        for domain in train_domains:
            frames_dir = frames_root / domain
            ann_dir = annotations_root / domain
            image_id, ann_id = convert_domain_to_coco(
                frames_dir, ann_dir, output_dir, "train",
                category_name, image_id, ann_id, copy_images
            )

    # Convert val domains
    if val_domains:
        print("Converting val split...")
        for domain in val_domains:
            frames_dir = frames_root / domain
            ann_dir = annotations_root / domain
            image_id, ann_id = convert_domain_to_coco(
                frames_dir, ann_dir, output_dir, "val",
                category_name, image_id, ann_id, copy_images
            )

    # Convert test domains
    if test_domains:
        print("Converting test split...")
        for domain in test_domains:
            frames_dir = frames_root / domain
            ann_dir = annotations_root / domain
            image_id, ann_id = convert_domain_to_coco(
                frames_dir, ann_dir, output_dir, "test",
                category_name, image_id, ann_id, copy_images
            )

    # Create dataset info file
    info = {
        'dataset': dataset_name,
        'source_frames_root': str(frames_root),
        'source_annotations_root': str(annotations_root),
        'train_domains': train_domains,
        'val_domains': val_domains,
        'test_domains': test_domains,
        'category': category_name,
    }
    with open(output_dir / "dataset_info.json", 'w') as f:
        json.dump(info, f, indent=2)

    print(f"\nConversion complete!")
    print(f"Output: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Convert MOT dataset to COCO format")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["cfc22", "animaltrack", "custom"],
                        help="Dataset name")
    parser.add_argument("--frames-root", type=str, required=True,
                        help="Root directory containing frame directories")
    parser.add_argument("--annotations-root", type=str, required=True,
                        help="Root directory containing MOT annotations")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory for COCO format dataset")
    parser.add_argument("--train-domains", type=str, nargs="+", default=[],
                        help="Domain names for training split")
    parser.add_argument("--val-domains", type=str, nargs="+", default=[],
                        help="Domain names for validation split")
    parser.add_argument("--test-domains", type=str, nargs="+", default=[],
                        help="Domain names for test split")
    parser.add_argument("--no-copy-images", action="store_true",
                        help="Don't copy images, only create annotations")
    parser.add_argument("--symlink-images", action="store_true",
                        help="Symlink images into the COCO layout instead of "
                             "copying (saves space; fast). Required when the "
                             "source frames live on a different filesystem.")
    args = parser.parse_args()

    # Pass symlink preference to convert_domain_to_coco via function attribute.
    convert_domain_to_coco._symlink_mode = args.symlink_images

    convert_dataset(
        dataset_name=args.dataset,
        frames_root=Path(args.frames_root),
        annotations_root=Path(args.annotations_root),
        output_dir=Path(args.output_dir),
        train_domains=args.train_domains,
        val_domains=args.val_domains,
        test_domains=args.test_domains,
        copy_images=not args.no_copy_images,
    )


if __name__ == "__main__":
    main()
