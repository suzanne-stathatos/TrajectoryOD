#!/usr/bin/env python3
"""
Download and prepare AnimalTrack dataset in CFC22-compatible MOT format.

AnimalTrack is a multi-animal tracking benchmark with 58 sequences and MOT-style
bounding-box annotations. This script:
1) Downloads the full dataset from Google Drive
2) Downloads official training/testing split files
3) Unzips downloaded archives
4) Extracts video frames
5) Organizes frames and annotations into CFC22-compatible structure

Output structure:
  {output_dir}/frames/train/{seq_name}/{frame}.jpg
  {output_dir}/frames/test/{seq_name}/{frame}.jpg
  {output_dir}/annotations_mot/train/{seq_name}/gt.txt
  {output_dir}/annotations_mot/test/{seq_name}/gt.txt

Usage:
    python setup/setup_AnimalTrack.py --output-dir $ANIMALTRACK_ROOT
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import paths  # site paths, set in paths.sh at the repository root
import argparse
import shutil
import zipfile
from pathlib import Path


ANIMALTRACK_FULL_URL = (
    "https://drive.google.com/drive/folders/1P0oaPRruthyALztjJW8nbOegOpU_szew?usp=sharing"
)
ANIMALTRACK_SPLITS_URL = (
    "https://drive.google.com/drive/folders/1gpPPmFAqNeH4QmWR7STGO9qffYte3c3d?usp=sharing"
)

ANIMALTRACK_CATEGORY_URLS = {
    "Zebra": "https://drive.google.com/drive/folders/1pIXIMoG4F9Ivohe7gjvLs9LkGi7qsSPW?usp=sharing",
    "Rabbit": "https://drive.google.com/drive/folders/1mYTu92O9fyCtVaIKBU0nJuhqH8LUTYLi?usp=sharing",
    "Pig": "https://drive.google.com/drive/folders/1HnEyuIJyYPbCp7pj30tlg6uIPbzvuOdO?usp=sharing",
    "Chicken": "https://drive.google.com/drive/folders/1RCe18T4M0TA8hZB2G734VlCuvoBqZxjt?usp=sharing",
    "Penguin": "https://drive.google.com/drive/folders/1yA39KHz78cHkC9coIHPwzQvl849AwkGp?usp=sharing",
    "Goose": "https://drive.google.com/drive/folders/1VxWE6AYUAOn7vDEeE52VdBCuPYqj9SI5?usp=sharing",
    "Duck": "https://drive.google.com/drive/folders/1U5Z1M1SR55thkFGEvadiGgwF26PjsV3N?usp=sharing",
    "Dolphin": "https://drive.google.com/drive/folders/1MRCB_MMQy8kMm3NkSsm8htpKfMO1Cedx?usp=sharing",
    "Deer": "https://drive.google.com/drive/folders/1fDXvrMILID9zl636SulzV_K7ibQq-Bh-?usp=sharing",
    "Horse": "https://drive.google.com/drive/folders/1A7QbEa6encdOhjW8KRFg2YrK32Ot1-wv?usp=sharing",
}


def ensure_gdown():
    """Import gdown with a clear install hint."""
    try:
        import gdown
    except ImportError as exc:
        raise ImportError(
            "Missing dependency 'gdown'. Install with: pip install gdown"
        ) from exc
    return gdown


def has_any_files(directory: Path) -> bool:
    """Return True when directory exists and contains at least one file."""
    return directory.exists() and any(p.is_file() for p in directory.rglob("*"))


def reset_dir_if_needed(directory: Path, force_redownload: bool) -> None:
    """Delete existing directory when force_redownload is enabled."""
    if force_redownload and directory.exists():
        shutil.rmtree(directory)


def download_folder(url: str, destination: Path, force_redownload: bool = False) -> bool:
    """Download a Google Drive folder to destination using gdown."""
    reset_dir_if_needed(destination, force_redownload)
    destination.mkdir(parents=True, exist_ok=True)

    if has_any_files(destination):
        print(f"  [skip] Already exists: {destination}")
        return True

    gdown = ensure_gdown()
    print(f"  Downloading -> {destination}")
    files = gdown.download_folder(
        url=url,
        output=str(destination),
        quiet=False,
        use_cookies=False,
    )
    if not files:
        print("  [warn] No files reported by gdown; check access/quota and retry.")
        return False

    print(f"  [ok] Downloaded {len(files)} files")
    return True


def extract_zip_archives(root_dir: Path, delete_archives: bool = False) -> tuple:
    """Extract all .zip files recursively under root_dir."""
    zip_files = sorted(root_dir.rglob("*.zip"))
    if not zip_files:
        print("  No zip archives found to extract.")
        return (0, 0)

    extracted = 0
    failed = 0
    for zip_path in zip_files:
        try:
            print(f"  Extracting: {zip_path}")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(zip_path.parent)
            extracted += 1
            if delete_archives:
                zip_path.unlink()
        except (zipfile.BadZipFile, OSError) as exc:
            failed += 1
            print(f"  [warn] Failed to extract {zip_path}: {exc}")

    return (extracted, failed)


def find_video_files(root_dir: Path, exclude_prefix: Path | None = None) -> list:
    """Find all common video files under root_dir."""
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv"}
    videos = []
    for path in root_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in video_exts:
            continue
        if exclude_prefix is not None:
            try:
                path.relative_to(exclude_prefix)
                continue
            except ValueError:
                pass
        videos.append(path)
    return sorted(videos)


def extract_frames_from_videos(
    data_root: Path,
    frame_root: Path,
    frame_stride: int = 1,
) -> tuple:
    """Extract frames from all detected videos."""
    try:
        import cv2
    except ImportError:
        print("  [warn] Missing dependency 'opencv-python'.")
        print("         Install with: pip install opencv-python")
        return (0, 0, 0)

    videos = find_video_files(data_root, exclude_prefix=frame_root)
    if not videos:
        print("  No video files found for frame extraction.")
        return (0, 0, 0)

    print(f"  Found {len(videos)} videos for frame extraction.")
    processed = 0
    skipped = 0
    frames_written = 0

    for video_path in videos:
        try:
            relative = video_path.relative_to(data_root)
        except ValueError:
            relative = Path(video_path.name)
        out_dir = frame_root / relative.with_suffix("")
        out_dir.mkdir(parents=True, exist_ok=True)

        # Skip if frames already exist
        if any(out_dir.glob("*.jpg")):
            skipped += 1
            continue

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"  [warn] Could not open video: {video_path}")
            continue

        frame_idx = 0
        saved_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_stride == 0:
                frame_path = out_dir / f"{saved_idx:06d}.jpg"
                cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved_idx += 1
            frame_idx += 1

        cap.release()
        processed += 1
        frames_written += saved_idx

    return (processed, skipped, frames_written)


def convert_to_mot_format(
    data_root: Path,
    output_frames_dir: Path,
    output_annotations_dir: Path,
) -> bool:
    """
    Convert AnimalTrack to CFC22-compatible MOT format.

    Creates symlinks for frames and converts annotations to standard MOT format.
    """
    # Source paths
    src_frames_dir = data_root / 'frames' / 'animaltrack' / 'raw' / 'AnimalTrack_full' / 'videos_all'
    src_gt_dir = data_root / 'raw' / 'AnimalTrack_full' / 'gt_all'
    splits_dir = data_root / 'splits_raw'

    # Check required paths exist
    if not src_frames_dir.exists():
        print(f"  [error] Frames not found: {src_frames_dir}")
        return False
    if not src_gt_dir.exists():
        print(f"  [error] GT annotations not found: {src_gt_dir}")
        return False
    if not splits_dir.exists():
        print(f"  [error] Splits not found: {splits_dir}")
        return False

    # Read train/test splits
    train_file = splits_dir / 'videos_train.txt'
    test_file = splits_dir / 'videos_test.txt'

    if not train_file.exists() or not test_file.exists():
        # Try alternative names
        train_file = splits_dir / 'gt_train.txt'
        test_file = splits_dir / 'gt_test.txt'

    train_videos = []
    test_videos = []

    if train_file.exists():
        with open(train_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    # Handle both "video.mp4" and "video_gt.txt" formats
                    seq_name = line.replace('.mp4', '').replace('_gt.txt', '')
                    train_videos.append(seq_name)

    if test_file.exists():
        with open(test_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    seq_name = line.replace('.mp4', '').replace('_gt.txt', '')
                    test_videos.append(seq_name)

    print(f"  Train sequences: {len(train_videos)}")
    print(f"  Test sequences: {len(test_videos)}")

    def process_split(sequences, domain_name):
        """Process sequences for a given split/domain."""
        frames_domain_dir = output_frames_dir / domain_name
        annot_domain_dir = output_annotations_dir / domain_name

        n_sequences = 0
        n_frames = 0
        n_annotations = 0

        for seq_name in sorted(sequences):
            src_seq_frames = src_frames_dir / seq_name
            src_gt_file = src_gt_dir / f'{seq_name}_gt.txt'

            if not src_seq_frames.exists():
                print(f"  Warning: Frames not found for {seq_name}: {src_seq_frames}")
                continue

            if not src_gt_file.exists():
                print(f"  Warning: GT not found for {seq_name}: {src_gt_file}")
                continue

            # Create output directories
            dst_seq_frames = frames_domain_dir / seq_name
            dst_seq_annot = annot_domain_dir / seq_name
            dst_seq_frames.mkdir(parents=True, exist_ok=True)
            dst_seq_annot.mkdir(parents=True, exist_ok=True)

            # Get list of source frames (sorted)
            src_frame_files = sorted(src_seq_frames.glob('*.jpg'))

            # Create symlinks for frames (convert 000000.jpg -> 0.jpg naming)
            for src_frame in src_frame_files:
                frame_num = int(src_frame.stem)  # 000000 -> 0
                dst_frame = dst_seq_frames / f'{frame_num}.jpg'

                if dst_frame.exists() or dst_frame.is_symlink():
                    dst_frame.unlink()
                dst_frame.symlink_to(src_frame.resolve())
                n_frames += 1

            # Convert GT file to standard MOT format (add extra -1 field)
            # AnimalTrack: frame,track_id,bb_left,bb_top,bb_width,bb_height,conf,class,-1 (9 fields)
            # MOT format: frame,track_id,bb_left,bb_top,bb_width,bb_height,conf,-1,-1,-1 (10 fields)
            dst_gt_file = dst_seq_annot / 'gt.txt'
            with open(src_gt_file, 'r') as f_in, open(dst_gt_file, 'w') as f_out:
                for line in f_in:
                    line = line.strip()
                    if not line:
                        continue

                    parts = line.split(',')
                    if len(parts) == 9:
                        frame, track_id, bb_left, bb_top, bb_width, bb_height, conf, cls, _ = parts
                        f_out.write(f"{frame},{track_id},{bb_left},{bb_top},{bb_width},{bb_height},{conf},-1,-1,-1\n")
                    elif len(parts) == 10:
                        f_out.write(line + '\n')
                    else:
                        print(f"  Warning: Unexpected format in {src_gt_file}: {line}")

                    n_annotations += 1

            n_sequences += 1

        print(f"  {domain_name}: {n_sequences} sequences, {n_frames} frames, {n_annotations} annotations")
        return n_sequences

    # Process each domain
    process_split(train_videos, 'train')
    process_split(test_videos, 'test')

    return True


def main():
    parser = argparse.ArgumentParser(description="Download and setup AnimalTrack dataset")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(paths.ANIMALTRACK_ROOT),
        help="Root output directory for AnimalTrack",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip download step (assume data already present)",
    )
    parser.add_argument(
        "--skip-unzip",
        action="store_true",
        help="Skip automatic extraction of downloaded .zip archives",
    )
    parser.add_argument(
        "--delete-zips",
        action="store_true",
        help="Delete .zip archives after successful extraction",
    )
    parser.add_argument(
        "--skip-frame-extraction",
        action="store_true",
        help="Skip extracting frames from downloaded videos",
    )
    parser.add_argument(
        "--skip-mot-conversion",
        action="store_true",
        help="Skip converting to MOT format",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Save every Nth video frame (default: 1 = all frames)",
    )
    parser.add_argument(
        "--force-redownload",
        action="store_true",
        help="Delete existing target folders before download",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("AnimalTrack Dataset Setup")
    print("=" * 60)
    print(f"Output directory: {args.output_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    success = True

    # Step 1: Download dataset
    if args.skip_download:
        print("\n[1/5] Skipping download (--skip-download)")
    else:
        print("\n[1/5] Downloading full AnimalTrack dataset...")
        full_dir = args.output_dir / "raw" / "AnimalTrack_full"
        success = download_folder(
            ANIMALTRACK_FULL_URL,
            full_dir,
            force_redownload=args.force_redownload,
        ) and success

    # Step 2: Download splits
    if args.skip_download:
        print("\n[2/5] Skipping splits download (--skip-download)")
    else:
        print("\n[2/5] Downloading official training/testing splits...")
        splits_dir = args.output_dir / "splits_raw"
        ok = download_folder(
            ANIMALTRACK_SPLITS_URL,
            splits_dir,
            force_redownload=args.force_redownload,
        )
        success = ok and success

    # Step 3: Extract zips
    if args.skip_unzip:
        print("\n[3/5] Skipping zip extraction (--skip-unzip)")
    else:
        print("\n[3/5] Extracting zip archives...")
        extracted, failed = extract_zip_archives(
            args.output_dir,
            delete_archives=args.delete_zips,
        )
        print(f"  Zip extraction summary: extracted={extracted}, failed={failed}")
        if failed > 0:
            success = False

    # Step 4: Extract frames from videos
    if args.skip_frame_extraction:
        print("\n[4/5] Skipping frame extraction (--skip-frame-extraction)")
    else:
        print("\n[4/5] Extracting frames from videos...")
        frames_root = args.output_dir / "frames" / "animaltrack"
        processed, skipped, frames_written = extract_frames_from_videos(
            data_root=args.output_dir,
            frame_root=frames_root,
            frame_stride=max(1, args.frame_stride),
        )
        print(
            f"  Frame extraction summary: processed={processed}, "
            f"skipped={skipped}, frames_written={frames_written}"
        )

    # Step 5: Convert to MOT format
    if args.skip_mot_conversion:
        print("\n[5/5] Skipping MOT conversion (--skip-mot-conversion)")
    else:
        print("\n[5/5] Converting to CFC22-compatible MOT format...")
        output_frames_dir = args.output_dir / "frames"
        output_annotations_dir = args.output_dir / "annotations_mot"
        ok = convert_to_mot_format(
            data_root=args.output_dir,
            output_frames_dir=output_frames_dir,
            output_annotations_dir=output_annotations_dir,
        )
        if ok:
            print(f"  [ok] MOT format conversion complete")
        else:
            print(f"  [error] MOT format conversion failed")
            success = False

    print("\n" + "=" * 60)
    if success:
        print("Done!")
        print(f"\nOutput structure:")
        print(f"  Frames: {args.output_dir}/frames/{{train,test}}/{{seq_name}}/")
        print(f"  Annotations: {args.output_dir}/annotations_mot/{{train,test}}/{{seq_name}}/gt.txt")
    else:
        print("Finished with warnings/errors.")
    print("=" * 60)


if __name__ == "__main__":
    main()
