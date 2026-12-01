#!/usr/bin/env python3
"""
detector_adapt_train.py

Unified source-free detector adaptation with track-aware supervision.

This is the single trainer for all three detector backbones. It supersedes and
replaces the two files it was consolidated from:
  * detector_retrain_loss_tracks.py  (SAM3 + YOLO + Deformable DETR dispatch)
  * sam3_retrain_loss_tracks.py      (SAM3-only, with extra SAM3 features)
Everything either file could do, this file does. Do not resurrect either one.

Training Phases:
1. WARMUP (epochs 1 to warmup_epochs):
   - Run detector inference to get detections
   - Build tracks from detections using Kalman filtering
   - Collect pseudo-labels but don't train detector yet

2. TEACHER-STUDENT (epochs > warmup_epochs):
   - DINOv2 loss: Self-supervised feature learning (SAM3 only)
   - Track-aware loss: Supervised by tracker pseudo-labels
   - Count loss: Match predicted count to GT track count
   - EMA teacher provides stable pseudo-labels

Supported Detectors:
- SAM3: Full detector + LoRA adapters + DINOv2 projection heads
- YOLO: Standard YOLO training with track-aware loss (no DINOv2)
- Deformable DETR: DDT-architecture detector with track-aware loss (no DINOv2)

Tracker: the tracker is a fixed, non-learned association module (Kalman /
ByteTrack / SLDS / Kalman-mixture, or SAM3's native memory tracker under
--tracker-type sam3). It has no trainable parameters. Its hyperparameters may
optionally be ramped across epochs (lenient during warmup -> strict), but
--freeze-tracker-params pins them to the strict values for every epoch, which
is the recommended setting: it makes the tracker a constant function of the
detections so the only thing changing across epochs is the detector.

Usage:
  # SAM3 with LoRA
  python detector_adapt_train.py \
      --model-type sam3 \
      --video-root /path/to/frames \
      --domain kenai-channel \
      --annotations-root /path/to/annotations_mot \
      --output-dir ./detector_tracks \
      --epochs 50

  # YOLO
  python detector_adapt_train.py \
      --model-type yolo \
      --checkpoint /path/to/yolo_weights.pt \
      --video-root /path/to/frames \
      --domain kenai-channel \
      --annotations-root /path/to/annotations_mot \
      --output-dir ./yolo_tracks \
      --epochs 50

  # Deformable DETR (DDT architecture)
  python detector_adapt_train.py \
      --model-type deformable_detr \
      --ddetr-backbone resnet50 \
      --video-root /path/to/frames \
      --domain kenai-channel \
      --annotations-root /path/to/annotations_mot \
      --output-dir ./ddetr_tracks \
      --epochs 50
"""

import argparse
import copy
import gc
import json
import math
import os
import random
import re
import traceback
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SAM3_ROOT = PROJECT_ROOT / "sam3"
if str(SAM3_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM3_ROOT))

import importlib.util

# The SAM3 checkout is optional (only the unused sam3 backend needs it); without it
# the equivalent local box_ops.py is loaded.
_box_ops_path = SAM3_ROOT / "sam3" / "model" / "box_ops.py"
if not _box_ops_path.exists():
    _box_ops_path = PROJECT_ROOT / "box_ops.py"
_box_ops_spec = importlib.util.spec_from_file_location("box_ops", _box_ops_path)
_box_ops = importlib.util.module_from_spec(_box_ops_spec)
_box_ops_spec.loader.exec_module(_box_ops)
box_cxcywh_to_xyxy = _box_ops.box_cxcywh_to_xyxy
box_xywh_to_xyxy = _box_ops.box_xywh_to_xyxy
box_xyxy_to_cxcywh = _box_ops.box_xyxy_to_cxcywh
generalized_box_iou = _box_ops.generalized_box_iou


def _lazy_build_sam3_video_model(*args, **kwargs):
    from sam3.model_builder import build_sam3_video_model
    return build_sam3_video_model(*args, **kwargs)

# Import tracking utilities
from tracker.tracking_utils import TrackManager, KalmanBoxTracker, save_tracks_to_mot
from tracker.config import (
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_MAX_AGE,
    DEFAULT_MIN_HITS,
    DEFAULT_CONF_THRES_HIGH,
    DEFAULT_CONF_THRES_LOW,
    DEFAULT_ANGLE_GATE_THRESHOLD,
)
from evaluation.trackeval_utils import run_trackeval
# Optional modules of backends/filters that the paper's experiments do not use and that
# are not shipped with this repository (SAM3 backend, CleanAdapt filter).
try:
    from models.uda.cleanadapt_filter import CleanAdaptFilter
except ImportError:
    CleanAdaptFilter = None
try:
    from sam3_native_tracker import SAM3NativeTracker, SAM3TrackState
    from sam3_memory_tracker_loss import compute_sam3_memory_tracker_consistency_loss
except ImportError:
    SAM3NativeTracker = SAM3TrackState = compute_sam3_memory_tracker_consistency_loss = None

# Try to import YOLO
try:
    from ultralytics import YOLO
    HAS_ULTRALYTICS = True
except ImportError:
    HAS_ULTRALYTICS = False
    YOLO = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"



# =============================================================================
# SAM3 Native Tracker Adapter
# =============================================================================
class SAM3NativeTrackerAdapter:
    """
    Adapter to make SAM3NativeTracker compatible with TrackManager interface.

    Unlike Kalman-based trackers, SAM3NativeTracker uses the SAM3 model internally.
    When LoRA weights are updated during training, the tracker automatically benefits
    from the improved representations.

    Key differences from TrackManager:
    - Uses SAM3's memory-based tracking instead of Kalman filtering
    - Gradients can flow through the tracker back to the detector
    - Learnable parameters (min_hits, score_thresh) can be optimized
    """

    def __init__(
        self,
        sam3_model: nn.Module,
        iou_threshold: float = 0.3,
        max_age: int = 15,
        min_hits: int = 5,
        frame_width: int = 1008,
        frame_height: int = 1008,
        high_thresh: float = 0.3,
        low_thresh: float = 0.1,
        angle_gate_threshold: float = 90.0,  # Unused for SAM3 tracker
        tracker_type: str = "sam3",  # Unused, for interface compatibility
    ):
        """Initialize SAM3 native tracker adapter.

        NOTE on inert parameters: SAM3NativeTracker spawns new tracks at
        new_det_thresh, which is deliberately kept at low_thresh here, so
        high_thresh has NO effect under --tracker-type sam3 (unlike ByteTrack,
        where high_thresh gates new-track creation). max_age is likewise
        inert: SAM3NativeTracker hardcodes a 10-frame max age internally.
        Kept as-is to preserve the historical behavior of the sam3-tracker
        exploratory arm; do not sweep --conf-thres-high/--max-age with this
        tracker type.
        """
        self.sam3_tracker = SAM3NativeTracker(
            sam3_model=sam3_model,
            score_threshold=low_thresh,
            assoc_iou_thresh=iou_threshold,
            new_det_thresh=low_thresh,
            max_objects=100,
            min_hits_for_valid=min_hits,
        )
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.max_age = max_age

        # Storage for track detections (to match TrackManager interface)
        self._all_detections: Dict[int, List[Tuple[int, np.ndarray, float]]] = defaultdict(list)
        self._frame_count = 0

        # Reset tracker
        self.sam3_tracker.reset()

    def update(
        self,
        boxes_xyxy: np.ndarray,
        scores: np.ndarray,
        frame_idx: int,
    ):
        """
        Update tracker with new detections.

        Args:
            boxes_xyxy: [N, 4] numpy array of xyxy boxes
            scores: [N] numpy array of scores
            frame_idx: Current frame index
        """
        self._frame_count = max(self._frame_count, frame_idx + 1)

        # Convert numpy to torch tensors
        device = next(self.sam3_tracker.sam3_model.parameters()).device

        if len(boxes_xyxy) > 0:
            boxes_tensor = torch.from_numpy(boxes_xyxy).float().to(device)
            scores_tensor = torch.from_numpy(scores).float().to(device)
        else:
            boxes_tensor = torch.zeros(0, 4, device=device)
            scores_tensor = torch.zeros(0, device=device)

        # Update SAM3 tracker (returns active tracks for this frame)
        active_tracks = self.sam3_tracker.update(
            frame_idx=frame_idx,
            boxes=boxes_tensor,
            scores=scores_tensor,
            image=None,  # Not needed for box-based tracking
            backbone_features=None,
        )

        # Store detections for each track. SAM3NativeTracker.update() returns
        # ALL active tracks each frame, including tracks NOT matched this frame
        # (coasted tracks return their stale last box for up to 10 missed
        # frames). Recording those would inject phantom detections at stale
        # positions into the pseudo-labels, so only keep tracks genuinely
        # matched at frame_idx.
        for track_id, box, score in active_tracks:
            trk_state = self.sam3_tracker.tracks.get(track_id)
            if (
                trk_state is None
                or not trk_state.frame_indices
                or trk_state.frame_indices[-1] != frame_idx
            ):
                continue
            box_np = box.cpu().numpy() if isinstance(box, torch.Tensor) else box
            self._all_detections[track_id].append((frame_idx, box_np, score))

    def finalize(self):
        """Finalize tracking (mark inactive tracks)."""
        # SAM3NativeTracker handles this internally during update()
        pass

    def get_track_consistent_detections(self) -> Dict[int, List[Tuple[int, np.ndarray, float]]]:
        """
        Get detections from valid tracks (meeting min_hits requirement).

        Returns:
            Dict mapping track_id -> [(frame_idx, box_xyxy, score), ...]
        """
        valid_tracks = self.sam3_tracker.get_valid_tracks()
        valid_track_ids = {t.track_id for t in valid_tracks}

        # Return only detections from valid tracks
        result = {}
        for track_id, dets in self._all_detections.items():
            if track_id in valid_track_ids:
                result[track_id] = dets

        return result

    def get_untracked_detections(self) -> Dict[int, List[Tuple[np.ndarray, float]]]:
        """
        Get detections from tracks that don't meet min_hits requirement.

        Returns:
            Dict mapping frame_id -> [(box_xyxy, score), ...] to match TrackManager interface
        """
        valid_tracks = self.sam3_tracker.get_valid_tracks()
        valid_track_ids = {t.track_id for t in valid_tracks}

        # Return detections from invalid tracks, organized by frame_id
        result = defaultdict(list)
        for track_id, dets in self._all_detections.items():
            if track_id not in valid_track_ids:
                for frame_idx, box, score in dets:
                    result[frame_idx].append((box, score))

        return dict(result)


    def reset(self):
        """Reset tracker for new clip."""
        self.sam3_tracker.reset()
        self._all_detections = defaultdict(list)
        self._frame_count = 0


    def get_total_track_count(self) -> int:
        """Get total number of tracks (including invalid ones)."""
        return len(self.sam3_tracker.tracks)

    @property
    def tracks(self):
        """Return tracks with compatible interface for compute_clip_tracking_metrics."""
        return [_SAM3TrackWrapper(t) for t in self.sam3_tracker.tracks.values()]

    @property
    def min_hits(self) -> int:
        """Return min_hits for track validity."""
        return int(self.sam3_tracker.params['min_hits'].item())

    @property
    def frame_count(self) -> int:
        """Return total number of frames processed."""
        return self._frame_count

    def get_valid_tracks(self):
        """Get tracks that meet min_hits requirement."""
        return self.sam3_tracker.get_valid_tracks()


class _SAM3TrackWrapper:
    """Wrapper to make SAM3TrackState compatible with TrackManager track interface."""

    def __init__(self, track_state: 'SAM3TrackState'):
        self._track = track_state

    @property
    def hits(self) -> int:
        return len(self._track.frame_indices)

    @property
    def frame_ids(self):
        return self._track.frame_indices

    @property
    def boxes(self):
        # Convert CUDA tensors to numpy arrays for compatibility
        result = []
        for box in self._track.boxes_history:
            if isinstance(box, torch.Tensor):
                result.append(box.detach().cpu().numpy())
            else:
                result.append(box)
        return result

    @property
    def track_id(self) -> int:
        return self._track.track_id

    @property
    def scores(self):
        return self._track.confidence_history





def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


# =============================================================================
# Track Angle Visualization Helpers
# =============================================================================
def _compute_angle_from_box(box: np.ndarray, frame_width: int) -> float:
    """Compute angle (-90 to 90) from box center position."""
    center_x = (box[0] + box[2]) / 2
    frame_center_x = frame_width / 2
    offset_fraction = (center_x - frame_center_x) / (frame_width / 2)
    return offset_fraction * 90


def load_mot_annotations(gt_path: Path) -> Dict[int, List[Tuple[np.ndarray, int]]]:
    """
    Load MOT format annotations.
    MOT format: frame_id, track_id, x, y, width, height, confidence, -1, -1, -1

    Returns:
        Dict mapping frame_idx -> [(box_xyxy, track_id), ...]
    """
    annotations: Dict[int, List[Tuple[np.ndarray, int]]] = defaultdict(list)

    if not gt_path.exists():
        return annotations

    with open(gt_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 6:
                frame_id = int(parts[0])
                track_id = int(parts[1])
                x = float(parts[2])
                y = float(parts[3])
                w = float(parts[4])
                h = float(parts[5])
                # Convert to xyxy format (0-indexed frames)
                box = np.array([x, y, x + w, y + h])
                annotations[frame_id - 1].append((box, track_id))

    return annotations


def get_first_track_frame(gt_path: Path) -> Optional[int]:
    """
    Get the first frame (0-indexed) that contains a GT track.

    Returns:
        The 0-indexed frame number of the first track, or None if no tracks exist.
    """
    if not gt_path.exists():
        return None

    first_frame = None
    with open(gt_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 2:
                frame_id = int(parts[0])
                frame_idx = frame_id - 1  # Convert to 0-indexed
                if first_frame is None or frame_idx < first_frame:
                    first_frame = frame_idx

    return first_frame


def compute_auto_frame_offset(
    gt_path: Path,
    frames_before: int,
    max_frames: Optional[int],
    total_frames: int,
) -> int:
    """
    Compute frame offset to start N frames before the first GT track.

    Args:
        gt_path: Path to gt.txt file
        frames_before: Number of frames to include before first track
        max_frames: Maximum frames to load (or None for all)
        total_frames: Total number of frames in the clip

    Returns:
        The computed frame offset (0-indexed), ensuring we don't go negative
        and that offset + max_frames <= total_frames.
    """
    first_track_frame = get_first_track_frame(gt_path)

    if first_track_frame is None:
        # No tracks found, start from beginning
        return 0

    # Start N frames before first track
    offset = max(0, first_track_frame - frames_before)

    # Ensure we don't exceed clip bounds if max_frames is set
    if max_frames is not None:
        if offset + max_frames > total_frames:
            # Adjust offset to fit within bounds
            offset = max(0, total_frames - max_frames)

    return offset


def run_periodic_eval_yolo(
    args,
    output_dir: Path,
    yolo_model,
    epoch: int,
    eval_history: Dict[str, List[float]],
    eval_state_dict=None,
) -> None:
    """Save current YOLO weights and spawn predict.py for train + test splits.

    Parses each split's results_<domain>.json and appends to eval_history under
    keys train_mAP50/train_HOTA/test_mAP50/test_HOTA (+ MOTA, IDF1, epoch).
    Errors are logged but do not interrupt training.

    eval_state_dict: when given, evaluate THESE weights instead of the live
    student's. Used by --save-ema-weights so best-checkpoint selection scores
    the same weights that get exported, rather than selecting on the student
    and saving the teacher.
    """
    import subprocess
    import shutil
    import sys

    if not args.eval_cv_split_file:
        print("  [periodic-eval] --eval-cv-split-file not set; skipping")
        return

    eval_root = output_dir / "periodic_eval"
    eval_root.mkdir(parents=True, exist_ok=True)
    eval_ckpt = eval_root / "current_yolo_for_eval.pt"

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": (
                eval_state_dict if eval_state_dict is not None
                else yolo_model.model.state_dict()
            ),
            "args": vars(args),
        },
        eval_ckpt,
    )

    eval_video_root = args.eval_video_root or args.video_root

    # Decide which splits to evaluate: always train + test, plus val if the
    # CV split file actually has non-empty val_clips. Lets the same eval helper
    # serve both train/test runs (legacy) and train/val/test runs (rolling CV).
    splits_to_eval = ["train", "test"]
    try:
        with open(args.eval_cv_split_file) as f:
            _cv_split_data = json.load(f)
        if isinstance(_cv_split_data, dict) and _cv_split_data.get("val_clips"):
            splits_to_eval = ["train", "val", "test"]
    except Exception:
        pass

    # Pre-populate every key with NaN so eval_history lists stay index-aligned
    # across epochs even when a split's eval subprocess fails/times out — a
    # skipped split must not silently shift later epochs' metrics, and the
    # best-checkpoint caller must be able to tell "no measurement" (NaN) apart
    # from a real value.
    record = {"epoch": epoch}
    for split_name in splits_to_eval:
        for _m in ("mAP50", "HOTA", "MOTA", "IDF1"):
            record[f"{split_name}_{_m}"] = float("nan")
    for split_name in splits_to_eval:
        split_out = eval_root / f"epoch_{epoch:03d}_{split_name}"
        if split_out.exists():
            shutil.rmtree(split_out)
        split_out.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "predict.py"),
            "--model-type", "yolo",
            "--checkpoint", str(eval_ckpt),
            "--yolo-base-checkpoint", args.yolo_checkpoint,
            "--domain", args.domain,
            "--video-root", str(eval_video_root),
            "--annotations-root", args.annotations_root,
            "--output-dir", str(split_out),
            "--cv-split-file", args.eval_cv_split_file,
            "--cv-eval-split", split_name,
            "--image-size", str(args.image_size),
            "--track-type", "bytetrack",
            "--track-high-thresh", "0.5",
            "--track-low-thresh", "0.3",
            "--compute-metrics",
        ]
        if args.max_frames is not None:
            cmd += ["--max-frames", str(args.max_frames)]
        if args.auto_frame_offset is not None:
            cmd += ["--auto-frame-offset", str(args.auto_frame_offset)]
        else:
            cmd += ["--frame-offset", str(args.frame_offset)]

        try:
            res = subprocess.run(
                cmd, capture_output=True, text=True, timeout=1800
            )
        except subprocess.TimeoutExpired:
            print(f"  [periodic-eval] {split_name} eval timed out")
            continue
        if res.returncode != 0:
            tail = (res.stderr or res.stdout or "")[-800:]
            print(f"  [periodic-eval] {split_name} eval failed (rc={res.returncode}):\n{tail}")
            continue

        results_path = split_out / f"results_{args.domain}.json"
        if not results_path.exists():
            print(f"  [periodic-eval] {split_name}: missing {results_path}")
            continue
        try:
            with results_path.open() as f:
                results = json.load(f)
        except Exception as e:
            print(f"  [periodic-eval] {split_name}: failed to parse {results_path}: {e}")
            continue

        det = results.get("detection", {}) or {}
        tq = results.get("tracking_quality", {}) or {}
        # Absent sections stay NaN (from the pre-populated record) rather than
        # being logged as a fake 0.0 indistinguishable from a real collapse.
        record[f"{split_name}_mAP50"] = float(det["mAP50"]) if "mAP50" in det else float("nan")
        record[f"{split_name}_HOTA"] = float(tq["HOTA"]) if "HOTA" in tq else float("nan")
        record[f"{split_name}_MOTA"] = float(tq["MOTA"]) if "MOTA" in tq else float("nan")
        record[f"{split_name}_IDF1"] = float(tq["IDF1"]) if "IDF1" in tq else float("nan")

    for k, v in record.items():
        eval_history[k].append(v)

    if "val" in splits_to_eval:
        print(
            "  [periodic-eval] epoch {ep}: train mAP50={tm:.4f} HOTA={th:.4f} | "
            "val mAP50={vm:.4f} HOTA={vh:.4f} | test mAP50={xm:.4f} HOTA={xh:.4f}".format(
                ep=epoch,
                tm=record.get("train_mAP50", float("nan")),
                th=record.get("train_HOTA", float("nan")),
                vm=record.get("val_mAP50", float("nan")),
                vh=record.get("val_HOTA", float("nan")),
                xm=record.get("test_mAP50", float("nan")),
                xh=record.get("test_HOTA", float("nan")),
            )
        )
    else:
        print(
            "  [periodic-eval] epoch {ep}: train mAP50={tm:.4f} HOTA={th:.4f} | "
            "test mAP50={vm:.4f} HOTA={vh:.4f}".format(
                ep=epoch,
                tm=record.get("train_mAP50", float("nan")),
                th=record.get("train_HOTA", float("nan")),
                vm=record.get("test_mAP50", float("nan")),
                vh=record.get("test_HOTA", float("nan")),
            )
        )


def compute_gt_coverage(
    gt_annotations: Dict[int, List[Tuple[np.ndarray, int]]],
    track_detections: Dict[int, List[Tuple[int, np.ndarray, float]]],
    iou_threshold: float = 0.3,
    frame_offset: int = 0,
    max_frames: Optional[int] = None,
    original_size: Optional[Tuple[int, int]] = None,
    image_size: int = 1008,
) -> Tuple[int, int]:
    """
    Compute how many GT tracks have at least one detection matched to them.

    Args:
        gt_annotations: Dict mapping frame_idx -> [(box_xyxy, track_id), ...]
            GT boxes are in original pixel coordinates.
        track_detections: Dict mapping pred_track_id -> [(frame_id, box, score), ...]
            Predicted boxes are in image_size coordinates (e.g., 1008x1008).
        iou_threshold: Minimum IoU to consider a match
        frame_offset: Starting frame offset for the clip
        max_frames: Maximum number of frames in the clip
        original_size: Original image size (width, height). If provided, GT boxes
            will be scaled from original coords to image_size coords.
        image_size: Target image size used for predictions.

    Returns:
        (n_covered_gt_tracks, n_total_gt_tracks)
    """
    from torchvision.ops import box_iou

    # Compute scale factors if original_size is provided
    if original_size is not None:
        orig_w, orig_h = original_size
        scale_x = image_size / orig_w
        scale_y = image_size / orig_h
    else:
        scale_x = scale_y = 1.0

    # Collect all GT track IDs in the frame range
    gt_track_ids = set()
    gt_boxes_by_frame = defaultdict(list)  # frame -> [(box, track_id), ...]

    for frame_idx, boxes_and_ids in gt_annotations.items():
        # Adjust for frame offset
        adjusted_frame = frame_idx - frame_offset
        if adjusted_frame < 0:
            continue
        if max_frames is not None and adjusted_frame >= max_frames:
            continue
        for box, track_id in boxes_and_ids:
            # Scale GT box from original coords to image_size coords
            scaled_box = np.array([
                box[0] * scale_x,
                box[1] * scale_y,
                box[2] * scale_x,
                box[3] * scale_y,
            ])
            gt_track_ids.add(track_id)
            gt_boxes_by_frame[adjusted_frame].append((scaled_box, track_id))

    if not gt_track_ids:
        return 0, 0

    # Collect predicted boxes by frame
    pred_boxes_by_frame = defaultdict(list)  # frame -> [box, ...]
    for pred_track_id, detections in track_detections.items():
        for frame_id, box, score in detections:
            pred_boxes_by_frame[frame_id].append(box)

    # For each GT track, check if any of its boxes match a predicted box
    covered_gt_tracks = set()

    for frame_idx, gt_boxes_list in gt_boxes_by_frame.items():
        pred_boxes = pred_boxes_by_frame.get(frame_idx, [])
        if not pred_boxes:
            continue

        # Convert to tensors for IoU computation
        gt_boxes_tensor = torch.from_numpy(np.array([box for box, _ in gt_boxes_list], dtype=np.float32))
        pred_boxes_tensor = torch.from_numpy(np.array(pred_boxes, dtype=np.float32))

        # Compute IoU matrix: [n_gt, n_pred]
        iou_matrix = box_iou(gt_boxes_tensor, pred_boxes_tensor)

        # For each GT box, check if any pred box has IoU > threshold
        for i, (box, track_id) in enumerate(gt_boxes_list):
            if iou_matrix[i].max() >= iou_threshold:
                covered_gt_tracks.add(track_id)

    return len(covered_gt_tracks), len(gt_track_ids)


def save_track_angles_plot(
    clip_name: str,
    epoch: int,
    tracker,  # TrackManager
    output_dir: Path,
    annotations_root: Optional[Path] = None,
    domain: str = "kenai-channel",
    image_size: int = 1008,
    clip_path: Optional[Path] = None,
    max_frames: Optional[int] = None,
    frame_offset: int = 0,
    loss_info: Optional[Dict[str, float]] = None,
    supervised_track_ids: Optional[set] = None,
):
    """Save track angles plot for a clip (lightweight visualization).

    Args:
        loss_info: Optional dict with keys like 'track_loss', 'count_loss', 'ce', 'background', etc.
        supervised_track_ids: Optional set of track IDs that are used for supervision (top-K).
            If provided, tracks in this set are shown as solid lines, others as dashed/faded.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Get track detections
    track_detections = tracker.get_track_consistent_detections()
    T = tracker.frame_count

    # Compute track angles for predicted tracks
    pred_track_angles: Dict[int, List[Tuple[int, float]]] = {}
    for track_id, dets in track_detections.items():
        pred_track_angles[track_id] = [
            (frame_id, _compute_angle_from_box(box, image_size))
            for frame_id, box, score in dets
        ]

    # Assign colors to predicted tracks
    # Supervised tracks get bright colors, excluded tracks get muted gray tones
    track_colors = {}
    track_is_supervised = {}
    supervised_colors = [(0, 255, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0), (0, 255, 255), (255, 128, 0)]
    excluded_colors = [(128, 128, 128), (100, 100, 100), (80, 80, 80)]  # Gray tones for excluded

    supervised_idx = 0
    excluded_idx = 0
    for track_id in track_detections.keys():
        if supervised_track_ids is None or track_id in supervised_track_ids:
            track_colors[track_id] = supervised_colors[supervised_idx % len(supervised_colors)]
            track_is_supervised[track_id] = True
            supervised_idx += 1
        else:
            track_colors[track_id] = excluded_colors[excluded_idx % len(excluded_colors)]
            track_is_supervised[track_id] = False
            excluded_idx += 1

    # Load GT annotations if available
    gt_track_angles: Dict[int, List[Tuple[int, float]]] = {}
    gt_track_colors: Dict[int, Tuple[int, int, int]] = {}
    covered_gt_tracks: set = set()
    original_size = None

    if annotations_root and clip_path and domain:
        # Get original frame size
        frame_files = sorted(clip_path.glob("*.jpg")) + sorted(clip_path.glob("*.png"))
        if frame_files:
            with Image.open(frame_files[0]) as img:
                original_size = img.size

        # Load GT annotations
        gt_path = annotations_root / domain / clip_path.name / "gt.txt"
        gt_annotations = load_mot_annotations(gt_path)

        if gt_annotations and original_size:
            orig_w, orig_h = original_size
            scale_x = image_size / orig_w
            scale_y = image_size / orig_h

            gt_by_track: Dict[int, List[Tuple[int, np.ndarray]]] = defaultdict(list)
            gt_boxes_by_frame: Dict[int, List[Tuple[np.ndarray, int]]] = defaultdict(list)

            for frame_idx, boxes in gt_annotations.items():
                # Filter to the loaded frame window (0-indexed)
                if frame_idx < frame_offset:
                    continue
                if max_frames is not None and frame_idx >= frame_offset + max_frames:
                    continue
                adjusted_frame = frame_idx - frame_offset
                for box, track_id in boxes:
                    # Remap frame index relative to the loaded window
                    gt_by_track[track_id].append((adjusted_frame, box))
                    # Store scaled box for coverage computation
                    scaled_box = np.array([
                        box[0] * scale_x, box[1] * scale_y,
                        box[2] * scale_x, box[3] * scale_y,
                    ])
                    gt_boxes_by_frame[adjusted_frame].append((scaled_box, track_id))

            # Compute which GT tracks are covered by predictions
            from torchvision.ops import box_iou as box_iou_fn
            pred_boxes_by_frame = defaultdict(list)
            for pred_track_id, dets in track_detections.items():
                for frame_id, box, score in dets:
                    pred_boxes_by_frame[frame_id].append(box)

            for frame_idx, gt_boxes_list in gt_boxes_by_frame.items():
                pred_boxes = pred_boxes_by_frame.get(frame_idx, [])
                if not pred_boxes:
                    continue
                gt_boxes_tensor = torch.from_numpy(np.array([box for box, _ in gt_boxes_list], dtype=np.float32))
                pred_boxes_tensor = torch.from_numpy(np.array(pred_boxes, dtype=np.float32))
                iou_matrix = box_iou_fn(gt_boxes_tensor, pred_boxes_tensor)
                for i, (box, track_id) in enumerate(gt_boxes_list):
                    if iou_matrix[i].max() >= 0.3:
                        covered_gt_tracks.add(track_id)

            for track_id, data in gt_by_track.items():
                data.sort(key=lambda x: x[0])
                gt_track_angles[track_id] = [
                    (frame_idx, _compute_angle_from_box(box, orig_w))
                    for frame_idx, box in data
                ]

            # Color GT tracks: green for detected, red for missed
            for track_id in gt_by_track.keys():
                if track_id in covered_gt_tracks:
                    gt_track_colors[track_id] = (100, 255, 100)  # light green
                else:
                    gt_track_colors[track_id] = (255, 100, 100)  # light red

    # Compute untracked angles
    untracked_detections = tracker.get_untracked_detections()
    untracked_angles: List[Tuple[int, float]] = []
    for frame_id, det_list in untracked_detections.items():
        for box, score in det_list:
            angle = _compute_angle_from_box(box, image_size)
            untracked_angles.append((frame_id, angle))

    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 6), facecolor='black')
    ax.set_facecolor('black')
    ax.spines['bottom'].set_color('white')
    ax.spines['top'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['right'].set_color('white')
    ax.tick_params(colors='white', which='both')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    ax.title.set_color('white')

    legend_handles = []
    legend_labels = []

    # Plot predicted tracks
    # Supervised tracks: solid lines with markers, bright colors
    # Excluded tracks: dashed lines, no markers, gray/faded
    if pred_track_angles and track_colors:
        for track_id, angles in pred_track_angles.items():
            if angles:
                frame_vals, angle_vals = zip(*angles)
                color = tuple(c/255 for c in track_colors.get(track_id, (0, 255, 0)))
                is_supervised = track_is_supervised.get(track_id, True)

                if is_supervised:
                    # Supervised: solid line with square markers
                    line, = ax.plot(frame_vals, angle_vals, 's-', color=color,
                                    markersize=4, linewidth=1.5, alpha=0.9)
                    label = f'Pred T{track_id} [TOP-K]'
                else:
                    # Excluded: dashed line, no markers, faded
                    line, = ax.plot(frame_vals, angle_vals, ':', color=color,
                                    linewidth=1.5, alpha=0.5)
                    label = f'Pred T{track_id} [EXCL]'

                legend_handles.append(line)
                legend_labels.append(label)

    # Plot GT tracks (green dashed = detected, red dashed = missed)
    if gt_track_angles and gt_track_colors:
        for track_id, angles in gt_track_angles.items():
            if angles:
                frame_vals, angle_vals = zip(*angles)
                color = tuple(c/255 for c in gt_track_colors.get(track_id, (255, 255, 255)))
                line, = ax.plot(frame_vals, angle_vals, '--', color=color, linewidth=2.5, alpha=0.85)
                legend_handles.append(line)
                status = "OK" if track_id in covered_gt_tracks else "MISS"
                legend_labels.append(f'GT {track_id} [{status}]')

    # Plot untracked detections
    if untracked_angles:
        ut_frames, ut_vals = zip(*untracked_angles)
        scatter = ax.scatter(ut_frames, ut_vals, marker='x', c='orange', s=15, alpha=0.6)
        legend_handles.append(scatter)
        legend_labels.append('Untracked')

    ax.set_xlabel('Frame', fontsize=12, color='white')
    ax.set_ylabel('Angle (degrees)', fontsize=12, color='white')
    ax.set_xlim(0, T)
    ax.set_ylim(-90, 90)
    ax.grid(True, alpha=0.2, color='gray')

    n_tracks = len(track_detections)
    n_gt = len(gt_track_angles) if gt_track_angles else 0
    n_covered = len(covered_gt_tracks)
    n_supervised = sum(1 for v in track_is_supervised.values() if v)

    # Build title with loss info if available
    coverage_str = f"{n_covered}/{n_gt}" if n_gt > 0 else "N/A"
    supervised_str = f", supervised: {n_supervised}/{n_tracks}" if supervised_track_ids is not None else ""
    title = f'Track Angles - {clip_name} (Epoch {epoch}) | Pred: {n_tracks}, GT: {n_gt} (covered: {coverage_str}{supervised_str})'
    ax.set_title(title, fontsize=14, color='white')

    # Add loss info as text annotation if provided
    if loss_info:
        loss_text_lines = []
        if 'track_loss' in loss_info:
            loss_text_lines.append(f"Track: {loss_info['track_loss']:.4f}")
        if 'count_loss' in loss_info:
            loss_text_lines.append(f"Count: {loss_info['count_loss']:.4f}")
        if 'ce' in loss_info and 'background' in loss_info:
            ce_bg_ratio = loss_info['ce'] / max(loss_info['background'], 1e-6)
            loss_text_lines.append(f"CE: {loss_info['ce']:.4f} | BG: {loss_info['background']:.4f} (ratio: {ce_bg_ratio:.2f}x)")
        if 'soft_count' in loss_info and 'target_count' in loss_info:
            loss_text_lines.append(f"SoftCount: {loss_info['soft_count']:.1f} | Target: {loss_info['target_count']}")

        if loss_text_lines:
            loss_text = '\n'.join(loss_text_lines)
            ax.text(0.02, 0.98, loss_text, transform=ax.transAxes, fontsize=9,
                    verticalalignment='top', color='yellow', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

    if legend_handles:
        legend = ax.legend(legend_handles, legend_labels, loc='upper right', fontsize=9,
                          facecolor='black', edgecolor='gray', labelcolor='white')
        for text in legend.get_texts():
            text.set_color('white')

    # Save to output directory
    angles_dir = output_dir / domain / "track_angles"
    angles_dir.mkdir(parents=True, exist_ok=True)
    save_path = angles_dir / f"{clip_name}_epoch_{epoch:03d}.png"

    plt.tight_layout()
    plt.savefig(save_path, facecolor='black', edgecolor='none', dpi=100)
    plt.close(fig)


# =============================================================================
# LoRA Module
# =============================================================================
class LoRALinear(nn.Module):
    """
    LoRA adapter for a linear layer.
    Replaces W with W + BA where B and A are low-rank matrices.

    Supports bypass mode for computing LoRA-delta features:
    - When bypass is enabled, forward returns only the original linear output (W·x)
    - This allows computing the LoRA contribution as: full_output - bypassed_output
    """

    # Class-level flag to bypass LoRA computation (return frozen weights only)
    _bypass_enabled: bool = False

    @classmethod
    def enable_bypass(cls):
        """Enable bypass mode: forward returns only original_linear(x), no LoRA."""
        cls._bypass_enabled = True

    @classmethod
    def disable_bypass(cls):
        """Disable bypass mode: forward returns original_linear(x) + LoRA(x)."""
        cls._bypass_enabled = False

    def __init__(
        self,
        original_linear: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        self.original_linear = original_linear
        d_out, d_in = original_linear.weight.shape
        self.in_features = d_in
        self.out_features = d_out

        # Freeze original weights
        self.original_linear.weight.requires_grad = False
        if self.original_linear.bias is not None:
            self.original_linear.bias.requires_grad = False

        # LoRA matrices - initialize on same device as original weights
        device = original_linear.weight.device
        dtype = original_linear.weight.dtype
        self.lora_A = nn.Parameter(torch.zeros(rank, d_in, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank, device=device, dtype=dtype))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def init_lora_B_nonzero(self, std: float = 0.01):
        """Initialize lora_B with small non-zero values for delta-only DINO mode.

        Call this after LoRA injection for modules that need non-zero delta from the start.
        """
        nn.init.normal_(self.lora_B, mean=0.0, std=std)

    @property
    def weight(self) -> torch.Tensor:
        return self.original_linear.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.original_linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_out = self.original_linear(x)

        # In bypass mode, return only frozen weights (no LoRA contribution)
        if LoRALinear._bypass_enabled:
            return original_out

        lora_out = self.dropout(x)
        lora_out = F.linear(lora_out, self.lora_A)
        lora_out = F.linear(lora_out, self.lora_B)
        return original_out + self.scaling * lora_out

    def get_lora_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            "lora_A": self.lora_A.data.clone(),
            "lora_B": self.lora_B.data.clone(),
        }


class lora_bypass_context:
    """Context manager to temporarily enable LoRA bypass mode.

    Usage:
        with lora_bypass_context():
            frozen_features = model.forward_dino(images)
        # LoRA is re-enabled after exiting context

    This is useful for computing LoRA-delta features:
        full_features = model.forward_dino(images)  # W·x + LoRA(x)
        with lora_bypass_context():
            frozen_features = model.forward_dino(images)  # W·x only
        lora_delta = full_features - frozen_features  # LoRA contribution only
    """

    def __enter__(self):
        LoRALinear.enable_bypass()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        LoRALinear.disable_bypass()
        return False


def inject_lora_into_model(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_modules: Optional[List[str]] = None,
) -> Dict[str, LoRALinear]:
    """Inject LoRA adapters into the model's linear layers."""
    if target_modules is None:
        # Include all patterns for comprehensive coverage:
        # - Standard attention: q_proj, k_proj, v_proj, out_proj
        # - Transformer MLP: linear1, linear2, fc1, fc2
        # - SAM MLPBlock: lin1, lin2 (different from linear1/linear2)
        # - Language backbone (CLIP): c_fc, c_proj
        # - General patterns: attn, mlp, self_attn, cross_attn, decoder, transformer
        target_modules = [
            "q_proj", "k_proj", "v_proj", "out_proj",
            "self_attn", "cross_attn", "attn",
            "linear1", "linear2", "lin1", "lin2",
            "mlp", "fc1", "fc2", "c_fc", "c_proj",
            "decoder", "transformer",
        ]

    lora_modules = {}

    def should_inject(name: str) -> bool:
        return any(target in name for target in target_modules)

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and should_inject(name):
            parts = name.rsplit(".", 1)
            if len(parts) == 2:
                parent_name, attr_name = parts
                parent = dict(model.named_modules())[parent_name]
            else:
                parent = model
                attr_name = name

            lora_linear = LoRALinear(
                original_linear=module,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
            )
            setattr(parent, attr_name, lora_linear)
            lora_modules[name] = lora_linear
            print(f"  Injected LoRA into: {name} ({module.weight.shape})")

    return lora_modules


def get_lora_params(model: nn.Module) -> List[nn.Parameter]:
    """Get all LoRA parameters from the model."""
    params = []
    for module in model.modules():
        if isinstance(module, LoRALinear):
            params.extend([module.lora_A, module.lora_B])
    return params


def compute_sft_proximal_loss(
    current_params: List[nn.Parameter],
    ref_params: List[torch.Tensor],
) -> torch.Tensor:
    """L2 penalty between current trainable params and their SFT reference snapshot.

    Encourages the adapted model to stay close to its source-finetuned initialization,
    analogous to the KL penalty in PPO/RLHF applied in weight space.
    """
    loss = torch.tensor(0.0, device=current_params[0].device)
    for p, ref in zip(current_params, ref_params):
        loss = loss + (p - ref).pow(2).sum()
    return loss


# =============================================================================
# DINOv2 Components
# =============================================================================
class DINOv2Head(nn.Module):
    """Projection head for DINOv2.

    Args:
        skip_normalize: If True, skip the L2 normalization before the last layer.
                        Useful for delta features where normalization can collapse
                        different inputs to similar unit vectors.
    """
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 2048,
        skip_normalize: bool = False,
        bottleneck_dim: int = 256,
        out_dim: int = 65536,
        nlayers: int = 3,
    ):
        super().__init__()
        self.skip_normalize = skip_normalize

        nlayers = max(nlayers, 1)
        if nlayers == 1:
            self.mlp = nn.Linear(in_dim, bottleneck_dim)
        else:
            layers = [nn.Linear(in_dim, hidden_dim), nn.GELU()]
            for _ in range(nlayers - 2):
                layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
            layers.append(nn.Linear(hidden_dim, bottleneck_dim))
            self.mlp = nn.Sequential(*layers)

        self.apply(self._init_weights)

        self.last_layer = nn.utils.weight_norm(
            nn.Linear(bottleneck_dim, out_dim, bias=False)
        )
        # Keep weight_g at 1.0 and frozen (original DINO approach)
        # We'll address uniform outputs through other means (lower out_dim, warmup)
        self.last_layer.weight_g.data.fill_(1)
        self.last_layer.weight_g.requires_grad = False

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.mlp(x)
        if not self.skip_normalize:
            x = F.normalize(x, dim=-1, p=2)
        x = self.last_layer(x)
        return x


class DINOv2Loss(nn.Module):
    """DINOv2 loss with teacher-student distillation and centering."""
    def __init__(
        self,
        out_dim: int,
        teacher_temp: float = 0.04,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ):
        super().__init__()
        self.teacher_temp = teacher_temp
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(self, student_output, teacher_output):
        student_out = student_output / self.student_temp
        teacher_out = F.softmax((teacher_output - self.center) / self.teacher_temp, dim=-1)
        teacher_out = teacher_out.detach()

        loss = torch.sum(-teacher_out * F.log_softmax(student_out, dim=-1), dim=-1)
        loss = loss.mean()

        self.update_center(teacher_output)
        return loss

    def forward_multiview(
        self,
        student_outputs: List[torch.Tensor],
        teacher_outputs: List[torch.Tensor],
    ) -> torch.Tensor:
        """DINO loss pairing each teacher global view with all student views."""
        if not student_outputs or not teacher_outputs:
            return torch.tensor(0.0, device=self.center.device)

        total_loss = 0.0
        n_terms = 0

        for teacher_out in teacher_outputs:
            teacher_probs = F.softmax((teacher_out - self.center) / self.teacher_temp, dim=-1).detach()
            for student_out in student_outputs:
                student_logits = student_out / self.student_temp
                loss = torch.sum(
                    -teacher_probs * F.log_softmax(student_logits, dim=-1), dim=-1
                ).mean()
                total_loss = total_loss + loss
                n_terms += 1

        if n_terms == 0:
            return torch.tensor(0.0, device=self.center.device)

        self.update_center(torch.cat(teacher_outputs, dim=0))
        return total_loss / n_terms

    def set_teacher_temp(self, temp: float):
        """Update teacher temperature (used for warmup scheduling)."""
        self.teacher_temp = temp

    @torch.no_grad()
    def update_center(self, teacher_output):
        batch_center = torch.mean(teacher_output, dim=0, keepdim=True)
        self.center = self.center * self.center_momentum + batch_center * (1 - self.center_momentum)


# =============================================================================
# DINO-Style Student Augmentation
# =============================================================================
class DINOStudentAugmentation(nn.Module):
    """
    DINO-style augmentations for student views.

    The key insight in DINO is that student and teacher must see DIFFERENT views
    of the same image. The teacher sees clean/global views while the student sees
    augmented/local views. Without this asymmetry, the loss stays constant because
    student and teacher produce identical outputs.

    Generates multi-crop DINO views:
    - Student views: 2 global + N local crops with stronger photometric augmentation
    - Teacher views: 2 global crops with cleaner/milder augmentation

    Crops are object-aware when motion masks are provided.
    """

    def __init__(
        self,
        strength: float = 1.0,  # 0.0 = no augmentation, 1.0 = full DINO augmentation
        num_local_crops: int = 6,
        global_crop_scale: Tuple[float, float] = (0.5, 1.0),
        local_crop_scale: Tuple[float, float] = (0.2, 0.5),
        global_output_size: int = 320,
        local_output_size: int = 128,
        motion_aware_crop_prob: float = 0.7,
        flip_prob: float = 0.5,
        color_jitter_prob: float = 0.6,
        blur_prob_student: float = 0.15,
        blur_prob_teacher: float = 0.1,
        solarize_prob: float = 0.0,
    ):
        super().__init__()
        self.strength = strength
        self.num_local_crops = num_local_crops
        self.global_crop_scale = global_crop_scale
        self.local_crop_scale = local_crop_scale
        self.global_output_size = global_output_size
        self.local_output_size = local_output_size
        self.motion_aware_crop_prob = motion_aware_crop_prob
        self.flip_prob = flip_prob * strength
        self.color_jitter_prob = color_jitter_prob * strength
        self.blur_prob_student = blur_prob_student * strength
        self.blur_prob_teacher = blur_prob_teacher
        self.solarize_prob = solarize_prob * strength

        # Weakened color jitter (better for non-natural/tiny-object video frames)
        self.brightness = 0.2 * strength
        self.contrast = 0.2 * strength
        self.saturation = 0.1 * strength
        self.hue = 0.05 * strength

        # Weaker blur than default DINO-style heavy settings
        self.blur_kernel_size = 11
        self.blur_sigma_min = 0.1
        self.blur_sigma_max = 1.0

        # Solarization threshold
        self.solarize_threshold = 0.5

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Apply augmentations to a batch of images.

        Args:
            images: [B, C, H, W] tensor in [0, 1] range

        Returns:
            Augmented images [B, C, H, W]
        """
        # Backward-compat path: single-view student augmentation.
        views, _, _, _ = self.generate_views(images, motion_masks=None)
        return views[0]

    def generate_views(
        self,
        images: torch.Tensor,
        motion_masks: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[Optional[torch.Tensor]], List[Optional[torch.Tensor]]]:
        """Generate multi-crop views for student/teacher.

        Args:
            images: [B, C, H, W] in [0, 1]
            motion_masks: optional [B, H, W] in [0, 1] for object-aware crops
        Returns:
            student_views: [2 global + num_local] tensors, each [B, C, H, W]
            teacher_views: [2 global] tensors, each [B, C, H, W]
            student_mask_views: per-view cropped motion masks [B, 1, H', W'] or None
            teacher_mask_views: per-view cropped motion masks [B, 1, H', W'] or None
        """
        B, C, H, W = images.shape
        student_views: List[torch.Tensor] = []
        teacher_views: List[torch.Tensor] = []
        student_mask_views: List[Optional[torch.Tensor]] = []
        teacher_mask_views: List[Optional[torch.Tensor]] = []

        n_global = 2
        n_local = max(self.num_local_crops, 0)
        total_student_views = n_global + n_local

        for view_idx in range(total_student_views):
            is_global = view_idx < n_global
            scale_range = self.global_crop_scale if is_global else self.local_crop_scale
            output_size = self.global_output_size if is_global else self.local_output_size
            view_batch = []
            mask_batch = []
            for i in range(B):
                img = images[i]
                mm = motion_masks[i] if motion_masks is not None else None
                crop, crop_mask = self._sample_crop(img, scale_range, mm, output_size)
                crop = self._apply_student_photometric(crop)
                view_batch.append(crop)
                mask_batch.append(crop_mask)
            student_views.append(torch.stack(view_batch, dim=0))
            if mask_batch[0] is not None:
                student_mask_views.append(torch.stack(mask_batch, dim=0))
            else:
                student_mask_views.append(None)

        # Teacher gets two cleaner global views
        for _ in range(2):
            view_batch = []
            mask_batch = []
            for i in range(B):
                img = images[i]
                mm = motion_masks[i] if motion_masks is not None else None
                crop, crop_mask = self._sample_crop(
                    img, self.global_crop_scale, mm, self.global_output_size
                )
                crop = self._apply_teacher_photometric(crop)
                view_batch.append(crop)
                mask_batch.append(crop_mask)
            teacher_views.append(torch.stack(view_batch, dim=0))
            if mask_batch[0] is not None:
                teacher_mask_views.append(torch.stack(mask_batch, dim=0))
            else:
                teacher_mask_views.append(None)

        return student_views, teacher_views, student_mask_views, teacher_mask_views

    def _sample_crop(
        self,
        img: torch.Tensor,
        scale_range: Tuple[float, float],
        motion_mask: Optional[torch.Tensor] = None,
        output_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Sample a random/object-aware crop and resize back to original resolution.

        Returns:
            crop: [C, H', W'] cropped and resized image
            crop_mask: [1, H', W'] cropped and resized motion mask, or None
        """
        C, H, W = img.shape
        min_scale, max_scale = scale_range
        scale = random.uniform(min_scale, max_scale)
        crop_area = int(scale * H * W)
        side = int(max(8, min(H, W, math.sqrt(crop_area))))
        crop_h, crop_w = side, side

        use_motion = (
            motion_mask is not None
            and random.random() < self.motion_aware_crop_prob
            and torch.is_tensor(motion_mask)
            and motion_mask.numel() > 0
            and float(motion_mask.sum().item()) > 1e-6
        )

        if use_motion:
            mask = motion_mask.float()
            if mask.dim() == 3:
                mask = mask.mean(dim=0)
            probs = (mask.flatten() + 1e-6)
            probs = probs / probs.sum()
            idx = torch.multinomial(probs, num_samples=1).item()
            cy = idx // W
            cx = idx % W
            y0 = int(max(0, min(H - crop_h, cy - crop_h // 2)))
            x0 = int(max(0, min(W - crop_w, cx - crop_w // 2)))
        else:
            y0 = random.randint(0, max(H - crop_h, 0))
            x0 = random.randint(0, max(W - crop_w, 0))

        crop = img[:, y0:y0 + crop_h, x0:x0 + crop_w]
        target_h = max(8, int(output_size)) if output_size is not None else H
        target_w = max(8, int(output_size)) if output_size is not None else W

        # Crop and resize the motion mask using the same geometry
        crop_mask = None
        if motion_mask is not None:
            mm = motion_mask.float()
            if mm.dim() == 2:
                mm = mm.unsqueeze(0)  # [1, H, W]
            crop_mask = mm[:, y0:y0 + crop_h, x0:x0 + crop_w]
            if crop_mask.shape[1] != target_h or crop_mask.shape[2] != target_w:
                crop_mask = F.interpolate(
                    crop_mask.unsqueeze(0),
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)

        if crop.shape[1] != target_h or crop.shape[2] != target_w:
            crop = F.interpolate(
                crop.unsqueeze(0),
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        return crop.clamp(0, 1), crop_mask

    def _apply_student_photometric(self, img: torch.Tensor) -> torch.Tensor:
        if self.strength == 0:
            return img
        if random.random() < self.flip_prob:
            img = torch.flip(img, dims=[2])
        if random.random() < self.color_jitter_prob:
            img = self._color_jitter(img)
        if random.random() < self.blur_prob_student:
            img = self._gaussian_blur(img)
        if self.solarize_prob > 0 and random.random() < self.solarize_prob:
            img = self._solarize(img)
        return img.clamp(0, 1)

    def _apply_teacher_photometric(self, img: torch.Tensor) -> torch.Tensor:
        # Cleaner teacher view: no solarize, mild blur only
        if random.random() < self.blur_prob_teacher:
            img = self._gaussian_blur(img)
        return img.clamp(0, 1)

    def _color_jitter(self, img: torch.Tensor) -> torch.Tensor:
        """Apply random color jitter."""
        # Brightness
        if self.brightness > 0:
            factor = 1.0 + random.uniform(-self.brightness, self.brightness)
            img = img * factor

        # Contrast
        if self.contrast > 0:
            factor = 1.0 + random.uniform(-self.contrast, self.contrast)
            mean = img.mean()
            img = (img - mean) * factor + mean

        # Saturation (only for RGB)
        if self.saturation > 0 and img.shape[0] == 3:
            factor = 1.0 + random.uniform(-self.saturation, self.saturation)
            gray = 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
            img = img * factor + gray.unsqueeze(0) * (1 - factor)

        # Hue (simplified - shift in RGB space)
        if self.hue > 0 and img.shape[0] == 3:
            shift = random.uniform(-self.hue, self.hue)
            # Rotate RGB channels slightly
            img = torch.roll(img, shifts=int(shift * 3), dims=0)

        return img.clamp(0, 1)

    def _gaussian_blur(self, img: torch.Tensor) -> torch.Tensor:
        """Apply Gaussian blur."""
        sigma = random.uniform(self.blur_sigma_min, self.blur_sigma_max)

        # Create Gaussian kernel
        k = self.blur_kernel_size
        x = torch.arange(k, dtype=img.dtype, device=img.device) - k // 2
        kernel_1d = torch.exp(-x**2 / (2 * sigma**2))
        kernel_1d = kernel_1d / kernel_1d.sum()

        # Apply separable convolution
        C = img.shape[0]
        img = img.unsqueeze(0)  # [1, C, H, W]

        # Horizontal blur
        kernel_h = kernel_1d.view(1, 1, 1, k).expand(C, 1, 1, k)
        img = F.pad(img, (k//2, k//2, 0, 0), mode='reflect')
        img = F.conv2d(img, kernel_h, groups=C)

        # Vertical blur
        kernel_v = kernel_1d.view(1, 1, k, 1).expand(C, 1, k, 1)
        img = F.pad(img, (0, 0, k//2, k//2), mode='reflect')
        img = F.conv2d(img, kernel_v, groups=C)

        return img.squeeze(0)

    def _solarize(self, img: torch.Tensor) -> torch.Tensor:
        """Apply solarization (invert pixels above threshold)."""
        mask = img > self.solarize_threshold
        img = torch.where(mask, 1 - img, img)
        return img


# =============================================================================
# Model Wrapper for Full Detector with DINOv2 Heads
# =============================================================================
class SAM3DINOv2TracksModel(nn.Module):
    """
    Wrapper around SAM3 full detector with DINOv2 heads.

    Supports both:
    - DINOv2 forward pass (for self-supervised loss)
    - Detection forward pass (for track-aware loss)
    """
    def __init__(
        self,
        detector,
        embed_dim: int = None,
        dino_out_dim: int = 65536,
        spatial_size: int = None,
        dino_head_skip_normalize: bool = False,
        auto_detect: bool = True,
    ):
        super().__init__()
        self.detector = detector
        self.vision_backbone = detector.backbone.vision_backbone

        # Auto-detect dimensions
        if auto_detect and (embed_dim is None or spatial_size is None):
            print("Auto-detecting vision backbone output dimensions...")
            with torch.no_grad():
                original_device = next(self.vision_backbone.parameters()).device
                self.vision_backbone.cpu()

                dummy_input = torch.randn(1, 3, 1008, 1008)
                output = self.vision_backbone(dummy_input)
                sam3_out = output[0]

                largest_feat = max(sam3_out, key=lambda x: x.shape[2] * x.shape[3])
                detected_embed_dim = largest_feat.shape[1]
                detected_spatial_size = largest_feat.shape[2]

                print(f"  Detected embed_dim: {detected_embed_dim}")
                print(f"  Detected spatial_size: {detected_spatial_size}")

                self.vision_backbone.to(original_device)

                if embed_dim is None:
                    embed_dim = detected_embed_dim
                if spatial_size is None:
                    spatial_size = detected_spatial_size

        if embed_dim is None:
            embed_dim = 1024
        if spatial_size is None:
            spatial_size = 72

        self.embed_dim = embed_dim
        self.spatial_size = spatial_size
        self.num_patches = spatial_size * spatial_size

        # Learnable CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # DINOv2 projection head
        self.dino_head = DINOv2Head(
            in_dim=embed_dim,
            out_dim=dino_out_dim,
            hidden_dim=2048,
            bottleneck_dim=256,
            skip_normalize=dino_head_skip_normalize,
        )

    def _extract_pooled_features(
        self, images: torch.Tensor, motion_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Extract pooled features from vision backbone.

        Args:
            images: [B, C, H, W]
            motion_mask: optional [B, 1, H_img, W_img] in [0, 1]

        Returns:
            features_pooled: [B, embed_dim]
        """
        backbone_output = self.vision_backbone(images)
        sam3_out = backbone_output[0]

        # Find matching feature map
        features_spatial = None
        for feat in sam3_out:
            if feat.shape[1] == self.embed_dim and feat.shape[2] == self.spatial_size:
                features_spatial = feat
                break

        if features_spatial is None:
            features_spatial = sam3_out[0]

        B, C, H, W = features_spatial.shape

        if motion_mask is not None:
            # Downsample motion mask to feature map spatial size
            mask_ds = F.interpolate(
                motion_mask.float(),          # [B, 1, H_img, W_img]
                size=(H, W),
                mode="bilinear",
                align_corners=False,
            )                                 # [B, 1, H, W]
            # Floor to avoid near-zero everywhere: add small epsilon and re-normalize
            mask_ds = mask_ds + 1e-4
            # Normalize so weights sum to 1 over spatial dims per sample
            weight = mask_ds / mask_ds.sum(dim=[2, 3], keepdim=True)  # [B, 1, H, W]
            features_pooled = (features_spatial * weight).sum(dim=[2, 3])  # [B, C]
        else:
            features_pooled = features_spatial.mean(dim=[2, 3])  # [B, C]

        return features_pooled

    def forward_dino(
        self,
        images: torch.Tensor,
        motion_mask: Optional[torch.Tensor] = None,
        lora_delta_only: bool = False,
        delta_scale: float = 1.0,
    ):
        """Forward pass for DINOv2 loss (vision features only).

        When a motion_mask is provided, uses motion-weighted spatial pooling so
        that backbone tokens covering the object contribute more than background.
        Falls back to global average pooling when no mask is given.

        Args:
            images: [B, C, H, W]
            motion_mask: optional [B, 1, H_img, W_img] in [0, 1].  Will be
                         downsampled to the feature map spatial size.
            lora_delta_only: if True, compute only the LoRA contribution to features
                             by running backbone twice (with and without LoRA) and
                             taking the difference. This gives DINO a cleaner signal
                             when student/teacher share frozen backbone weights.
            delta_scale: scale factor for LoRA delta (only used when lora_delta_only=True).
                         LoRA deltas are typically small; scaling up helps DINO head
                         produce non-uniform outputs.

        Returns:
            dino_output: [B, dino_out_dim] projected features for DINO loss
        """
        if lora_delta_only:
            # CRITICAL: Use eval mode to disable dropout during delta computation.
            # Otherwise, dropout randomness causes full_features != frozen_features
            # even when lora_B=0, making the delta meaningless noise.
            was_training = self.training
            if was_training:
                self.eval()

            # Full forward (with LoRA): W·x + LoRA(x)
            full_features = self._extract_pooled_features(images, motion_mask)

            # Bypassed forward (without LoRA): W·x only
            with lora_bypass_context():
                frozen_features = self._extract_pooled_features(images, motion_mask)

            # Restore training mode
            if was_training:
                self.train()

            # LoRA delta: the contribution from LoRA adapters only
            lora_delta = full_features - frozen_features

            # Scale delta to match expected input magnitude for DINO head.
            # Raw delta L2 is typically ~0.1-0.2, full features are ~2.0.
            # Use delta_scale ~15-20 to bring delta magnitude to ~2.0.
            # Don't L2-normalize: we want to preserve magnitude differences between samples.
            lora_delta = lora_delta * delta_scale

            # Skip cls_token for delta mode - it's a constant offset that doesn't help
            # distinguish between student/teacher deltas
            dino_output = self.dino_head(lora_delta)
        else:
            # Original behavior: full features through DINO head
            features_pooled = self._extract_pooled_features(images, motion_mask)
            cls_tokens = self.cls_token.squeeze(1)  # [1, embed_dim]
            combined = features_pooled + cls_tokens  # [B, embed_dim]
            dino_output = self.dino_head(combined)

        return dino_output

    def forward_detection(self, images, text_prompt: str):
        """Forward pass for detection with gradients (for track-aware loss).
        
        Returns raw logits and boxes without filtering, enabling gradient flow
        through the full detector for end-to-end training.
        
        Args:
            images: Input images tensor [B, C, H, W]
            text_prompt: Text prompt for detection (e.g., "sonarfish")
            
        Returns:
            pred_logits: Raw logits [B, num_queries, 1]
            pred_boxes: Predicted boxes in normalized cxcywh [B, num_queries, 4]
        """
        from sam3.model.data_misc import FindStage
        from sam3.model.geometry_encoders import Prompt
        
        B = images.shape[0]
        detector = self.detector
        
        # Get device from detector's parameters (ensures consistency with model weights)
        model_device = next(detector.parameters()).device
        
        # Ensure images are on the correct device
        if images.device != model_device:
            images = images.to(model_device)
        
        # Forward through backbone (this uses LoRA-adapted vision encoder)
        backbone_out = detector.backbone(images, [text_prompt] * B)
        
        # Move backbone outputs to model device if needed
        if isinstance(backbone_out, dict):
            def move_to_device(obj, device):
                if isinstance(obj, torch.Tensor):
                    return obj.to(device) if obj.device != device else obj
                elif isinstance(obj, list):
                    return [move_to_device(x, device) for x in obj]
                elif isinstance(obj, dict):
                    return {k: move_to_device(v, device) for k, v in obj.items()}
                return obj
            backbone_out = move_to_device(backbone_out, model_device)
        
        # Create empty geometric prompts (detection mode - no boxes/points given)
        find_input = FindStage(
            img_ids=torch.arange(B, device=model_device),
            text_ids=torch.zeros(B, dtype=torch.long, device=model_device),
            input_boxes=None,
            input_boxes_mask=None,
            input_boxes_label=None,
            input_points=None,
            input_points_mask=None,
            object_ids=None,
        )
        
        geometric_prompt = Prompt(
            box_embeddings=torch.zeros(0, B, 4, device=model_device),
            box_mask=torch.zeros(B, 0, device=model_device, dtype=torch.bool),
            box_labels=torch.zeros(0, B, device=model_device, dtype=torch.long),
            point_embeddings=torch.zeros(0, B, 2, device=model_device),
            point_mask=torch.zeros(B, 0, device=model_device, dtype=torch.bool),
            point_labels=torch.zeros(0, B, device=model_device, dtype=torch.long),
        )
        
        # Encode prompts
        prompt, prompt_mask, backbone_out = detector._encode_prompt(
            backbone_out, find_input, geometric_prompt
        )
        
        # Run encoder
        backbone_out, encoder_out, _ = detector._run_encoder(
            backbone_out, find_input, prompt, prompt_mask
        )
        
        # Run decoder
        out = {"encoder_hidden_states": encoder_out["encoder_hidden_states"]}
        out, hs = detector._run_decoder(
            memory=out["encoder_hidden_states"],
            pos_embed=encoder_out["pos_embed"],
            src_mask=encoder_out["padding_mask"],
            out=out,
            prompt=prompt,
            prompt_mask=prompt_mask,
            encoder_out=encoder_out,
        )
        
        pred_logits = out["pred_logits"]  # [B, num_queries, 1]
        pred_boxes = out["pred_boxes"]    # [B, num_queries, 4] normalized cxcywh
        
        return pred_logits, pred_boxes


# =============================================================================
# EMA Teacher
# =============================================================================
class EMATeacher:
    """Exponential Moving Average teacher for self-distillation.

    Uses state_dict copying to avoid deepcopy issues with weight_norm and
    other non-leaf tensors in complex models like SAM3.

    Supports separate EMA for LoRA weights when backbone is shared between
    student and teacher (required for proper DINOv2 training).
    """
    def __init__(
        self,
        student_model: nn.Module,
        decay: float = 0.996,
        model_builder_fn=None,
        model_builder_kwargs: Optional[Dict[str, Any]] = None,
        lora_modules: Optional[Dict[str, nn.Module]] = None,
        lora_config: Optional[Dict[str, Any]] = None,
        dino_head_skip_normalize: bool = False,
    ):
        """
        Initialize EMA teacher.

        Args:
            student_model: The student model to create a teacher copy of
            decay: EMA decay rate (default: 0.996)
            model_builder_fn: Optional function to build a fresh model instance.
                              If None, will try to use state_dict on existing model.
            model_builder_kwargs: Optional kwargs for model_builder_fn
            lora_modules: Optional dict of LoRA modules for separate EMA tracking.
                          If provided, teacher will have its own EMA copy of LoRA weights.
            lora_config: Optional dict with LoRA config (rank, alpha, dropout, target, patterns)
                         for injecting LoRA into teacher backbone.
            dino_head_skip_normalize: Skip L2 normalization in DINO head (for delta-only mode)
        """
        self.decay = decay
        self.model_builder_fn = model_builder_fn
        self.model_builder_kwargs = model_builder_kwargs or {}
        self.lora_modules = lora_modules
        self.lora_config = lora_config
        self.dino_head_skip_normalize = dino_head_skip_normalize

        # Create teacher as a copy of student
        self.teacher = self._create_teacher_copy(student_model)

        # Freeze teacher parameters
        for param in self.teacher.parameters():
            param.requires_grad = False

        # Track teacher's LoRA modules for EMA updates
        self.teacher_lora_modules: Dict[str, nn.Module] = {}
        if hasattr(self.teacher, 'detector'):
            for name, module in self.teacher.detector.named_modules():
                if hasattr(module, 'lora_A') and hasattr(module, 'lora_B'):
                    self.teacher_lora_modules[name] = module

        # Initialize separate LoRA state for teacher (EMA of student LoRA)
        # This is a backup tracking mechanism
        self.teacher_lora_state: Dict[str, Dict[str, torch.Tensor]] = {}
        if lora_modules:
            for name, module in lora_modules.items():
                self.teacher_lora_state[name] = {
                    'lora_A': module.lora_A.data.clone(),
                    'lora_B': module.lora_B.data.clone(),
                }
            print(f"  EMA Teacher: tracking {len(lora_modules)} student LoRA modules")
        if self.teacher_lora_modules:
            print(f"  EMA Teacher: found {len(self.teacher_lora_modules)} teacher LoRA modules")

    def _create_teacher_copy(self, student_model: nn.Module) -> nn.Module:
        """Create a teacher model copy using state_dict (avoids deepcopy issues)."""
        # Get state dict from student (detach all tensors to avoid graph issues)
        student_state = {}
        for key, value in student_model.state_dict().items():
            student_state[key] = value.detach().clone()

        if self.model_builder_fn is not None:
            # Build a fresh model instance
            teacher = self.model_builder_fn(**self.model_builder_kwargs)
            teacher.load_state_dict(student_state, strict=False)
            return teacher

        # For SAM3DINOv2TracksModel, we need special handling
        try:
            if hasattr(student_model, 'detector'):
                # This is a SAM3DINOv2TracksModel - create teacher without deepcopy
                teacher = self._create_sam3_dinov2_teacher(student_model, student_state)
                return teacher
        except Exception:
            # A mid-construction failure here would previously fall through to
            # the deepcopy path, silently yielding a structurally different
            # teacher whose EMA updates then partially no-op. For the SAM3
            # path the teacher builder is expected to work — fail fast.
            traceback.print_exc()
            raise

        # Simple nn.Module case: deepcopy with cleanup
        return self._deepcopy_with_cleanup(student_model)

    def _create_sam3_dinov2_teacher(
        self, student_model: nn.Module, student_state: Dict[str, torch.Tensor]
    ) -> nn.Module:
        """Create teacher for SAM3DINOv2TracksModel with SEPARATE backbone.

        CRITICAL: Teacher must have its own backbone for DINO to work.
        With a shared backbone, student and teacher produce identical features
        and the DINO loss cannot decrease.
        """
        device = next(student_model.parameters()).device

        # Build a completely fresh SAM3 model for the teacher
        print("  Building separate SAM3 backbone for teacher (required for DINO)...")
        teacher_sam3 = _lazy_build_sam3_video_model(
            checkpoint_path=None,
            load_from_HF=True,
            device=device
        )

        # Only disable activation checkpointing for LoRA training
        # For full backbone training, keep checkpointing enabled to save memory
        if self.lora_config:
            disable_all_activation_checkpointing(teacher_sam3)
        else:
            print("  Keeping teacher activation checkpointing enabled (full backbone mode)")

        # Inject LoRA into teacher backbone (same structure as student)
        if self.lora_config:
            print(f"  Injecting LoRA into teacher backbone (rank={self.lora_config.get('rank', 8)})...")
            lora_target = self.lora_config.get('target', 'full')
            target_patterns = self.lora_config.get('patterns', [])

            if lora_target == "full":
                target_module = teacher_sam3
            elif lora_target == "vision":
                target_module = teacher_sam3.detector.backbone.vision_backbone
            elif lora_target == "language":
                target_module = teacher_sam3.detector.backbone.language_backbone
            elif lora_target == "decoder":
                target_module = teacher_sam3.detector.transformer
            else:
                target_module = teacher_sam3

            teacher_lora_mods = inject_lora_into_model(
                target_module,
                rank=self.lora_config.get('rank', 8),
                alpha=self.lora_config.get('alpha', 16.0),
                dropout=self.lora_config.get('dropout', 0.0),
                target_modules=target_patterns,
            )
            print(f"  Teacher LoRA injection: {len(teacher_lora_mods)} modules")
        else:
            teacher_lora_mods = {}

        # Create teacher wrapper with its own detector
        teacher = SAM3DINOv2TracksModel(
            detector=teacher_sam3.detector,  # SEPARATE detector, not shared!
            embed_dim=student_model.embed_dim,
            dino_out_dim=student_model.dino_head.last_layer.out_features,
            spatial_size=student_model.spatial_size,
            auto_detect=False,
            dino_head_skip_normalize=self.dino_head_skip_normalize,
        )

        # Copy ALL weights from student to teacher (proper EMA initialization)
        print(f"  Copying student weights to teacher (EMA initialization)...")

        # Step 1: Copy detector weights via state_dict (handles non-LoRA params)
        student_detector_state = student_model.detector.state_dict()
        load_result = teacher.detector.load_state_dict(student_detector_state, strict=False)
        if load_result.missing_keys:
            lora_missing = [k for k in load_result.missing_keys if 'lora_' in k]
            other_missing = [k for k in load_result.missing_keys if 'lora_' not in k]
            if lora_missing:
                print(f"    WARNING: {len(lora_missing)} LoRA keys missing in teacher detector!")
                print(f"      Examples: {lora_missing[:3]}")
            if other_missing:
                # Student and teacher are structurally identical by
                # construction here (same architecture, LoRA injected into
                # both), so ANY non-LoRA missing key means the teacher is NOT
                # a faithful copy and its EMA updates would partially no-op.
                raise RuntimeError(
                    f"Teacher detector is missing {len(other_missing)} non-LoRA "
                    f"keys present in the student (examples: {other_missing[:3]}); "
                    "refusing to train with a structurally divergent EMA teacher"
                )
        if load_result.unexpected_keys:
            lora_unexpected = [k for k in load_result.unexpected_keys if 'lora_' in k]
            other_unexpected = [k for k in load_result.unexpected_keys if 'lora_' not in k]
            if lora_unexpected:
                print(f"    WARNING: {len(lora_unexpected)} unexpected LoRA keys from student!")
                print(f"      Examples: {lora_unexpected[:3]}")
            if other_unexpected:
                print(f"    WARNING: {len(other_unexpected)} unexpected non-LoRA keys from student!")
                print(f"      Examples: {other_unexpected[:3]}")

        # Step 2: Copy dino_head and cls_token via full model state_dict
        teacher_state = teacher.state_dict()
        for full_key in teacher_state:
            if full_key in student_state:
                teacher_state[full_key] = student_state[full_key].clone()
        teacher.load_state_dict(teacher_state, strict=False)

        # Step 3: Direct LoRA parameter copy (bypasses state_dict key matching)
        # This is the most robust method — copies lora_A/lora_B directly between
        # matched LoRA modules, regardless of any state_dict key naming issues.
        if self.lora_modules and teacher_lora_mods:
            direct_copied = 0
            for name, t_mod in teacher_lora_mods.items():
                if name in self.lora_modules:
                    s_mod = self.lora_modules[name]
                    t_mod.lora_A.data.copy_(s_mod.lora_A.data)
                    t_mod.lora_B.data.copy_(s_mod.lora_B.data)
                    direct_copied += 1
            print(f"    Direct LoRA copy: {direct_copied}/{len(teacher_lora_mods)} teacher modules matched")

            if direct_copied == 0:
                # Names didn't match — try matching by stripping the target prefix
                print(f"    WARNING: No direct matches! Attempting suffix-based matching...")
                print(f"      Student LoRA names (first 3): {list(self.lora_modules.keys())[:3]}")
                print(f"      Teacher LoRA names (first 3): {list(teacher_lora_mods.keys())[:3]}")

                # Build suffix-keyed lookups (strip 'detector.' prefix if present)
                def _strip_prefix(name):
                    for prefix in ("detector.", "backbone.", "vision_backbone."):
                        if name.startswith(prefix):
                            name = name[len(prefix):]
                    return name

                s_by_suffix = {_strip_prefix(n): m for n, m in self.lora_modules.items()}
                t_by_suffix = {_strip_prefix(n): m for n, m in teacher_lora_mods.items()}

                direct_copied = 0
                for suffix, t_mod in t_by_suffix.items():
                    if suffix in s_by_suffix:
                        s_mod = s_by_suffix[suffix]
                        t_mod.lora_A.data.copy_(s_mod.lora_A.data)
                        t_mod.lora_B.data.copy_(s_mod.lora_B.data)
                        direct_copied += 1
                print(f"    Suffix-based LoRA copy: {direct_copied}/{len(teacher_lora_mods)}")

            # Verify: check that teacher lora_B is non-zero
            sample_name = next(iter(teacher_lora_mods))
            t_B_l2 = torch.norm(teacher_lora_mods[sample_name].lora_B.data).item()
            s_B_l2 = torch.norm(self.lora_modules[next(iter(self.lora_modules))].lora_B.data).item()
            print(f"    Verification — lora_B L2: student={s_B_l2:.6f}, teacher={t_B_l2:.6f}")
            if t_B_l2 == 0.0 and s_B_l2 > 0.0:
                print(f"    CRITICAL: Teacher lora_B is still zero after copy!")
        elif not teacher_lora_mods:
            print(f"    WARNING: No teacher LoRA modules found (injection may have failed)")
        elif not self.lora_modules:
            print(f"    No student LoRA modules provided — teacher LoRA stays at init")

        teacher = teacher.to(device)
        print(f"  Teacher model created (identical to student, will diverge via EMA)")

        # Verify backbones are actually different objects
        student_vb = student_model.vision_backbone
        teacher_vb = teacher.vision_backbone
        print(f"  Backbone verification:")
        print(f"    Student vision_backbone id: {id(student_vb)}")
        print(f"    Teacher vision_backbone id: {id(teacher_vb)}")
        print(f"    Same object: {student_vb is teacher_vb} (should be False!)")

        # Check a sample weight to verify they're different (noisy teacher)
        if hasattr(student_vb, 'patch_embed'):
            s_w = list(student_vb.patch_embed.parameters())[0]
            t_w = list(teacher_vb.patch_embed.parameters())[0]
            diff = torch.norm(s_w - t_w).item()
            print(f"    Patch embed weight diff: {diff:.6f} (should be > 0 due to noise!)")

        return teacher

    def _deepcopy_with_cleanup(self, student_model: nn.Module) -> nn.Module:
        """Attempt deepcopy with weight_norm cleanup (fallback method)."""
        # Remove weight_norm from all modules
        modules_with_weight_norm = []
        for name, module in student_model.named_modules():
            if hasattr(module, 'weight_g') and hasattr(module, 'weight_v'):
                modules_with_weight_norm.append((name, type(module)))
                try:
                    nn.utils.remove_weight_norm(module)
                except ValueError:
                    pass

        try:
            # Attempt deepcopy
            teacher = copy.deepcopy(student_model)
        finally:
            # Reapply weight_norm to student
            for name, module in student_model.named_modules():
                if any(n == name for n, _ in modules_with_weight_norm):
                    if isinstance(module, nn.Linear):
                        nn.utils.weight_norm(module, name='weight')
                        if hasattr(module, 'weight_g'):
                            module.weight_g.requires_grad = False

        # Reapply weight_norm to teacher
        for name, module in teacher.named_modules():
            if any(n == name for n, _ in modules_with_weight_norm):
                if isinstance(module, nn.Linear):
                    nn.utils.weight_norm(module, name='weight')
                    if hasattr(module, 'weight_g'):
                        module.weight_g.requires_grad = False

        return teacher

    @torch.no_grad()
    def update(self, student_model: nn.Module, debug_first_call: bool = False):
        """Update teacher parameters with EMA of student parameters.

        The full teacher state_dict already includes detector/backbone keys
        (nested under 'detector.*'), so a single EMA pass over the full
        state_dict covers cls_token, dino_head, LoRA, and backbone weights.
        """
        student_state = student_model.state_dict()
        teacher_state = self.teacher.state_dict()

        # Debug: check vision_backbone LoRA keys on first call
        if debug_first_call:
            s_vb_lora_A = [k for k in student_state if 'vision_backbone' in k and 'lora_A' in k]
            s_vb_lora_B = [k for k in student_state if 'vision_backbone' in k and 'lora_B' in k]
            t_vb_lora_B = [k for k in teacher_state if 'vision_backbone' in k and 'lora_B' in k]
            print(f"  [EMA Debug] Student vision_backbone: {len(s_vb_lora_A)} lora_A, {len(s_vb_lora_B)} lora_B")

            # Check lora_B values - are any non-zero? This is critical for delta computation
            if s_vb_lora_B:
                s_B_nonzero = sum(1 for k in s_vb_lora_B if torch.norm(student_state[k]).item() > 1e-8)
                t_B_nonzero = sum(1 for k in t_vb_lora_B if torch.norm(teacher_state[k]).item() > 1e-8)
                s_B_total_l2 = sum(torch.norm(student_state[k]).item() for k in s_vb_lora_B)
                t_B_total_l2 = sum(torch.norm(teacher_state[k]).item() for k in t_vb_lora_B)
                print(f"  [EMA Debug] Student lora_B: {s_B_nonzero}/{len(s_vb_lora_B)} non-zero, total L2={s_B_total_l2:.6f}")
                print(f"  [EMA Debug] Teacher lora_B: {t_B_nonzero}/{len(t_vb_lora_B)} non-zero, total L2={t_B_total_l2:.6f}")

            if s_vb_lora_A:
                sample_key = s_vb_lora_A[0]
                s_val = student_state[sample_key]
                t_val = teacher_state.get(sample_key)
                print(f"  [EMA Debug] Sample lora_A: {sample_key}")
                print(f"    Student L2: {torch.norm(s_val).item():.6f}")
                if t_val is not None:
                    print(f"    Teacher L2 (before EMA): {torch.norm(t_val).item():.6f}")
                else:
                    print(f"    Teacher: KEY NOT FOUND!")

        updated_count = 0
        lora_updated = 0
        for key in teacher_state:
            if key in student_state:
                teacher_state[key] = (
                    teacher_state[key] * self.decay +
                    student_state[key] * (1 - self.decay)
                )
                updated_count += 1
                if 'lora_' in key:
                    lora_updated += 1

        self.teacher.load_state_dict(teacher_state)

        if debug_first_call:
            print(f"  [EMA Debug] Updated {updated_count} keys ({lora_updated} LoRA)")
            # Check teacher after update
            new_teacher_state = self.teacher.state_dict()
            if s_vb_lora_A:
                sample_key = s_vb_lora_A[0]
                new_t_val = new_teacher_state.get(sample_key)
                if new_t_val is not None:
                    print(f"    Teacher L2 (after EMA): {torch.norm(new_t_val).item():.6f}")


# =============================================================================
# SAM3 Detector Wrapper
# =============================================================================
class SAM3Detector:
    """Wrapper for SAM3 model inference."""
    def __init__(self, model, device: str = "cuda"):
        self.model = model
        self.device = device

    def _move_dict_to_device(self, d: dict, device: str) -> dict:
        """Recursively move all tensors in a dict to the specified device."""
        result = {}
        for key, value in d.items():
            if isinstance(value, torch.Tensor):
                result[key] = value.to(device)
            elif isinstance(value, list):
                result[key] = [
                    t.to(device) if isinstance(t, torch.Tensor) else t
                    for t in value
                ]
            elif isinstance(value, dict):
                result[key] = self._move_dict_to_device(value, device)
            else:
                result[key] = value
        return result

    @torch.no_grad()
    def inference(
        self,
        frames: torch.Tensor,
        text_prompt: str = "sonarfish",
        conf_threshold: float = 0.1,
        debug: bool = False,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Run SAM3 inference on frames."""
        from sam3.model.data_misc import FindStage
        from sam3.model.geometry_encoders import Prompt

        results = []
        T = frames.shape[0]
        detector = self.model.detector
        all_raw_scores = []  # For debug

        # Process frames in batches to save memory
        batch_size = 4
        for batch_start in range(0, T, batch_size):
            batch_end = min(batch_start + batch_size, T)
            batch_frames = frames[batch_start:batch_end].to(self.device)
            B = batch_frames.shape[0]

            # Forward through backbone
            backbone_out = detector.backbone(batch_frames, [text_prompt] * B)

            # Get device from backbone output to ensure consistency
            # backbone_out is a dict with keys like 'vision_pos_enc', 'backbone_fpn'
            backbone_device = self.device
            if isinstance(backbone_out, dict):
                if 'vision_pos_enc' in backbone_out and backbone_out['vision_pos_enc']:
                    backbone_device = backbone_out['vision_pos_enc'][0].device
                elif 'backbone_fpn' in backbone_out and backbone_out['backbone_fpn']:
                    backbone_device = backbone_out['backbone_fpn'][0].device
                elif 'vision_features' in backbone_out:
                    backbone_device = backbone_out['vision_features'].device

            # Fix device mismatch: move all backbone_out tensors to correct device
            if backbone_device != self.device:
                backbone_out = self._move_dict_to_device(backbone_out, self.device)
                backbone_device = self.device

            # Create empty geometric prompts (detection mode)
            find_input = FindStage(
                img_ids=torch.arange(B, device=backbone_device),
                text_ids=torch.zeros(B, dtype=torch.long, device=backbone_device),
                input_boxes=None,
                input_boxes_mask=None,
                input_boxes_label=None,
                input_points=None,
                input_points_mask=None,
                object_ids=None,
            )

            geometric_prompt = Prompt(
                box_embeddings=torch.zeros(0, B, 4, device=backbone_device),
                box_mask=torch.zeros(B, 0, device=backbone_device, dtype=torch.bool),
                box_labels=torch.zeros(0, B, device=backbone_device, dtype=torch.long),
                point_embeddings=torch.zeros(0, B, 2, device=backbone_device),
                point_mask=torch.zeros(B, 0, device=backbone_device, dtype=torch.bool),
                point_labels=torch.zeros(0, B, device=backbone_device, dtype=torch.long),
            )

            # Encode prompts
            prompt, prompt_mask, backbone_out = detector._encode_prompt(
                backbone_out, find_input, geometric_prompt
            )

            # Run encoder
            backbone_out, encoder_out, _ = detector._run_encoder(
                backbone_out, find_input, prompt, prompt_mask
            )

            # Run decoder
            out = {"encoder_hidden_states": encoder_out["encoder_hidden_states"]}
            out, hs = detector._run_decoder(
                memory=out["encoder_hidden_states"],
                pos_embed=encoder_out["pos_embed"],
                src_mask=encoder_out["padding_mask"],
                out=out,
                prompt=prompt,
                prompt_mask=prompt_mask,
                encoder_out=encoder_out,
            )

            pred_logits = out["pred_logits"]  # [B, num_queries, 1]
            pred_boxes = out["pred_boxes"]    # [B, num_queries, 4] normalized cxcywh

            # Ensure outputs are on correct device
            pred_logits = pred_logits.to(self.device)
            pred_boxes = pred_boxes.to(self.device)

            # Process each frame in batch
            for i in range(B):
                scores = torch.sigmoid(pred_logits[i].squeeze(-1))  # [num_queries]
                boxes = pred_boxes[i]  # [num_queries, 4]
                
                if debug:
                    all_raw_scores.append(scores.cpu())

                # Filter by confidence (ensure mask is on same device)
                mask = scores >= conf_threshold
                if mask.any():
                    filtered_boxes = boxes[mask].to(self.device)
                    filtered_scores = scores[mask].to(self.device)
                    results.append((filtered_boxes, filtered_scores))
                else:
                    results.append((
                        torch.empty(0, 4, device=self.device),
                        torch.empty(0, device=self.device)
                    ))

        if debug and all_raw_scores:
            all_scores = torch.cat(all_raw_scores)
            print(f"    [SAM3 Debug] Raw scores stats (before thresholding):")
            print(f"      num_queries_per_frame: {all_raw_scores[0].shape[0]}")
            print(f"      max: {all_scores.max().item():.4f}, min: {all_scores.min().item():.4f}")
            print(f"      mean: {all_scores.mean().item():.4f}, std: {all_scores.std().item():.4f}")
            print(f"      scores >= {conf_threshold}: {(all_scores >= conf_threshold).sum().item()}")
            # Show distribution of top scores
            top_scores = torch.sort(all_scores, descending=True)[0][:10]
            print(f"      top 10 scores: {[f'{s:.3f}' for s in top_scores.tolist()]}")

        return results


# =============================================================================
# YOLO Detector Wrapper
# =============================================================================
class YOLODetector:
    """Wrapper for YOLO model inference and training."""

    def __init__(self, model, device: str = "cuda", image_size: int = 896):
        self.model = model
        self.device = device
        self.image_size = image_size
        # Get the underlying PyTorch model for training
        self.torch_model = model.model if hasattr(model, 'model') else model

    def _predict_eval_mode(self, source, conf_threshold: float):
        """Run Ultralytics prediction with temporary eval-mode guard.

        IMPORTANT: Ultralytics' inference path silently sets requires_grad=False
        on every parameter (likely via AutoBackend). If we don't restore it,
        the next training forward returns tensors without grad_fn and backward
        becomes a no-op — the model never trains. So we snapshot requires_grad
        before the call and restore it on exit.
        """
        was_training = self.torch_model.training
        saved_requires_grad = [p.requires_grad for p in self.torch_model.parameters()]
        if was_training:
            self.torch_model.eval()
        try:
            return self.model(
                source,
                imgsz=self.image_size,
                conf=conf_threshold,
                iou=0.25,
                verbose=False,
            )
        finally:
            if was_training:
                self.torch_model.train()
            for p, rg in zip(self.torch_model.parameters(), saved_requires_grad):
                p.requires_grad = rg

    @torch.no_grad()
    def inference(
        self,
        frames: torch.Tensor,
        text_prompt: str = None,  # Unused for YOLO
        conf_threshold: float = 0.1,
        debug: bool = False,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Run YOLO inference on frames (tensor input)."""
        results = []
        T = frames.shape[0]

        # Process one frame at a time (YOLO handles batching internally)
        for i in range(T):
            frame = frames[i].cpu().numpy()  # [3, H, W]
            frame = np.transpose(frame, (1, 2, 0))  # [H, W, 3]
            frame = (frame * 255).astype(np.uint8)

            # Ultralytics treats raw numpy input as OpenCV-style BGR and flips
            # it to RGB internally; our frames are already RGB (PIL-loaded), so
            # hand it BGR to make the internal flip a round-trip. No-op on
            # grayscale sonar, matters on color domains (e.g. AnimalTrack).
            frame_bgr = np.ascontiguousarray(frame[..., ::-1])

            # Run YOLO inference
            yolo_results = self._predict_eval_mode(frame_bgr, conf_threshold)

            if len(yolo_results) > 0 and len(yolo_results[0].boxes) > 0:
                boxes_xyxy = yolo_results[0].boxes.xyxy.cpu()
                scores = yolo_results[0].boxes.conf.cpu()

                # Convert xyxy to cxcywh (normalized)
                H, W = frame.shape[:2]
                boxes_cxcywh = torch.zeros_like(boxes_xyxy)
                boxes_cxcywh[:, 0] = (boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) / 2 / W
                boxes_cxcywh[:, 1] = (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) / 2 / H
                boxes_cxcywh[:, 2] = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) / W
                boxes_cxcywh[:, 3] = (boxes_xyxy[:, 3] - boxes_xyxy[:, 1]) / H

                if debug and i == 0:
                    print(f"    [YOLO Debug] Frame {i}: {len(boxes_cxcywh)} detections")
                    print(f"      scores: [{scores.min():.3f}, {scores.max():.3f}]")

                results.append((boxes_cxcywh, scores))
            else:
                results.append((torch.zeros((0, 4)), torch.zeros((0,))))

        return results

    def forward_train(
        self,
        frames: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run YOLO forward pass in training mode (with gradients).

        Returns:
            pred_logits: [B, num_preds, 1] - confidence logits
            pred_boxes: [B, num_preds, 4] - normalized cxcywh boxes
        """
        B, C, H, W = frames.shape
        self.torch_model.train()

        # Get actual device from model parameters (handles DDP case)
        model_device = next(self.torch_model.parameters()).device

        # Forward pass - ensure frames are on correct device
        outputs = self.torch_model(frames.to(model_device))

        # YOLO training mode returns dict with 'boxes', 'scores', 'feats'.
        if isinstance(outputs, dict):
            raw_scores = outputs['scores']  # [B, nc, num_preds]

            # Decode boxes WITH gradient using the Detect head's own decoder.
            # Previously this re-ran the model in eval()+no_grad() to get
            # decoded xyxy boxes, which killed the gradient and made bbox/giou
            # losses no-ops. Using `_get_decode_boxes` on the train-mode
            # dict gives bit-identical xyxy results (verified against
            # eval-mode output, max |Δ| = 0) while preserving the gradient
            # path through cv2 (box head) + neck + backbone.
            inner_model = self.torch_model.module if hasattr(self.torch_model, 'module') else self.torch_model
            detect_layer = inner_model.model[-1]

            # NOTE: `_get_decode_boxes` (and `decode_bboxes` under the hood)
            # returns CXCYWH in PIXEL coords by default (xywh=True), not
            # XYXY. So we just permute and normalize — no xyxy↔cxcywh
            # conversion needed.
            if hasattr(detect_layer, '_get_decode_boxes'):
                decoded_cxcywh_pixels = detect_layer._get_decode_boxes(outputs)  # [B, 4, num_preds]
                boxes = decoded_cxcywh_pixels.permute(0, 2, 1)  # [B, num_preds, 4] cxcywh, pixel
                # Normalize cxcywh to [0, 1]
                boxes_cxcywh = boxes.clone()
                boxes_cxcywh[..., 0] /= W
                boxes_cxcywh[..., 1] /= H
                boxes_cxcywh[..., 2] /= W
                boxes_cxcywh[..., 3] /= H
            else:
                # Older Ultralytics fallback: re-run eval mode under no_grad.
                # Eval output's first 4 channels are also cxcywh in pixel coords.
                was_training = self.torch_model.training
                self.torch_model.eval()
                with torch.no_grad():
                    eval_out = self.torch_model(frames.to(model_device))
                    eval_decoded = eval_out[0] if isinstance(eval_out, tuple) else eval_out
                    decoded_cxcywh_pixels = eval_decoded[:, :4, :]
                if was_training:
                    self.torch_model.train()
                boxes = decoded_cxcywh_pixels.permute(0, 2, 1)
                boxes_cxcywh = boxes.clone()
                boxes_cxcywh[..., 0] /= W
                boxes_cxcywh[..., 1] /= H
                boxes_cxcywh[..., 2] /= W
                boxes_cxcywh[..., 3] /= H

            # Logits (pre-sigmoid). Take max across classes for single-class.
            logits = raw_scores.permute(0, 2, 1)  # [B, num_preds, nc]
            if logits.shape[2] > 1:
                logits = logits.max(dim=2, keepdim=True)[0]  # [B, num_preds, 1]

            return logits, boxes_cxcywh
        else:
            # Train-mode forward must yield the dict format; eval-style decoded
            # output is cxcywh + post-sigmoid and cannot serve as training
            # logits/boxes (the old fallback here treated cxcywh as xyxy and
            # sigmoid scores as logits).
            raise RuntimeError(
                f"YOLO train-mode forward returned {type(outputs).__name__}; "
                "expected dict with 'boxes'/'scores'/'feats' (ultralytics >= 8.4)."
            )


# =============================================================================
# Deformable DETR Detector (DDT architecture)
# =============================================================================
# ImageNet normalization constants shared by preprocessing helpers
_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class DeformableDETRDetector:
    """Wrapper for Deformable DETR (DDT architecture) inference and training.

    Uses the same ResNet + multi-scale deformable attention architecture as DDT,
    MIC, SIGMA, Adaptive Teacher and other domain-adaptive baselines, enabling
    fair comparison under identical backbone capacity.
    """

    # Deformable DETR standard input sizing
    TARGET_SHORT_EDGE = 800
    MAX_LONG_EDGE = 1332

    def __init__(
        self,
        model,
        device: str = "cuda",
        num_classes: int = 2,
        target_short_edge: Optional[int] = None,
        max_long_edge: Optional[int] = None,
    ):
        self.model = model
        self.device = device
        self.num_classes = num_classes
        if target_short_edge is not None:
            self.TARGET_SHORT_EDGE = target_short_edge
        if max_long_edge is not None:
            self.MAX_LONG_EDGE = max_long_edge

    def _preprocess_frame(self, frame_tensor: torch.Tensor):
        """Resize and normalize a single [3, H, W] frame for Deformable DETR.

        Returns (img_batch [1,3,H',W'], mask [1,H',W'], (orig_h, orig_w)).
        """
        _, h, w = frame_tensor.shape
        scale = self.TARGET_SHORT_EDGE / min(h, w)
        if max(h, w) * scale > self.MAX_LONG_EDGE:
            scale = self.MAX_LONG_EDGE / max(h, w)
        new_h, new_w = int(h * scale + 0.5), int(w * scale + 0.5)

        img = F.interpolate(
            frame_tensor.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False
        ).squeeze(0)  # [3, new_h, new_w]
        img = (img - _IMAGENET_MEAN.to(img.device)) / _IMAGENET_STD.to(img.device)
        mask = torch.zeros(1, new_h, new_w, dtype=torch.bool, device=img.device)
        return img.unsqueeze(0), mask, (h, w)

    def _preprocess_batch(self, frames: torch.Tensor):
        """Resize, normalize and zero-pad a [B, 3, H, W] batch.

        All frames are resized to the same target dimensions (determined by the
        first frame) so they can be stacked into a single padded tensor.

        Returns (imgs [B,3,H',W'], masks [B,H',W']).
        """
        B, _, h, w = frames.shape
        scale = self.TARGET_SHORT_EDGE / min(h, w)
        if max(h, w) * scale > self.MAX_LONG_EDGE:
            scale = self.MAX_LONG_EDGE / max(h, w)
        new_h, new_w = int(h * scale + 0.5), int(w * scale + 0.5)

        imgs = F.interpolate(frames, size=(new_h, new_w), mode="bilinear", align_corners=False)
        mean = _IMAGENET_MEAN.to(imgs.device)
        std = _IMAGENET_STD.to(imgs.device)
        imgs = (imgs - mean) / std
        masks = torch.zeros(B, new_h, new_w, dtype=torch.bool, device=imgs.device)
        return imgs, masks

    @torch.no_grad()
    def inference(
        self,
        frames: torch.Tensor,
        text_prompt: str = None,
        conf_threshold: float = 0.3,
        debug: bool = False,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Run Deformable DETR inference on a [T, 3, H, W] clip tensor.

        Frames can reside on CPU; each is moved to device individually to save memory.
        """
        self.model.eval()
        results = []
        T = frames.shape[0]

        for i in range(T):
            img, mask, (orig_h, orig_w) = self._preprocess_frame(frames[i].to(self.device))
            out = self.model(img, mask)
            pred_logits = out["logit_all"][-1]   # [1, num_queries, num_classes]
            pred_boxes = out["boxes_all"][-1]     # [1, num_queries, 4] normalized cxcywh

            prob = pred_logits.sigmoid()
            scores, _ = prob[0].max(dim=-1)       # [num_queries]
            boxes_cxcywh = pred_boxes[0]          # [num_queries, 4]

            keep = scores >= conf_threshold
            if keep.any():
                results.append((boxes_cxcywh[keep], scores[keep]))
            else:
                results.append((
                    torch.empty(0, 4, device=self.device),
                    torch.empty(0, device=self.device),
                ))

            if debug and i == 0:
                print(f"    [DDETR Debug] Frame {i}: {keep.sum().item()} detections "
                      f"(thresh={conf_threshold})")
                if scores.numel() > 0:
                    print(f"      scores: [{scores.min():.3f}, {scores.max():.3f}], "
                          f"mean={scores.mean():.3f}")

        return results

    def forward_train(
        self,
        frames: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable forward pass returning (pred_logits, pred_boxes).

        Returns:
            pred_logits: [B, num_queries, 1] — max-class logit per query
            pred_boxes:  [B, num_queries, 4] — normalized cxcywh
        """
        self.model.train()
        model_device = next(self.model.parameters()).device

        imgs, masks = self._preprocess_batch(frames.to(model_device))
        out = self.model(imgs, masks)

        logits = out["logit_all"][-1]    # [B, num_queries, num_classes]
        boxes = out["boxes_all"][-1]     # [B, num_queries, 4] cxcywh normalized

        # Collapse multi-class logits to single objectness score per query
        logits = logits.max(dim=-1, keepdim=True)[0]  # [B, num_queries, 1]

        return logits, boxes


# =============================================================================
# Track-Aware Loss
# =============================================================================
def compute_track_aware_loss(
    pred_logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    track_boxes: torch.Tensor,
    device: torch.device,
    untracked_boxes: Optional[torch.Tensor] = None,
    untracked_penalty_weight: float = 0.5,
    background_loss_weight: float = 0.3,
    loss_weights: Optional[Dict[str, float]] = None,
    drop_loss_prob: float = 0.0,
    count_error: int = 0,
    adaptive_bg_scale: float = 0.5,
    disable_magnitude_rescaling: bool = False,
    soft_labels: Optional[torch.Tensor] = None,
    return_matched_mask: bool = False,
    ignore_boxes: Optional[torch.Tensor] = None,
    ignore_iou: float = 0.5,
):
    """Compute track-aware loss for a single frame.

    Returns ``(total, loss_dict, matched_track_confidences)``, or the same tuple
    with a 4th element ``matched_pred_mask`` when ``return_matched_mask=True``.
    The flag exists rather than an unconditional 4-tuple because external
    callers (sota_baselines/roychowdhury/*) unpack the 3-tuple form.

    Args:
        count_error: n_tracks - target_count. When positive (overcounting),
            background loss is strengthened to suppress false positives.
        return_matched_mask: also return the boolean [num_queries] mask of
            queries already matched to a track. Consumed by
            compute_trajectory_proposal_loss so it only supervises the
            queries the track loss left unclaimed.
        soft_labels: OPTIONAL [n_track_boxes] tensor of per-target classification
            targets y~_i in [0, 1], aligned with `track_boxes` row-for-row.
            When None (the DEFAULT, and what every TRACE run uses) the matched
            positive CE target is the constant 1.0 exactly as before, so the
            returned tensors are bit-for-bit identical to the pre-existing
            behaviour.  When provided, the matched positive CE target becomes
            soft_labels[track_idx].

            This is RoyChowdhury et al. (2019) Eq. 4/5 on our detection
            head: y~_i = lambda * s_i + (1 - lambda) * y_i, with s_i = d_i for
            boxes originating from the detector and s_i = theta (or 1.0 in the
            hyper-parameter-free "HP-cons" variant) for tracker-only boxes.
            Only the *target value* changes; the loss code path is shared with
            TRACE so the baseline comparison isolates how track information
            becomes supervision.
        adaptive_bg_scale: How much to increase background loss per unit of
            overcounting. E.g., 0.5 means +50% background weight per extra track.
        disable_magnitude_rescaling: When True, scaled_{untracked,background} =
            loss * weight (plain multiplication, no rescaling against track_loss
            magnitude). The default rescaling pegs each suppression term to
            ~track_loss * weight regardless of how small the raw bg/untracked
            losses are, which is way too aggressive when fine-tuning a calibrated
            detector — it makes hundreds of unmatched-pred gradients overwhelm
            the few matched-pred CE gradients and the model collapses to zero
            confidence everywhere. Disabling rescaling restores the natural
            magnitudes (bg ≈ 0.05–0.2 raw, untracked ≈ 1–100 raw before weighting).
    """
    if loss_weights is None:
        loss_weights = {"loss_ce": 20.0, "loss_bbox": 5.0, "loss_giou": 2.0}

    num_queries = pred_logits.shape[0]
    pred_probs = pred_logits.sigmoid().squeeze(-1)

    if soft_labels is not None:
        if soft_labels.shape[0] != track_boxes.shape[0]:
            raise ValueError(
                "soft_labels must be aligned with track_boxes row-for-row: got "
                f"{tuple(soft_labels.shape)} vs {tuple(track_boxes.shape)}"
            )
        soft_labels = soft_labels.to(device=device, dtype=pred_logits.dtype).detach()

    matched_track_confidences = []
    # Drop loss stats (will be updated if background loss is computed)
    n_dropped = 0
    n_kept = 0

    if track_boxes.numel() == 0:
        loss_bbox = torch.tensor(0.0, device=device)
        loss_giou = torch.tensor(0.0, device=device)
        loss_untracked = torch.tensor(0.0, device=device)
        # Interior-hole ignore (TRACE-U P2): on a frame with no pseudo box, still
        # spare queries that land on an interior-gap box of an existing track.
        _bg_probs = pred_probs
        if ignore_boxes is not None and ignore_boxes.shape[0] > 0:
            _ig = generalized_box_iou(box_cxcywh_to_xyxy(pred_boxes),
                                      box_cxcywh_to_xyxy(ignore_boxes))
            _keep = _ig.max(dim=1).values < ignore_iou
            if _keep.any():
                _bg_probs = pred_probs[_keep]
        loss_ce = _bg_probs.mean()
        loss_background = _bg_probs.mean() * 0.1
        n_kept = _bg_probs.shape[0]  # queries contributing to background
        # No Hungarian matching happens on empty frames, so nothing is claimed.
        # Must still be defined: the return path below reads it unconditionally.
        matched_pred_mask = torch.zeros(num_queries, device=device, dtype=torch.bool)
    else:
        # Matching (Hungarian): only needs values, no gradient.
        with torch.no_grad():
            pred_boxes_xyxy_match = box_cxcywh_to_xyxy(pred_boxes)
            track_boxes_xyxy_match = box_cxcywh_to_xyxy(track_boxes)

            iou_matrix_match = generalized_box_iou(pred_boxes_xyxy_match, track_boxes_xyxy_match)
            cost_matrix = -iou_matrix_match
            cost_class = -pred_probs.unsqueeze(1).expand(-1, track_boxes.shape[0])
            cost_matrix = cost_matrix + cost_class * 0.5

            cost_np = cost_matrix.cpu().numpy()
            pred_indices, track_indices = linear_sum_assignment(cost_np)

        # GIoU LOSS: rebuild iou outside no_grad so it actually carries
        # gradient back to pred_boxes → cv2 → backbone. Previously this
        # was computed inside no_grad, so the giou term in the loss was a
        # logging-only value (no gradient → didn't train the model).
        # Also: clamp to [-1, 1] to guard against numerical artifacts
        # (e.g., area=0 in `generalized_box_iou` when both boxes are
        # zero-area at the same point) that occasionally produce values
        # outside the mathematical range.
        pred_boxes_xyxy = box_cxcywh_to_xyxy(pred_boxes)
        track_boxes_xyxy = box_cxcywh_to_xyxy(track_boxes)
        iou_matrix = generalized_box_iou(pred_boxes_xyxy, track_boxes_xyxy)

        loss_ce = torch.tensor(0.0, device=device)
        loss_bbox = torch.tensor(0.0, device=device)
        loss_giou = torch.tensor(0.0, device=device)

        matched_pred_mask = torch.zeros(num_queries, device=device, dtype=torch.bool)

        for pred_idx, track_idx in zip(pred_indices, track_indices):
            matched_pred_mask[pred_idx] = True

            # RoyChowdhury Eq. 4/5 hook: the positive CE target is 1.0 unless a
            # per-target soft label y~_i was supplied (see docstring).
            if soft_labels is None:
                ce_target = torch.ones(1, device=device)
            else:
                ce_target = soft_labels[track_idx].reshape(1)
            loss_ce = loss_ce + F.binary_cross_entropy_with_logits(
                pred_logits[pred_idx:pred_idx+1].squeeze(-1),
                ce_target
            )
            loss_bbox = loss_bbox + F.l1_loss(pred_boxes[pred_idx], track_boxes[track_idx])

            iou_val = iou_matrix[pred_idx, track_idx].clamp(min=-1.0, max=1.0)
            loss_giou = loss_giou + (1 - iou_val)

            confidence = pred_probs[pred_idx]
            matched_track_confidences.append((track_idx, confidence))

        num_matched = len(pred_indices)
        if num_matched > 0:
            loss_ce = loss_ce / num_matched
            loss_bbox = loss_bbox / num_matched
            loss_giou = loss_giou / num_matched

        # Untracked boxes suppression
        loss_untracked = torch.tensor(0.0, device=device)
        if untracked_boxes is not None and untracked_boxes.numel() > 0:
            untracked_boxes_xyxy = box_cxcywh_to_xyxy(untracked_boxes)

            for ut_idx in range(untracked_boxes.shape[0]):
                ut_box = untracked_boxes_xyxy[ut_idx:ut_idx+1]
                ious = generalized_box_iou(pred_boxes_xyxy, ut_box).squeeze(-1)

                for pred_idx in range(num_queries):
                    if ious[pred_idx] > 0.3:
                        loss_untracked = loss_untracked + pred_probs[pred_idx] * ious[pred_idx]

            if untracked_boxes.shape[0] > 0:
                loss_untracked = loss_untracked / untracked_boxes.shape[0]

        # Background loss
        unmatched_mask = ~matched_pred_mask
        # Interior-hole ignore (TRACE-U P2): unmatched queries that land on an
        # interpolated interior-gap box of an existing track are NOT background
        # -- the object is there, the tracker just missed that frame. Exclude
        # them from the background penalty (no positive gradient added), so we
        # stop supervising the detector to suppress objects its own tracker
        # knows are present. Default (ignore_boxes None) is bit-identical.
        n_ignored = 0
        if ignore_boxes is not None and ignore_boxes.shape[0] > 0 and unmatched_mask.any():
            ig_xyxy = box_cxcywh_to_xyxy(ignore_boxes)
            pred_xyxy_ig = box_cxcywh_to_xyxy(pred_boxes)
            iou_ig = generalized_box_iou(pred_xyxy_ig, ig_xyxy)  # [Q, n_ignore]
            on_hole = (iou_ig.max(dim=1).values >= ignore_iou)     # [Q]
            drop = unmatched_mask & on_hole
            n_ignored = int(drop.sum().item())
            unmatched_mask = unmatched_mask & ~on_hole
        n_unmatched_total = unmatched_mask.sum().item()
        n_dropped = 0
        n_kept = n_unmatched_total
        if unmatched_mask.any():
            unmatched_probs = pred_probs[unmatched_mask]

            if drop_loss_prob > 0 and drop_loss_prob < 1.0:
                keep_mask = torch.rand(unmatched_probs.shape[0], device=device) > drop_loss_prob
                n_dropped = (~keep_mask).sum().item()
                n_kept = keep_mask.sum().item()
                if keep_mask.any():
                    loss_background = unmatched_probs[keep_mask].mean()
                else:
                    loss_background = torch.tensor(0.0, device=device)
            else:
                loss_background = unmatched_probs.mean()
        else:
            loss_background = torch.tensor(0.0, device=device)

    # Combine losses
    track_loss = (
        loss_weights.get("loss_ce", 20.0) * loss_ce
        + loss_weights.get("loss_bbox", 5.0) * loss_bbox
        + loss_weights.get("loss_giou", 2.0) * loss_giou
    )

    # Scale untracked and background losses
    track_loss_magnitude = track_loss.detach().clamp(min=0.1)

    if disable_magnitude_rescaling:
        # Plain weighted contribution. Use the raw loss magnitudes (bg loss is
        # mean(unmatched_probs) ~ 0.05–0.2, untracked loss is mean of pred*iou
        # ~ 1–100 over many untracked boxes). With small weights this is much
        # gentler than the rescaled path and lets CE actually win.
        scaled_untracked = loss_untracked * untracked_penalty_weight
    elif loss_untracked.abs() > 1e-8:
        untracked_magnitude = loss_untracked.detach().clamp(min=1e-8)
        untracked_scale = (track_loss_magnitude / untracked_magnitude).clamp(min=0.01, max=100.0)
        scaled_untracked = loss_untracked * untracked_scale * untracked_penalty_weight
    else:
        scaled_untracked = loss_untracked * untracked_penalty_weight

    # Adaptive background loss: strengthen when overcounting
    effective_bg_weight = background_loss_weight
    if count_error > 0:
        # Increase background weight proportionally to overcounting
        # E.g., if count_error=2 and adaptive_bg_scale=0.5, multiply by 1 + 2*0.5 = 2.0
        effective_bg_weight = background_loss_weight * (1.0 + count_error * adaptive_bg_scale)

    if disable_magnitude_rescaling:
        scaled_background = loss_background * effective_bg_weight
    elif loss_background.abs() > 1e-8:
        background_magnitude = loss_background.detach().clamp(min=1e-8)
        background_scale = (track_loss_magnitude / background_magnitude).clamp(min=0.01, max=100.0)
        scaled_background = loss_background * background_scale * effective_bg_weight
    else:
        scaled_background = loss_background * effective_bg_weight

    total = track_loss + scaled_untracked + scaled_background

    loss_dict = {
        "ce": loss_ce,
        "bbox": loss_bbox,
        "giou": loss_giou,
        "untracked": loss_untracked,
        "background": loss_background,
        "bg_dropped": n_dropped,
        "bg_kept": n_kept,
        "effective_bg_weight": effective_bg_weight,
        "count_error": count_error,
    }
    if return_matched_mask:
        return total, loss_dict, matched_track_confidences, matched_pred_mask
    return total, loss_dict, matched_track_confidences


def compute_trajectory_proposal_loss(
    pred_logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    proposal_boxes: torch.Tensor,
    proposal_confidences: torch.Tensor,
    matched_pred_mask: torch.Tensor,
    device: torch.device,
    loss_weights: Optional[Dict[str, float]] = None,
    iou_threshold: float = 0.1,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute trajectory proposal loss for a single frame.

    Applies soft positive supervision to unmatched student queries that overlap
    with trajectory proposals from the teacher's tracker. Only acts on queries
    NOT already matched by the primary track loss.

    Args:
        pred_logits: Student query logits [num_queries, 1]
        pred_boxes: Student predicted boxes [num_queries, 4] in cxcywh
        proposal_boxes: Trajectory proposal boxes [num_proposals, 4] in cxcywh
        proposal_confidences: Soft target for each proposal [num_proposals]
        matched_pred_mask: Boolean mask [num_queries] — True for queries already
            matched by the primary track loss (these are excluded)
        device: Torch device
        loss_weights: Optional weight overrides for ce/bbox/giou components
        iou_threshold: Minimum IoU between a query and proposal to apply loss

    Returns:
        (total_loss, components_dict) where components_dict has diagnostic info
    """
    if loss_weights is None:
        loss_weights = {"loss_ce": 20.0, "loss_bbox": 5.0, "loss_giou": 2.0}

    components = {
        "n_proposals": 0,
        "n_matched": 0,
        "mean_iou": 0.0,
        "mean_target_conf": 0.0,
    }

    if proposal_boxes.numel() == 0:
        return torch.tensor(0.0, device=device, requires_grad=True), components

    components["n_proposals"] = proposal_boxes.shape[0]

    # Only consider unmatched queries
    unmatched_mask = ~matched_pred_mask
    if not unmatched_mask.any():
        return torch.tensor(0.0, device=device, requires_grad=True), components

    unmatched_logits = pred_logits[unmatched_mask]
    unmatched_boxes = pred_boxes[unmatched_mask]

    # Compute IoU between unmatched queries and proposals
    unmatched_boxes_xyxy = box_cxcywh_to_xyxy(unmatched_boxes)
    proposal_boxes_xyxy = box_cxcywh_to_xyxy(proposal_boxes)
    iou_matrix = generalized_box_iou(unmatched_boxes_xyxy, proposal_boxes_xyxy)

    loss_ce = torch.tensor(0.0, device=device)
    loss_bbox = torch.tensor(0.0, device=device)
    loss_giou = torch.tensor(0.0, device=device)
    n_matched = 0
    total_iou = 0.0
    total_target_conf = 0.0

    # For each proposal, find the best overlapping unmatched query
    matched_unmatched_indices = set()
    for prop_idx in range(proposal_boxes.shape[0]):
        ious = iou_matrix[:, prop_idx]
        best_local_idx = ious.argmax().item()
        best_iou = ious[best_local_idx]

        if best_iou < iou_threshold:
            continue
        if best_local_idx in matched_unmatched_indices:
            continue
        matched_unmatched_indices.add(best_local_idx)

        target_conf = proposal_confidences[prop_idx]
        n_matched += 1
        total_iou += best_iou.item()
        total_target_conf += target_conf.item()

        # Soft CE: push query toward target_conf (not 1.0)
        loss_ce = loss_ce + F.binary_cross_entropy_with_logits(
            unmatched_logits[best_local_idx:best_local_idx+1].squeeze(-1),
            target_conf.unsqueeze(0),
        ) * target_conf

        # Box regression weighted by proposal confidence
        loss_bbox = loss_bbox + F.l1_loss(
            unmatched_boxes[best_local_idx], proposal_boxes[prop_idx]
        ) * target_conf

        loss_giou = loss_giou + (1 - best_iou) * target_conf

    if n_matched > 0:
        loss_ce = loss_ce / n_matched
        loss_bbox = loss_bbox / n_matched
        loss_giou = loss_giou / n_matched

    total = (
        loss_weights.get("loss_ce", 20.0) * loss_ce
        + loss_weights.get("loss_bbox", 5.0) * loss_bbox
        + loss_weights.get("loss_giou", 2.0) * loss_giou
    )

    components["n_matched"] = n_matched
    components["mean_iou"] = total_iou / max(n_matched, 1)
    components["mean_target_conf"] = total_target_conf / max(n_matched, 1)

    return total, components


def compute_clip_count_loss(
    track_confidences: Dict[int, List[torch.Tensor]],
    target_count: int,
    n_tracks: int,
    device: torch.device,
    count_penalty_weight: float = 1.0,
    overcounting_penalty_weight: float = 0.0,
    undercounting_penalty_weight: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute clip-level count loss with integrated penalty/reward.

    Combines five components:
    1. Soft count loss: smooth_l1_loss between soft count and target
    2. Count penalty: direct penalty proportional to |n_tracks - target_count|
    3. Direction loss: pushes confidence up/down based on count error
    4. Overcounting penalty: hard quadratic penalty max(0, n_tracks - target)^2
    5. Undercounting penalty: hard quadratic penalty max(0, target - n_tracks)^2

    Args:
        track_confidences: Dict mapping track_id -> list of confidence tensors
        target_count: Ground truth track count
        n_tracks: Current predicted track count
        device: Torch device
        count_penalty_weight: Weight for the count penalty term (default 1.0)
        overcounting_penalty_weight: Weight for hard quadratic overcounting penalty (default 0.0)
        undercounting_penalty_weight: Weight for hard quadratic undercounting penalty (default 0.0)
    """
    target_t = torch.tensor(float(target_count), device=device)
    count_diff = abs(n_tracks - target_count)

    if not track_confidences:
        # No tracks detected - soft_count is 0
        soft_count = torch.tensor(0.0, device=device, requires_grad=True)
        soft_loss = F.smooth_l1_loss(soft_count, target_t)

        # Count penalty: penalize being far from target count
        # Use smooth_l1 on count difference for gradient-friendly penalty
        count_penalty = F.smooth_l1_loss(
            torch.tensor(float(n_tracks), device=device),
            target_t
        )

        total_count_loss = soft_loss + count_penalty_weight * count_penalty

        # Return components dict for consistency with main path
        components = {
            'soft_loss': soft_loss.item(),
            'count_penalty': count_penalty.item() * count_penalty_weight,
            'direction_loss': 0.0,
            'overcounting': 0.0,
            'undercounting': 0.0,
            'soft_count': 0.0,
            'target_count': target_count,
            'n_tracks': n_tracks,
        }

        return total_count_loss, components

    # Compute soft count with gradient flow preserved
    # For each track, use max confidence as contribution to soft count
    soft_count = torch.tensor(0.0, device=device)
    all_max_confs = []

    for track_id, confs in track_confidences.items():
        if confs:
            # Stack confidences and take max - preserves gradients
            conf_tensors = []
            for c in confs:
                if isinstance(c, torch.Tensor):
                    conf_tensors.append(c.view(1))
                else:
                    conf_tensors.append(torch.tensor([c], device=device))

            if conf_tensors:
                stacked = torch.cat(conf_tensors)
                max_conf = stacked.max()
                soft_count = soft_count + max_conf
                all_max_confs.append(max_conf)

    # 1. Soft count loss
    soft_loss = F.smooth_l1_loss(soft_count, target_t)

    # 2. Count penalty: direct penalty for wrong track count
    # This provides a strong signal when n_tracks != target_count
    # Scale by mean confidence to make it differentiable
    if all_max_confs:
        mean_conf = torch.stack(all_max_confs).mean()
        # Penalty increases with count error, scaled by confidence
        if n_tracks > target_count:
            # Too many tracks: penalty proportional to excess * mean_conf
            # Higher confidence = higher penalty (should reduce confidence)
            count_penalty = mean_conf * count_diff
        elif n_tracks < target_count:
            # Too few tracks: penalty proportional to deficit * (1 - mean_conf)
            # Lower confidence = higher penalty (should increase confidence)
            count_penalty = (1 - mean_conf) * count_diff
        else:
            # Correct count: small reward for high confidence
            count_penalty = torch.tensor(0.0, device=device)
    else:
        count_penalty = torch.tensor(float(count_diff), device=device)

    # 3. Direction loss: additional push toward correct count
    if all_max_confs and count_diff > 0:
        if n_tracks > target_count:
            # Too many tracks: penalize high confidence
            direction_loss = 0.5 * mean_conf * min(count_diff, 5)
        else:
            # Too few tracks: penalize low confidence
            direction_loss = 0.5 * (1 - mean_conf) * min(count_diff, 5)
    else:
        direction_loss = torch.tensor(0.0, device=device)

    # 4. Hard overcounting penalty: quadratic penalty independent of confidence
    # This directly discourages producing excess tracks regardless of their confidence
    overcounting_amount = max(0, n_tracks - target_count)
    overcounting_penalty = overcounting_penalty_weight * (overcounting_amount ** 2)

    # 5. Hard undercounting penalty: quadratic penalty independent of confidence
    # This directly discourages missing tracks regardless of confidence
    undercounting_amount = max(0, target_count - n_tracks)
    undercounting_penalty = undercounting_penalty_weight * (undercounting_amount ** 2)

    # Combined loss: soft count + penalty + direction + overcounting + undercounting
    total_count_loss = (
        soft_loss
        + count_penalty_weight * count_penalty
        + direction_loss
        + overcounting_penalty
        + undercounting_penalty
    )

    # Return both total and component breakdown
    components = {
        'soft_loss': soft_loss.item() if isinstance(soft_loss, torch.Tensor) else soft_loss,
        'count_penalty': (count_penalty.item() if isinstance(count_penalty, torch.Tensor) else count_penalty) * count_penalty_weight,
        'direction_loss': direction_loss.item() if isinstance(direction_loss, torch.Tensor) else direction_loss,
        'overcounting': overcounting_penalty,
        'undercounting': undercounting_penalty,
        'soft_count': soft_count.item() if isinstance(soft_count, torch.Tensor) else soft_count,
        'target_count': target_count,
        'n_tracks': n_tracks,
    }

    return total_count_loss, components


def compute_fn_recovery_loss(
    all_logits: torch.Tensor,
    n_tracks: int,
    target_count: int,
    topk_used: int,
    recovery_margin: int = 5,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute false negative recovery loss to encourage borderline queries.

    When undercounting (n_tracks < target_count), this loss identifies queries
    ranked just below the top-K (the "borderline" candidates) and encourages
    them to increase their confidence. This provides gradient signal to recover
    false negatives that were filtered out by the confidence threshold.

    The key insight: during filtering, we only keep top-K queries. If a true
    object has a query with score ranked at K+1, it's invisible to the track
    loss. This FN recovery loss explicitly targets those borderline queries.

    Args:
        all_logits: All query logits for this frame [num_queries, 1] or [num_queries]
        n_tracks: Current number of predicted tracks
        target_count: Ground truth track count
        topk_used: Number of top-K queries used for track loss
        recovery_margin: How many additional queries beyond top-K to consider
            as potential false negatives (default: 5)
        temperature: Temperature for softmax over borderline candidates.
            Lower = more focus on highest borderline candidate (default: 1.0)

    Returns:
        loss: Scalar loss tensor (0 if not undercounting)
        components: Dict with diagnostic info
    """
    device = all_logits.device
    all_logits = all_logits.view(-1)  # Flatten to [num_queries]
    num_queries = all_logits.shape[0]

    deficit = target_count - n_tracks

    components = {
        'deficit': deficit,
        'n_borderline': 0,
        'borderline_mean_conf': 0.0,
        'borderline_max_conf': 0.0,
        'recovery_loss': 0.0,
    }

    # Only apply when undercounting
    if deficit <= 0:
        return torch.tensor(0.0, device=device, requires_grad=True), components

    # Sort queries by confidence (descending)
    sorted_logits, sorted_indices = all_logits.sort(descending=True)

    # Identify borderline queries: those ranked just below top-K
    # These are candidates that *almost* made the cut
    borderline_start = topk_used
    borderline_end = min(topk_used + recovery_margin + deficit, num_queries)

    if borderline_start >= borderline_end:
        return torch.tensor(0.0, device=device, requires_grad=True), components

    # Extract borderline logits
    borderline_logits = sorted_logits[borderline_start:borderline_end]
    borderline_probs = torch.sigmoid(borderline_logits)

    n_borderline = borderline_end - borderline_start
    components['n_borderline'] = n_borderline
    components['borderline_mean_conf'] = borderline_probs.mean().item()
    components['borderline_max_conf'] = borderline_probs.max().item()

    # Loss: encourage borderline queries to increase confidence
    # We want these probs to be high (close to 1), so minimize (1 - prob)
    # Weight by how much we need them (deficit-aware)

    # Option 1: Simple mean loss - push all borderline queries up
    # recovery_loss = (1.0 - borderline_probs).mean()

    # Option 2: Weighted by rank - focus more on highest borderline candidates
    # These are most likely to be true positives
    weights = torch.softmax(borderline_logits / temperature, dim=0)
    weighted_target = (weights * borderline_probs).sum()  # Weighted average confidence
    # We want this weighted average to be high
    recovery_loss = 1.0 - weighted_target

    # Scale by deficit - more aggressive recovery when further from target
    deficit_scale = min(deficit, 5) / 5.0  # Cap at 5 to avoid instability
    recovery_loss = recovery_loss * (0.5 + 0.5 * deficit_scale)

    components['recovery_loss'] = recovery_loss.item()

    return recovery_loss, components


def compute_temporal_iou_track_count(
    frame_detections: List[Tuple[torch.Tensor, torch.Tensor]],
    target_count: int,
    iou_threshold: float = 0.3,
    temperature: float = 5.0,
    min_track_length: int = 3,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute differentiable track count via soft temporal IoU associations.

    This approach chains soft IoU-based associations across frames to form
    "soft tracks". A detection contributes to the track count based on how
    persistently it appears across frames (measured by cumulative soft IoU).

    Key insight: Real tracks have high IoU consistency across frames.
    False positives tend to have low temporal consistency.

    Args:
        frame_detections: List of (boxes, scores) per frame
            boxes: [N, 4] in cxcywh format, normalized
            scores: [N] detection confidences
        target_count: Ground truth number of unique tracks
        iou_threshold: IoU threshold for soft association (default 0.3)
        temperature: Temperature for soft IoU (higher = sharper, default 5.0)
        min_track_length: NOT enforced by this estimator — accepted for CLI
            compatibility with --track-count-min-length only

    Returns:
        loss: Smooth L1 loss between soft track count and target
        components: Dict with diagnostic info
    """
    if not frame_detections or len(frame_detections) < 2:
        device = frame_detections[0][0].device if frame_detections else torch.device('cuda')
        soft_track_count = torch.tensor(0.0, device=device, requires_grad=True)
        target_t = torch.tensor(float(target_count), device=device)
        loss = F.smooth_l1_loss(soft_track_count, target_t)
        return loss, {
            'soft_track_count': 0.0, 'target_count': target_count,
            'n_frames': len(frame_detections), 'avg_dets_per_frame': 0.0,
        }

    device = frame_detections[0][0].device
    n_frames = len(frame_detections)

    # Track persistence scores for each detection in frame 0
    first_boxes, first_scores = frame_detections[0]
    if first_boxes.shape[0] == 0:
        soft_track_count = torch.tensor(0.0, device=device, requires_grad=True)
        target_t = torch.tensor(float(target_count), device=device)
        loss = F.smooth_l1_loss(soft_track_count, target_t)
        return loss, {
            'soft_track_count': 0.0, 'target_count': target_count,
            'n_frames': n_frames, 'avg_dets_per_frame': 0.0,
        }

    # persistence[i] = cumulative soft association strength for the chain
    # seeded by frame-0 detection i. The chain follows its best association
    # each step, so persistence/prev_boxes stay [N_0]-aligned for the whole
    # clip. (Tracks born after frame 0 are not counted by this estimator.)
    persistence = first_scores.clone()  # [N_0]
    prev_boxes = first_boxes  # [N_0, 4]

    total_dets = first_boxes.shape[0]

    # Chain associations across frames
    for t in range(1, n_frames):
        curr_boxes, curr_scores = frame_detections[t]
        if curr_boxes.shape[0] == 0:
            persistence = persistence * 0.9
            continue

        total_dets += curr_boxes.shape[0]

        # Convert cxcywh to xyxy for IoU computation
        def cxcywh_to_xyxy(boxes):
            cx, cy, w, h = boxes.unbind(-1)
            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2
            return torch.stack([x1, y1, x2, y2], dim=-1)

        prev_xyxy = cxcywh_to_xyxy(prev_boxes)
        curr_xyxy = cxcywh_to_xyxy(curr_boxes)

        # Compute IoU matrix [N_prev, N_curr]
        lt = torch.max(prev_xyxy[:, None, :2], curr_xyxy[None, :, :2])
        rb = torch.min(prev_xyxy[:, None, 2:], curr_xyxy[None, :, 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[:, :, 0] * wh[:, :, 1]

        area_prev = (prev_xyxy[:, 2] - prev_xyxy[:, 0]) * (prev_xyxy[:, 3] - prev_xyxy[:, 1])
        area_curr = (curr_xyxy[:, 2] - curr_xyxy[:, 0]) * (curr_xyxy[:, 3] - curr_xyxy[:, 1])
        union = area_prev[:, None] + area_curr[None, :] - inter
        iou = inter / (union + 1e-6)

        # Soft association: sigmoid((iou - threshold) * temperature)
        soft_assoc = torch.sigmoid((iou - iou_threshold) * temperature)
        soft_assoc = soft_assoc * curr_scores[None, :]

        # For each chain, follow its best-matching current detection. Indexing
        # curr_boxes by max_idx keeps the chain state [N_0]-aligned with
        # persistence (the old `prev_boxes = curr_boxes` swap desynchronized
        # them: shape crash when N_t != N_0, silent misalignment otherwise).
        max_assoc, max_idx = soft_assoc.max(dim=1)
        persistence = persistence * (0.5 + 0.5 * max_assoc)
        prev_boxes = curr_boxes[max_idx]

    # Soft track count. persistence is a product of n_frames-1 factors each in
    # (0, 1], so its raw value vanishes with clip length; the per-step
    # geometric mean is length-invariant (perfect chain ~0.98, noise ~0.5).
    n_steps = max(n_frames - 1, 1)
    track_probs = persistence.clamp(min=1e-6) ** (1.0 / n_steps)
    soft_track_count = torch.sigmoid((track_probs - 0.75) * 10.0).sum()

    target_t = torch.tensor(float(target_count), device=device)
    loss = F.smooth_l1_loss(soft_track_count, target_t)

    components = {
        'soft_track_count': soft_track_count.item(),
        'target_count': target_count,
        'n_frames': n_frames,
        'avg_dets_per_frame': total_dets / n_frames,
        'max_persistence': persistence.max().item() if persistence.numel() > 0 else 0.0,
        'mean_persistence': persistence.mean().item() if persistence.numel() > 0 else 0.0,
    }

    return loss, components


def compute_cluster_track_count(
    frame_detections: List[Tuple[torch.Tensor, torch.Tensor]],
    target_count: int,
    similarity_threshold: float = 0.5,
    temperature: float = 5.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute differentiable track count via soft clustering.

    This approach treats detections across all frames as points to cluster.
    Similar detections (high spatial proximity) are grouped into soft clusters.
    The number of distinct clusters approximates the track count.

    Args:
        frame_detections: List of (boxes, scores) per frame
            boxes: [N, 4] in cxcywh format, normalized
            scores: [N] detection confidences
        target_count: Ground truth number of unique tracks
        similarity_threshold: Spatial proximity threshold (default 0.5)
        temperature: Temperature for soft clustering (default 5.0)

    Returns:
        loss: Smooth L1 loss between soft cluster count and target
        components: Dict with diagnostic info
    """
    if not frame_detections:
        device = torch.device('cuda')
        soft_count = torch.tensor(0.0, device=device, requires_grad=True)
        target_t = torch.tensor(float(target_count), device=device)
        loss = F.smooth_l1_loss(soft_count, target_t)
        return loss, {'soft_cluster_count': 0.0, 'target_count': target_count}

    device = frame_detections[0][0].device

    # Collect all detection centers and scores
    all_centers = []
    all_scores = []
    for boxes, scores in frame_detections:
        if boxes.shape[0] > 0:
            centers = boxes[:, :2]  # cx, cy
            all_centers.append(centers)
            all_scores.append(scores)

    if not all_centers:
        soft_count = torch.tensor(0.0, device=device, requires_grad=True)
        target_t = torch.tensor(float(target_count), device=device)
        loss = F.smooth_l1_loss(soft_count, target_t)
        return loss, {'soft_cluster_count': 0.0, 'target_count': target_count}

    all_centers = torch.cat(all_centers, dim=0)
    all_scores = torch.cat(all_scores, dim=0)
    n_dets = all_centers.shape[0]

    if n_dets == 0:
        soft_count = torch.tensor(0.0, device=device, requires_grad=True)
        target_t = torch.tensor(float(target_count), device=device)
        loss = F.smooth_l1_loss(soft_count, target_t)
        return loss, {'soft_cluster_count': 0.0, 'target_count': target_count}

    # Compute pairwise distance matrix
    dist_matrix = torch.cdist(all_centers, all_centers, p=2)

    # Soft similarity: high similarity for nearby detections
    similarity = torch.exp(-dist_matrix / similarity_threshold)

    # NOTE: the suppression loop below deliberately uses the unweighted
    # similarity matrix; confidence enters through each detection's own score.

    # Soft NMS-like counting
    sorted_indices = torch.argsort(all_scores, descending=True)

    contribution = torch.zeros(n_dets, device=device)
    remaining_weight = torch.ones(n_dets, device=device)

    for idx in sorted_indices:
        contribution[idx] = remaining_weight[idx] * all_scores[idx]
        sim_to_idx = similarity[idx]
        suppression = torch.sigmoid((sim_to_idx - 0.3) * temperature)
        remaining_weight = remaining_weight * (1 - 0.8 * suppression)
        remaining_weight[idx] = 0

    soft_cluster_count = contribution.sum()

    target_t = torch.tensor(float(target_count), device=device)
    loss = F.smooth_l1_loss(soft_cluster_count, target_t)

    components = {
        'soft_cluster_count': soft_cluster_count.item(),
        'target_count': target_count,
        'n_total_dets': n_dets,
        'mean_similarity': similarity.mean().item(),
        'max_contribution': contribution.max().item() if contribution.numel() > 0 else 0.0,
    }

    return loss, components


def compute_straight_through_track_count(
    track_confidences: Dict[int, List[torch.Tensor]],
    n_tracks: int,
    target_count: int,
    device: torch.device,
    confidence_threshold: float = 0.5,
    temperature: float = 10.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute track count loss using straight-through estimator.

    This approach uses the HARD track count (from tracker) for the forward pass
    but provides a SOFT gradient via the straight-through trick:
        track_count = hard_count + (soft_count - soft_count.detach())

    This gives exact count in forward (matches tracker) while allowing
    gradients to flow through the soft count approximation.

    Args:
        track_confidences: Dict mapping track_id -> list of confidence tensors
        n_tracks: Hard track count from tracker
        target_count: Ground truth number of unique tracks
        device: Torch device
        confidence_threshold: Threshold for soft count (default 0.5)
        temperature: Temperature for soft thresholding (default 10.0)

    Returns:
        loss: Smooth L1 loss with straight-through gradient
        components: Dict with diagnostic info
    """
    target_t = torch.tensor(float(target_count), device=device)

    if not track_confidences:
        track_count = torch.tensor(float(n_tracks), device=device, requires_grad=True)
        loss = F.smooth_l1_loss(track_count, target_t)
        return loss, {
            'hard_count': n_tracks, 'soft_count': 0.0,
            'target_count': target_count, 'ste_count': n_tracks,
        }

    # Compute soft count: sum of soft-thresholded max confidences per track
    all_max_confs = []
    for track_id, confs in track_confidences.items():
        if confs:
            conf_tensors = []
            for c in confs:
                if isinstance(c, torch.Tensor):
                    conf_tensors.append(c.view(1))
                else:
                    conf_tensors.append(torch.tensor([c], device=device))

            if conf_tensors:
                stacked = torch.cat(conf_tensors)
                max_conf = stacked.max()
                all_max_confs.append(max_conf)

    if not all_max_confs:
        track_count = torch.tensor(float(n_tracks), device=device, requires_grad=True)
        loss = F.smooth_l1_loss(track_count, target_t)
        return loss, {
            'hard_count': n_tracks, 'soft_count': 0.0,
            'target_count': target_count, 'ste_count': n_tracks,
        }

    # Stack all max confidences
    max_confs = torch.stack(all_max_confs)

    # Soft count: sigmoid((conf - threshold) * temp) gives ~1 for conf > threshold
    soft_contributions = torch.sigmoid((max_confs - confidence_threshold) * temperature)
    soft_count = soft_contributions.sum()

    # Straight-through estimator:
    # Forward: use hard_count (exact tracker output)
    # Backward: gradients flow through soft_count
    hard_count_t = torch.tensor(float(n_tracks), device=device)
    ste_count = hard_count_t + (soft_count - soft_count.detach())

    loss = F.smooth_l1_loss(ste_count, target_t)

    components = {
        'hard_count': n_tracks,
        'soft_count': soft_count.item(),
        'target_count': target_count,
        'ste_count': ste_count.item(),
        'mean_max_conf': max_confs.mean().item(),
        'min_max_conf': max_confs.min().item(),
    }

    return loss, components


def get_tracker_params_for_epoch(
    epoch: int,
    warmup_epochs: int,
    transition_epochs: int,
    warmup_params: Dict[str, Any],
    strict_params: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Get interpolated tracker parameters based on epoch.

    During warmup: use warmup_params (lenient)
    During transition: linearly interpolate from warmup to strict
    After transition: use strict_params

    Args:
        epoch: Current epoch (1-indexed)
        warmup_epochs: Number of warmup epochs
        transition_epochs: Number of epochs to transition from warmup to strict
        warmup_params: Lenient tracker parameters
        strict_params: Strict tracker parameters

    Returns:
        Dictionary of tracker parameters for this epoch
    """
    if epoch <= warmup_epochs:
        # During warmup: use lenient params
        return warmup_params.copy()

    ts_epoch = epoch - warmup_epochs  # 1-indexed epoch within TS phase

    if ts_epoch > transition_epochs:
        # After transition: use strict params
        return strict_params.copy()

    # During transition: interpolate
    progress = (ts_epoch - 1) / max(transition_epochs - 1, 1)  # 0 to 1

    result = {}
    for key in strict_params:
        warmup_val = warmup_params.get(key, strict_params[key])
        strict_val = strict_params[key]

        if isinstance(strict_val, int):
            # For integers, round the interpolation
            result[key] = int(round(warmup_val + (strict_val - warmup_val) * progress))
        elif isinstance(strict_val, float):
            result[key] = warmup_val + (strict_val - warmup_val) * progress
        else:
            result[key] = strict_val

    return result


# =============================================================================
# Data Loading
# =============================================================================


def list_clip_dirs(domain_dir: Path) -> List[Path]:
    """List all clip directories under domain."""
    if not domain_dir.exists():
        return []
    return sorted([d for d in domain_dir.iterdir() if d.is_dir()])


def get_fish_count_from_mot(
    gt_path: Path,
    max_frames: Optional[int] = None,
    frame_offset: int = 0,
) -> int:
    """Get the number of unique fish (track IDs) from a MOT annotation file.

    Args:
        gt_path: Path to MOT gt.txt file (1-indexed frame IDs).
        max_frames: If set, only count tracks within the loaded window.
        frame_offset: 0-indexed offset applied when loading frames.
            Combined with max_frames, filters to MOT frames
            (frame_offset+1) .. (frame_offset+max_frames).
    """
    if not gt_path.exists():
        return 0

    # MOT files are 1-indexed
    min_frame = frame_offset + 1
    max_frame = (frame_offset + max_frames) if max_frames is not None else None

    track_ids = set()
    with open(gt_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 2:
                frame_id = int(parts[0])
                if frame_id < min_frame:
                    continue
                if max_frame is not None and frame_id > max_frame:
                    continue
                track_id = int(parts[1])
                track_ids.add(track_id)

    return len(track_ids)


def get_per_frame_box_counts_from_mot(
    gt_path: Path,
    num_frames: int,
    frame_offset: int = 0,
) -> List[int]:
    """Get the GT bounding-box count for each frame in the loaded window.

    Args:
        gt_path: Path to MOT gt.txt file (1-indexed frame IDs).
        num_frames: Number of frames actually loaded (T).
        frame_offset: 0-indexed offset applied when loading frames.

    Returns:
        List of length num_frames where entry i is the number of GT boxes
        in MOT frame (frame_offset + 1 + i). Frames with no GT rows get 0.
    """
    counts = [0] * num_frames
    if not gt_path.exists():
        return counts

    with open(gt_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 2:
                frame_id = int(parts[0])
                idx = frame_id - 1 - frame_offset
                if 0 <= idx < num_frames:
                    counts[idx] += 1

    return counts


def compute_query_level_count_loss(
    all_logits: torch.Tensor,
    target_count: int,
    soft_topk: int = 0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Per-frame soft count loss over query/anchor logits (tracker-free).

    soft_count = sum of query sigmoids (top-K if soft_topk > 0), regressed to
    target_count via smooth_l1. Used by the count-only ablation so the count
    loss produces gradients independently of the track-loss block (which is
    gated by --track-weight).

    Args:
        all_logits: query/anchor logits for one frame [N, 1] or [N].
        target_count: target detection count for the frame.
        soft_topk: if > 0, sum only the top-K query sigmoids (more stable).

    Returns:
        loss, components dict.
    """
    device = all_logits.device
    all_logits = all_logits.view(-1)
    all_probs = torch.sigmoid(all_logits)

    if soft_topk > 0 and soft_topk < len(all_probs):
        topk_probs, _ = all_probs.topk(soft_topk)
        soft_count = topk_probs.sum()
    else:
        soft_count = all_probs.sum()

    target_t = torch.tensor(float(target_count), device=device)
    loss = F.smooth_l1_loss(soft_count, target_t)

    components = {
        'soft_count': soft_count.item(),
        'target_count': target_count,
        'count_error': abs(soft_count.item() - target_count),
        'all_queries_mean_prob': all_probs.mean().item(),
        'all_queries_max_prob': all_probs.max().item() if all_probs.numel() else 0.0,
    }
    return loss, components


def compute_threshold_count_loss(
    all_logits: torch.Tensor,
    target_count: int,
    prob_threshold: float = 0.3,
    temperature: float = 0.1,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Count loss that regresses the number of queries ABOVE the eval threshold.

    Unlike compute_query_level_count_loss, which regresses SUM_i sigmoid(logit_i)
    (a quantity invariant to how confidence mass is distributed and therefore
    satisfiable by spreading tiny confidence over hundreds of sub-threshold
    queries), this loss regresses a smooth surrogate for

        n_above = #{ i : sigmoid(logit_i) >= prob_threshold }

    the quantity that actually survives predict.py's --score-threshold. The
    surrogate is a soft step centered at the threshold:

        soft_count = SUM_i sigmoid((logit_i - l_thr) / tau)

    where l_thr = logit(prob_threshold) = log(p/(1-p)) and tau=temperature.
    As tau -> 0 this becomes the hard count of supra-threshold queries, so the
    loss can no longer be reduced by a sub-threshold tail: the only way to
    raise the count is to push individual queries PAST the threshold, which is
    exactly a peaked, thresholdable distribution.

    Args:
        all_logits: All query logits for this frame [num_queries, 1] or [num_queries].
        target_count: Target number of detections above threshold.
        prob_threshold: Probability threshold to match (predict.py --score-threshold).
        temperature: Softness of the step (smaller = closer to a hard count,
            but with a narrower gradient band).

    Returns:
        loss: smooth_l1 between soft supra-threshold count and target.
        components: diagnostics including the hard supra-threshold count.
    """
    device = all_logits.device
    logits = all_logits.view(-1)

    # logit corresponding to the probability threshold
    p = min(max(float(prob_threshold), 1e-6), 1.0 - 1e-6)
    l_thr = math.log(p / (1.0 - p))

    soft_indicator = torch.sigmoid((logits - l_thr) / temperature)
    soft_count = soft_indicator.sum()

    target_t = torch.tensor(float(target_count), device=device)
    loss = F.smooth_l1_loss(soft_count, target_t)

    with torch.no_grad():
        probs = torch.sigmoid(logits)
        hard_count = int((probs >= prob_threshold).sum().item())

    components = {
        'soft_count': soft_count.item(),
        'hard_count_above_thr': hard_count,
        'target_count': target_count,
        'count_error': abs(soft_count.item() - target_count),
        'prob_threshold': prob_threshold,
        'max_prob': probs.max().item() if probs.numel() else 0.0,
    }

    return loss, components


def build_clip_windows(
    clip_dirs: List[Path],
    args,
) -> List[Tuple[Path, int, int]]:
    """Return a list of (clip_dir, frame_offset, window_idx) training units.
    - Without --all-windows: one entry per clip at the auto/manual frame_offset
      (preserves the legacy single-window behaviour).
    - With --all-windows: tile non-overlapping max_frames-sized windows across
      every frame of every clip. Useful when clip-level annotations are sparse
      and a single auto-placed window misses most of the action.
    """
    windows: List[Tuple[Path, int, int]] = []
    for clip_dir in clip_dirs:
        # Determine total frames on disk
        n_files = len(list(clip_dir.glob("*.jpg")) + list(clip_dir.glob("*.png")))
        if n_files == 0:
            continue
        if not getattr(args, "all_windows", False):
            # legacy: single window at auto/manual offset
            if getattr(args, "auto_frame_offset", None) is not None:
                gt_path = Path(args.annotations_root) / args.domain / clip_dir.name / "gt.txt"
                offset = compute_auto_frame_offset(
                    gt_path, args.auto_frame_offset, args.max_frames, n_files
                )
            else:
                base = getattr(args, "frame_offset", 0)
                if args.max_frames and base + args.max_frames > n_files:
                    base = max(0, n_files - args.max_frames)
                offset = base
            windows.append((clip_dir, offset, 0))
        else:
            # Tile non-overlapping windows across [0, n_files).
            step = args.max_frames or n_files
            for win_idx, start in enumerate(range(0, n_files, step)):
                # Skip windows that would be tiny stragglers (<5 frames) — not worth a backward pass.
                remaining = n_files - start
                if remaining < 5 and win_idx > 0:
                    continue
                # Clamp the straggler window so start + max_frames fits on
                # disk. Without this, load_clip_frames' head-fallback silently
                # reloads frames [0, max_frames) while the window's offset (and
                # therefore its GT count target and frozen-cache key) still
                # claims the tail — the final window overlapping the
                # penultimate one is the lesser evil.
                if args.max_frames and start + args.max_frames > n_files:
                    start = max(0, n_files - args.max_frames)
                windows.append((clip_dir, start, win_idx))
    return windows


def apply_count_noise(
    target_count: int,
    clip_name: str,
    noise_sigma: float,
    noise_mode: str = "gaussian",
    noise_seed: int = 0,
    bucket_width: int = 5,
    noise_frac: float = 1.0,
) -> int:
    """Perturb a per-clip GT count label to simulate imperfect count supervision.

    Deterministic per (clip_name, noise_seed) so every epoch (and every consumer
    of the label) sees the same corrupted value. Modes:
      gaussian    -- count * (1 + eps), eps ~ N(0, sigma^2)
      under_only  -- eps = -|N(0, sigma^2)|  (systematic annotator undercount)
      over_only   -- eps = +|N(0, sigma^2)|
      fixed_pct   -- eps = +/-sigma exactly, sign drawn per clip
                     (arms: sigma = 0.10 / 0.20 / 0.30)
      additive    -- count +/- round(sigma) FISH (sigma is a shift in fish,
                     not a fraction), sign drawn per clip; corrupts EVERY
                     nonzero count, which percentage noise cannot do on
                     small-count data
      additive_up / additive_down -- systematic directional shift: EVERY clip
                     moved by +round(sigma) / -round(sigma) fish. Deconfounds
                     direction from magnitude (is the bucket arm's harm net
                     inflation, or intervals per se?)
      bucket      -- interval supervision: count -> midpoint of its bucket
                     (0 -> 0, [1..w] -> mid, [w+1..2w] -> mid, ...);
                     sigma is ignored
      scale       -- BREAKING-POINT ladder: count -> round(count * sigma),
                     sigma IS the multiplicative factor (0.25, 0.5, 1.5, 2, 3).
                     noise_frac < 1 applies it to a deterministic per-clip
                     subset (contamination arms)
      zero        -- all nonzero counts -> 0 (supervision starvation limit;
                     sigma ignored, pass sigma=1.0 to satisfy the loop gate)
    """
    if target_count <= 0:
        return target_count
    if noise_mode == "zero":
        return 0
    if noise_mode == "bucket":
        w = max(1, int(bucket_width))
        b = (target_count + w - 1) // w  # 1-based bucket index for counts >= 1
        lo, hi = (b - 1) * w + 1, b * w
        return int(round((lo + hi) / 2.0))
    if noise_sigma <= 0:
        return target_count
    if noise_mode == "scale":
        if noise_frac < 1.0:
            import hashlib as _h
            _rng_f = __import__("random").Random(int.from_bytes(_h.md5(f"{clip_name}|frac|{noise_seed}".encode()).digest()[:8], "big"))
            if _rng_f.random() >= noise_frac:
                return target_count
        return max(0, int(round(target_count * noise_sigma)))
    if noise_mode in ("additive_up", "additive_down"):
        k = max(1, int(round(noise_sigma)))
        return max(0, target_count + (k if noise_mode == "additive_up" else -k))
    import hashlib
    h = hashlib.md5(f"{clip_name}|{noise_seed}".encode()).digest()
    rng = random.Random(int.from_bytes(h[:8], "big"))
    if noise_mode == "additive":
        # Same first rng draw as fixed_pct: a clip pushed up at +/-X% is
        # also pushed up here, so the arms are nested.
        k = max(1, int(round(noise_sigma)))
        return max(0, target_count + (k if rng.random() < 0.5 else -k))
    if noise_mode == "fixed_pct":
        eps = noise_sigma if rng.random() < 0.5 else -noise_sigma
    else:
        eps = rng.gauss(0.0, noise_sigma)
        if noise_mode == "under_only":
            eps = -abs(eps)
        elif noise_mode == "over_only":
            eps = abs(eps)
    return max(0, int(round(target_count * (1.0 + eps))))


def get_directed_count_from_mot(
    gt_path: Path,
    max_frames: Optional[int] = None,
    frame_offset: int = 0,
    image_width: Optional[int] = None,
    mode: str = "directed",          # 'directed' = up+down, 'net' = |up-down|, 'max_dir' = max(up,down)
    line_norm: float = 0.5,           # normalized x of the line of interest
) -> int:
    """Count tracks that CROSS the LOI line at x = line_norm * image_width.
    Mirrors `count.py:count()` exactly: a track contributes to 'left' (right→left)
    if last_x <= line < first_x, and to 'right' (left→right) if last_x >= line > first_x.
    Returns the requested aggregate ('directed' = left + right, 'net' = |left - right|,
    'max_dir' = max(left, right)). Requires image_width to convert MOT pixel x to normalized.
    Tracks that stay on one side of the line do not contribute.
    """
    if not gt_path.exists():
        return 0
    if image_width is None or image_width <= 0:
        # Fallback: return unique-track count if image width unknown.
        # This is a DIFFERENT quantity (unique tracks vs LOI crossings), so a
        # silent fallback would mix count definitions within one run.
        print(
            f"[count-target] WARNING: unknown image width for "
            f"{gt_path.parent.name}; falling back to UNIQUE-track count "
            f"(definition differs from directed/net/max_dir)"
        )
        return get_fish_count_from_mot(gt_path, max_frames, frame_offset)

    min_frame = frame_offset + 1
    max_frame = (frame_offset + max_frames) if max_frames is not None else None

    # Collect (track_id -> list of (frame, x_center_norm))
    track_xs: Dict[int, List[Tuple[int, float]]] = {}
    with open(gt_path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            try:
                fid = int(parts[0]); tid = int(parts[1])
                x = float(parts[2]); w = float(parts[4])
            except ValueError:
                continue
            if fid < min_frame:
                continue
            if max_frame is not None and fid > max_frame:
                continue
            track_xs.setdefault(tid, []).append((fid, (x + w / 2) / image_width))

    left = right = 0
    for tid, rows in track_xs.items():
        rows.sort(key=lambda r: r[0])
        first_x = rows[0][1]
        last_x  = rows[-1][1]
        if last_x <= line_norm < first_x:
            left += 1
        elif last_x >= line_norm > first_x:
            right += 1

    if mode == "directed":
        return left + right
    elif mode == "net":
        return abs(left - right)
    elif mode == "max_dir":
        return max(left, right)
    else:
        raise ValueError(f"Unknown directed-count mode: {mode}")


def get_image_width_for_clip(clip_dir: Path) -> int:
    """First-frame image width (in pixels). Used for normalising x in directed counts."""
    if not clip_dir.exists():
        return 0
    for ext in (".jpg", ".png"):
        for p in sorted(clip_dir.iterdir()):
            if p.suffix.lower() == ext:
                try:
                    from PIL import Image
                    return Image.open(p).size[0]
                except Exception as e:
                    print(f"[count-target] WARNING: could not read width from {p}: {e}")
    return 0


def load_clip_frames(
    clip_dir: Path,
    image_size: int,
    max_frames: Optional[int] = None,
    frame_offset: int = 0,
) -> Tuple[torch.Tensor, int, Tuple[int, int]]:
    """Load and preprocess frames from a clip directory.

    Returns:
        frames: [T, C, H, W] tensor
        actual_offset: the offset actually applied (may be 0 if clip is too short)
        original_size: (width, height) of the original frames before resizing
    """
    def get_frame_number(fp: Path) -> int:
        try:
            return int(fp.stem)
        except ValueError:
            # e.g. 'frame_000123' — fall back to the trailing numeric run.
            # Returning a constant here would give every file the same sort
            # key and silently scramble temporal order, corrupting every
            # track-based loss, so unparseable stems must hard-error.
            m = re.search(r"(\d+)$", fp.stem)
            if m:
                return int(m.group(1))
            raise ValueError(
                f"Cannot determine frame number from '{fp.name}' in {clip_dir}; "
                "non-numeric frame stems would scramble temporal order"
            )

    jpg_files = clip_dir.glob("*.jpg")
    png_files = clip_dir.glob("*.png")
    # Single sort over both extensions: a mixed jpg+png clip must still play
    # in frame order, not all-jpgs-then-all-pngs.
    frame_files = sorted(list(jpg_files) + list(png_files), key=get_frame_number)

    if not frame_files:
        raise FileNotFoundError(f"No frames found in {clip_dir}")

    # Auto-apply offset if clip is long enough
    actual_offset = 0
    if frame_offset > 0 and max_frames is not None:
        if frame_offset + max_frames <= len(frame_files):
            actual_offset = frame_offset
            frame_files = frame_files[actual_offset:]

    if max_frames is not None:
        frame_files = frame_files[:max_frames]

    frames = []
    original_size = None
    for fp in frame_files:
        img = Image.open(fp).convert("RGB")
        if original_size is None:
            original_size = img.size  # (width, height)
        img = img.resize((image_size, image_size), Image.BILINEAR)
        arr = np.array(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)
        frames.append(tensor)

    return torch.stack(frames), actual_offset, original_size


def compute_motion_masks(frames: torch.Tensor) -> torch.Tensor:
    """Compute simple per-frame motion masks from temporal differences.

    Args:
        frames: [T, C, H, W] tensor in [0, 1]
    Returns:
        motion_masks: [T, H, W] tensor in [0, 1]
    """
    T, C, H, W = frames.shape
    if T <= 1:
        return torch.zeros(T, H, W, device=frames.device, dtype=frames.dtype)

    gray = frames.mean(dim=1)  # [T, H, W]
    motion = torch.zeros_like(gray)

    prev_diff = (gray[1:] - gray[:-1]).abs()
    motion[1:] += prev_diff
    motion[:-1] += prev_diff

    m_max = motion.amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    motion = motion / m_max
    return motion.clamp(0, 1)


def compute_motion_count(frames: torch.Tensor, k: float = 4.0, min_area: int = 30,
                         agg: str = "median") -> Tuple[float, List[int]]:
    """Detector-independent object count from motion energy (Lever C).

    frames: [T, C, H, W] in [0,1] (CPU or GPU). Per frame t>=1: D = |gray_t - gray_{t-1}|;
    threshold at median(D) + k * MAD(D) (robust to the sonar noise floor); 3x3 opening;
    connected components (scipy.ndimage.label) with area >= min_area. Window count =
    aggregate over frames of the per-frame blob count. Returns (count, per_frame_counts).
    """
    try:
        from scipy import ndimage as _ndi
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("--count-target-source motion needs scipy (ndimage.label)") from e
    T = frames.shape[0]
    if T <= 1:
        return 0.0, [0]
    gray = frames.float().mean(dim=1)                      # [T,H,W]
    diff = (gray[1:] - gray[:-1]).abs()                   # [T-1,H,W]
    counts: List[int] = []
    for t in range(diff.shape[0]):
        d = diff[t]
        med = d.median()
        mad = (d - med).abs().median().clamp_min(1e-6)
        m = (d > (med + k * mad)).float()[None, None]      # [1,1,H,W]
        # 3x3 morphological opening = erosion (min-pool) then dilation (max-pool)
        m = -F.max_pool2d(-m, 3, stride=1, padding=1)
        m = F.max_pool2d(m, 3, stride=1, padding=1)
        lab, nlab = _ndi.label(m[0, 0].cpu().numpy() > 0.5)
        if nlab == 0:
            counts.append(0); continue
        areas = _ndi.sum(np.ones_like(lab), lab, index=np.arange(1, nlab + 1))
        counts.append(int((np.asarray(areas) >= min_area).sum()))
    arr = np.asarray(counts, dtype=np.float64)
    if agg == "median":
        c = float(np.median(arr))
    elif agg == "p90":
        c = float(np.percentile(arr, 90))
    else:
        c = float(arr.max())
    return c, counts


# =============================================================================
# Activation Checkpointing Disabling
# =============================================================================
def disable_all_activation_checkpointing(model):
    """Disable ALL activation checkpointing throughout the entire SAM3 model."""
    print("\n=== Disabling activation checkpointing ===")

    backbone = model.detector.backbone
    if hasattr(backbone, 'act_ckpt_whole_vision_backbone'):
        backbone.act_ckpt_whole_vision_backbone = False
    if hasattr(backbone, 'act_ckpt_whole_language_backbone'):
        backbone.act_ckpt_whole_language_backbone = False

    if hasattr(backbone, 'vision_backbone') and hasattr(backbone.vision_backbone, 'trunk'):
        if hasattr(backbone.vision_backbone.trunk, 'use_act_checkpoint'):
            backbone.vision_backbone.trunk.use_act_checkpoint = False

    if hasattr(backbone, 'language_backbone'):
        lang_bb = backbone.language_backbone
        if hasattr(lang_bb, 'encoder') and hasattr(lang_bb.encoder, 'transformer'):
            if hasattr(lang_bb.encoder.transformer, 'grad_checkpointing'):
                lang_bb.encoder.transformer.grad_checkpointing = False

    if hasattr(model.detector, 'transformer'):
        transformer = model.detector.transformer
        if hasattr(transformer, 'encoder') and hasattr(transformer.encoder, 'use_act_checkpoint'):
            transformer.encoder.use_act_checkpoint = False
        if hasattr(transformer, 'decoder') and hasattr(transformer.decoder, 'use_act_checkpoint'):
            transformer.decoder.use_act_checkpoint = False

    if hasattr(model.detector, 'geometry_encoder'):
        if hasattr(model.detector.geometry_encoder, 'use_act_ckpt'):
            model.detector.geometry_encoder.use_act_ckpt = False

    if hasattr(model.detector, 'segmentation_head'):
        if hasattr(model.detector.segmentation_head, 'act_ckpt'):
            model.detector.segmentation_head.act_ckpt = False

    if hasattr(model.detector, 'use_act_checkpoint_seg_head'):
        model.detector.use_act_checkpoint_seg_head = False

    print("  All activation checkpointing disabled!")


# =============================================================================
# Diagnostics
# =============================================================================
def _draw_dashed_rectangle(draw, box, color, width=2, dash_length=8):
    """Draw a dashed rectangle on a PIL ImageDraw object."""
    x1, y1, x2, y2 = box

    def draw_dashed_line(start, end):
        """Draw a dashed line from start to end."""
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = (dx**2 + dy**2) ** 0.5
        if length == 0:
            return
        dx, dy = dx / length, dy / length
        pos = 0
        drawing = True
        while pos < length:
            seg_len = min(dash_length, length - pos)
            if drawing:
                x_start = start[0] + dx * pos
                y_start = start[1] + dy * pos
                x_end = start[0] + dx * (pos + seg_len)
                y_end = start[1] + dy * (pos + seg_len)
                draw.line([(x_start, y_start), (x_end, y_end)], fill=color, width=width)
            pos += dash_length
            drawing = not drawing

    # Draw four sides
    draw_dashed_line((x1, y1), (x2, y1))  # Top
    draw_dashed_line((x2, y1), (x2, y2))  # Right
    draw_dashed_line((x2, y2), (x1, y2))  # Bottom
    draw_dashed_line((x1, y2), (x1, y1))  # Left


def save_diagnostic_frame(
    frame: np.ndarray,
    frame_idx: int,
    tracker: TrackManager,
    detections_for_frame: Tuple[torch.Tensor, torch.Tensor],
    output_path: Path,
    image_size: int,
    gt_boxes_xyxy: Optional[np.ndarray] = None,
    iou_threshold: float = 0.5,
    clip_metrics: Optional[Dict[str, float]] = None,
):
    """
    Save a diagnostic visualization for a single frame.

    Colors:
    - Green: True Positives (detections matching GT)
    - Yellow: False Positives (detections with no GT match)
    - Red: False Negatives (GT boxes with no detection match)
    - White outline: Valid tracks (hits >= min_hits)
    - Orange outline: Tentative tracks (hits < min_hits)

    Line styles:
    - Solid: Detection not yet part of a track
    - Dashed: Detection is part of an existing track

    Args:
        clip_metrics: Optional dict with clip-level metrics (mAP50, HOTA, MOTA, IDF1)
    """
    from torchvision.ops import box_iou

    img = Image.fromarray((frame * 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)

    # Convert detector detections to xyxy pixel coords
    boxes, scores = detections_for_frame
    det_boxes_xyxy = []
    if boxes.numel() > 0:
        for i in range(boxes.shape[0]):
            box = boxes[i].cpu().numpy()
            cx, cy, w, h = box
            x1 = (cx - w/2) * image_size
            y1 = (cy - h/2) * image_size
            x2 = (cx + w/2) * image_size
            y2 = (cy + h/2) * image_size
            det_boxes_xyxy.append([x1, y1, x2, y2])
    det_boxes_xyxy = np.array(det_boxes_xyxy) if det_boxes_xyxy else np.empty((0, 4))

    # Get track boxes for this frame (include both active and dead tracks)
    all_tracks = list(tracker.tracks) + list(getattr(tracker, 'dead_tracks', []))
    track_boxes_for_frame = []
    for track in all_tracks:
        for fid, box_xyxy in zip(track.frame_ids, track.boxes):
            if fid == frame_idx:
                track_boxes_for_frame.append(list(box_xyxy))
    track_boxes_for_frame = np.array(track_boxes_for_frame) if track_boxes_for_frame else np.empty((0, 4))

    # Determine which detections are part of a track (IoU > 0.5 with any track box)
    tracked_det_indices = set()
    if len(det_boxes_xyxy) > 0 and len(track_boxes_for_frame) > 0:
        det_tensor = torch.from_numpy(det_boxes_xyxy).float()
        track_tensor = torch.from_numpy(track_boxes_for_frame).float()
        det_track_iou = box_iou(det_tensor, track_tensor).numpy()
        for det_idx in range(len(det_boxes_xyxy)):
            if det_track_iou[det_idx].max() > 0.5:
                tracked_det_indices.add(det_idx)

    # Compute TP/FP/FN if GT is available
    tp_indices = set()
    fp_indices = set()
    fn_indices = set()
    matched_gt = set()

    if gt_boxes_xyxy is not None and len(gt_boxes_xyxy) > 0 and len(det_boxes_xyxy) > 0:
        # Compute IoU matrix
        det_tensor = torch.from_numpy(det_boxes_xyxy).float()
        gt_tensor = torch.from_numpy(gt_boxes_xyxy).float()
        iou_matrix = box_iou(det_tensor, gt_tensor).numpy()

        # Greedy matching: for each detection, find best GT match
        for det_idx in range(len(det_boxes_xyxy)):
            best_iou = 0
            best_gt_idx = -1
            for gt_idx in range(len(gt_boxes_xyxy)):
                if gt_idx in matched_gt:
                    continue
                if iou_matrix[det_idx, gt_idx] > best_iou:
                    best_iou = iou_matrix[det_idx, gt_idx]
                    best_gt_idx = gt_idx
            if best_iou >= iou_threshold:
                tp_indices.add(det_idx)
                matched_gt.add(best_gt_idx)
            else:
                fp_indices.add(det_idx)

        # FN: GT boxes not matched
        for gt_idx in range(len(gt_boxes_xyxy)):
            if gt_idx not in matched_gt:
                fn_indices.add(gt_idx)
    elif gt_boxes_xyxy is not None and len(gt_boxes_xyxy) > 0:
        # All GT are FN (no detections)
        fn_indices = set(range(len(gt_boxes_xyxy)))
    elif len(det_boxes_xyxy) > 0:
        # All detections are FP (no GT)
        fp_indices = set(range(len(det_boxes_xyxy)))

    # Draw FN boxes first (red) - GT with no match
    if gt_boxes_xyxy is not None:
        for gt_idx in fn_indices:
            box = gt_boxes_xyxy[gt_idx]
            draw.rectangle([box[0], box[1], box[2], box[3]], outline='red', width=3)
            draw.text((box[0], box[1] - 15), "FN", fill='red')

    # Draw detection boxes with TP/FP colors
    # Use dashed lines if detection is part of a track, solid otherwise
    for det_idx, box in enumerate(det_boxes_xyxy):
        if det_idx in tp_indices:
            color = 'lime'  # Bright green for TP
            label = "TP"
        else:
            color = 'yellow'  # Yellow for FP
            label = "FP"

        is_tracked = det_idx in tracked_det_indices
        if is_tracked:
            # Dashed rectangle for tracked detections
            _draw_dashed_rectangle(draw, box, color, width=2, dash_length=6)
            label += " T"  # Indicate it's tracked
        else:
            # Solid rectangle for untracked detections
            draw.rectangle([box[0], box[1], box[2], box[3]], outline=color, width=2)

        # Show score
        score = scores[det_idx].item() if det_idx < len(scores) else 0
        draw.text((box[0], box[3] + 2), f"{label} {score:.2f}", fill=color)

    # Draw track outlines (white for valid, orange for tentative)
    # Include both active tracks AND dead/archived tracks
    tracks_drawn = 0
    all_tracks = list(tracker.tracks) + list(getattr(tracker, 'dead_tracks', []))
    for track in all_tracks:
        if track.hits >= tracker.min_hits:
            track_color = 'white'
        else:
            track_color = 'orange'

        for fid, box_xyxy in zip(track.frame_ids, track.boxes):
            if fid == frame_idx:
                # Draw thinner track outline on top
                draw.rectangle(list(box_xyxy), outline=track_color, width=1)
                draw.text((box_xyxy[0], box_xyxy[1] - 15), f"T{track.track_id}", fill=track_color)
                tracks_drawn += 1

    # Debug: Show track draw count periodically and whenever tracks are drawn
    n_active = len(tracker.tracks)
    n_dead = len(getattr(tracker, 'dead_tracks', []))
    # Print on frame 0 (for context), whenever tracks are drawn, or every 25 frames
    if frame_idx == 0 or tracks_drawn > 0 or frame_idx % 25 == 0:
        print(f"      [diag] Frame {frame_idx}: drew {tracks_drawn} track boxes (from {n_active} active + {n_dead} dead tracks)")

    # Draw legend in top-right corner
    legend_x = img.width - 160
    legend_y = 10
    legend_items = [
        ('lime', 'TP (detection=GT)'),
        ('yellow', 'FP (no GT match)'),
        ('red', 'FN (GT missed)'),
        ('white', 'Valid track'),
        ('orange', 'Tentative track'),
        (None, 'Dashed = tracked'),
    ]
    # Background for legend
    legend_height = len(legend_items) * 18 + 10
    draw.rectangle([legend_x - 5, legend_y - 5, img.width - 5, legend_y + legend_height],
                   fill=(0, 0, 0, 180), outline='gray')
    for i, (color, label) in enumerate(legend_items):
        y = legend_y + i * 18
        if color is not None:
            draw.rectangle([legend_x, y, legend_x + 12, y + 12], fill=color, outline='white')
        else:
            # Draw dashed line indicator
            for j in range(0, 12, 4):
                draw.rectangle([legend_x + j, y + 4, legend_x + j + 2, y + 8], fill='white')
        draw.text((legend_x + 18, y), label, fill='white')

    # Add stats text at bottom
    n_tracked = len(tracked_det_indices)
    n_untracked = len(det_boxes_xyxy) - n_tracked
    stats_text = f"Frame {frame_idx} | TP:{len(tp_indices)} FP:{len(fp_indices)} FN:{len(fn_indices)} | Tracked:{n_tracked} Untracked:{n_untracked}"
    draw.text((10, img.height - 20), stats_text, fill='white')

    # Add clip-level metrics in top-left corner
    if clip_metrics:
        metrics_lines = []
        if 'mAP50' in clip_metrics:
            metrics_lines.append(f"mAP50: {clip_metrics['mAP50']:.3f}")
        if 'HOTA' in clip_metrics:
            metrics_lines.append(f"HOTA: {clip_metrics['HOTA']:.3f}")
        if 'MOTA' in clip_metrics:
            metrics_lines.append(f"MOTA: {clip_metrics['MOTA']:.3f}")
        if 'IDF1' in clip_metrics:
            metrics_lines.append(f"IDF1: {clip_metrics['IDF1']:.3f}")
        if metrics_lines:
            metrics_text = " | ".join(metrics_lines)
            # Background box
            bbox = draw.textbbox((10, 10), metrics_text)
            draw.rectangle([bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2],
                          fill=(0, 0, 0, 180), outline='gray')
            draw.text((10, 10), metrics_text, fill='cyan')

    img.save(output_path)


def compute_clip_tracking_metrics(
    tracker: TrackManager,
    gt_annotations: Dict[int, List[Tuple[np.ndarray, int]]],
    frame_detections: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    frame_offset: int,
    n_frames: int,
    image_size: Union[int, Tuple[int, int]],
    original_size: Tuple[int, int],
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute tracking metrics (mAP50, HOTA, MOTA, IDF1) for a clip.

    This is now a WRAPPER that converts TrackManager data to MOT format
    and calls the shared function from eval_utils.py to ensure identical
    metric calculations across all scripts.

    Args:
        image_size: Either an int (square resize) or tuple (width, height) for inference size

    Returns:
        Dict with mAP50, HOTA, MOTA, IDF1 values
    """
    from evaluation.eval_utils import compute_clip_tracking_metrics_from_mot, compute_iou_xyxy

    if not gt_annotations or not original_size:
        return {}

    orig_w, orig_h = original_size
    # Handle both int (square) and tuple (non-square) image_size
    if isinstance(image_size, tuple):
        inf_w, inf_h = image_size
    else:
        inf_w, inf_h = image_size, image_size

    # Scale factors to convert from inference coords back to original coords
    # This is needed because tracker stores boxes in inference coordinates
    inv_scale_x = orig_w / inf_w
    inv_scale_y = orig_h / inf_h

    # Keep GT annotations in original coordinates (no scaling)
    # This ensures fair comparison across all model types (YOLO, SAM3)
    gt_boxes_by_frame = {}
    for frame_idx in range(n_frames):
        gt_frame_idx = frame_idx + frame_offset
        gt_boxes_and_ids = gt_annotations.get(gt_frame_idx, [])
        if gt_boxes_and_ids:
            # Keep GT boxes in original coords (xyxy format)
            gt_boxes_by_frame[frame_idx] = [
                (np.array([box[0], box[1], box[2], box[3]]), tid)
                for box, tid in gt_boxes_and_ids
            ]

    # Convert tracker predictions to MOT format (frame -> [(box_xyxy, track_id), ...])
    # Also extract scores for proper mAP@50 calculation
    pred_boxes_by_frame = {}
    pred_scores_by_frame = {}

    # Build mapping from (frame_idx, box) to score using frame_detections
    # Convert normalized cxcywh to pixel xyxy in ORIGINAL coords for score lookup
    frame_box_scores = {}
    for frame_idx, (boxes_cxcywh, scores_t) in frame_detections.items():
        if boxes_cxcywh.numel() == 0:
            frame_box_scores[frame_idx] = (np.empty((0, 4)), np.empty(0))
            continue
        boxes_xyxy = boxes_cxcywh.clone()
        # Convert cxcywh to xyxy (still normalized)
        boxes_xyxy[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2  # x1
        boxes_xyxy[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2  # y1
        boxes_xyxy[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2  # x2
        boxes_xyxy[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2  # y2
        # Unnormalize to ORIGINAL pixel coordinates (for fair comparison)
        boxes_xyxy[:, [0, 2]] *= orig_w
        boxes_xyxy[:, [1, 3]] *= orig_h

        frame_box_scores[frame_idx] = (boxes_xyxy.cpu().numpy(), scores_t.cpu().numpy())

    all_tracks = list(tracker.tracks) + list(getattr(tracker, 'dead_tracks', []))
    for track in all_tracks:
        # Only include valid tracks (enough hits)
        if track.hits >= tracker.min_hits:
            for fid, box_xyxy in zip(track.frame_ids, track.boxes):
                if fid not in pred_boxes_by_frame:
                    pred_boxes_by_frame[fid] = []
                    pred_scores_by_frame[fid] = []

                # Convert tracker box from inference coords to original coords
                box_arr = np.array(list(box_xyxy))
                box_orig = np.array([
                    box_arr[0] * inv_scale_x,
                    box_arr[1] * inv_scale_y,
                    box_arr[2] * inv_scale_x,
                    box_arr[3] * inv_scale_y,
                ])

                # Find matching score from frame_detections (now in original coords)
                score = 1.0  # Default score
                if fid in frame_box_scores:
                    det_boxes, det_scores = frame_box_scores[fid]
                    if len(det_boxes) > 0:
                        # Compute IoU with all detection boxes (both in original coords)
                        ious = np.array([
                            compute_iou_xyxy(box_orig, det_box)
                            for det_box in det_boxes
                        ])
                        if len(ious) > 0:
                            best_idx = np.argmax(ious)
                            if ious[best_idx] > 0.5:  # Match threshold
                                score = float(det_scores[best_idx])

                pred_boxes_by_frame[fid].append((box_orig, track.track_id))
                pred_scores_by_frame[fid].append(score)

    # Call shared function from eval_utils.py with scores for PASCAL VOC mAP@50
    # This guarantees identical metric calculations across all scripts
    metrics = compute_clip_tracking_metrics_from_mot(
        pred_boxes_by_frame=pred_boxes_by_frame,
        gt_boxes_by_frame=gt_boxes_by_frame,
        iou_threshold=iou_threshold,
        pred_scores_by_frame=pred_scores_by_frame,
    )

    return metrics


def save_diagnostic_clip(
    clip_name: str,
    frames: torch.Tensor,
    tracker: TrackManager,
    frame_detections: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    output_dir: Path,
    epoch: int,
    image_size: int,
    max_frames_to_save: Optional[int] = None,
    gt_annotations: Optional[Dict[int, List[Tuple[np.ndarray, int]]]] = None,
    frame_offset: int = 0,
    original_size: Optional[Tuple[int, int]] = None,
    create_gif: bool = True,
    gif_fps: int = 10,
    create_sidebyside_gif: bool = True,
    annotations_root: Optional[Path] = None,
    domain: Optional[str] = None,
    clip_path: Optional[Path] = None,
):
    """
    Save diagnostic images for a clip and optionally create a GIF.

    Args:
        clip_name: Name of the clip
        frames: Tensor of frames [T, C, H, W]
        tracker: TrackManager with track state
        frame_detections: Dict mapping frame_idx to (boxes_cxcywh, scores)
        output_dir: Output directory
        epoch: Current epoch
        image_size: Image size used for inference
        max_frames_to_save: Max frames to save (None = all frames)
        gt_annotations: Dict mapping frame_idx (original, 0-indexed) to [(box_xyxy, track_id), ...]
        frame_offset: Offset applied when loading frames (for GT alignment)
        original_size: Original image size (w, h) for scaling GT boxes
        create_gif: Whether to create a GIF from the frames
        gif_fps: Frames per second for the GIF
        create_sidebyside_gif: Whether to create side-by-side GIF with track angles
        annotations_root: Root path for annotations (for track angle plot)
        domain: Domain name (for track angle plot)
        clip_path: Path to clip frames (for track angle plot)
    """
    import imageio
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    diag_dir = output_dir / "diagnostics" / clip_name / f"epoch_{epoch:03d}"
    ensure_dir(str(diag_dir))

    T = frames.shape[0]

    # Save all frames unless max_frames_to_save is specified
    if max_frames_to_save is not None and T > max_frames_to_save:
        indices = np.linspace(0, T - 1, max_frames_to_save, dtype=int)
    else:
        indices = range(T)

    # Pre-compute scale factors for GT boxes
    scale_x, scale_y = 1.0, 1.0
    if original_size:
        orig_w, orig_h = original_size
        scale_x = image_size / orig_w
        scale_y = image_size / orig_h

    # Compute clip-level tracking metrics
    clip_metrics = {}
    if gt_annotations and original_size:
        clip_metrics = compute_clip_tracking_metrics(
            tracker=tracker,
            gt_annotations=gt_annotations,
            frame_detections=frame_detections,
            frame_offset=frame_offset,
            n_frames=T,
            image_size=image_size,
            original_size=original_size,
        )

    # Debug: Print tracker state
    all_tracks = list(tracker.tracks) + list(getattr(tracker, 'dead_tracks', []))
    n_active = len(tracker.tracks)
    n_dead = len(getattr(tracker, 'dead_tracks', []))
    valid_tracks = [t for t in all_tracks if t.hits >= tracker.min_hits]
    print(f"    [diag] Tracker has {n_active} active + {n_dead} dead tracks = {len(all_tracks)} total ({len(valid_tracks)} valid with hits >= {tracker.min_hits})")

    # Show frame range covered by valid tracks
    if valid_tracks:
        all_frame_ids = [fid for t in valid_tracks for fid in t.frame_ids]
        min_frame = min(all_frame_ids)
        max_frame = max(all_frame_ids)
        print(f"    [diag] Valid tracks cover frames {min_frame} to {max_frame}")

    for track in all_tracks[:3]:  # Show first 3 tracks
        frame_range = f"frames {min(track.frame_ids)}-{max(track.frame_ids)}" if track.frame_ids else "no frames"
        print(f"      Track {track.track_id}: hits={track.hits}, {frame_range} (valid={track.hits >= tracker.min_hits})")

    # Collect frames for GIF
    gif_frames = []

    for frame_idx in indices:
        frame_np = frames[frame_idx].permute(1, 2, 0).cpu().numpy()
        frame_dets = frame_detections.get(frame_idx, (torch.empty(0, 4), torch.empty(0)))

        # Get GT boxes for this frame (adjust for frame_offset)
        gt_boxes_xyxy = None
        if gt_annotations is not None:
            gt_frame_idx = frame_idx + frame_offset
            gt_boxes_and_ids = gt_annotations.get(gt_frame_idx, [])
            if gt_boxes_and_ids:
                # Scale GT boxes to inference size
                gt_boxes_xyxy = np.array([
                    [box[0] * scale_x, box[1] * scale_y,
                     box[2] * scale_x, box[3] * scale_y]
                    for box, _ in gt_boxes_and_ids
                ])

        frame_path = diag_dir / f"frame_{frame_idx:04d}.png"
        save_diagnostic_frame(
            frame_np,
            frame_idx,
            tracker,
            frame_dets,
            frame_path,
            image_size,
            gt_boxes_xyxy=gt_boxes_xyxy,
            clip_metrics=clip_metrics,
        )

        # Load the saved frame for GIF (includes all annotations)
        if create_gif or create_sidebyside_gif:
            annotated_frame = imageio.imread(frame_path)
            gif_frames.append(annotated_frame)

    print(f"    Saved {len(list(indices))} diagnostic frames to {diag_dir}")

    # Create regular GIF
    if create_gif and gif_frames:
        gif_path = output_dir / "diagnostics" / clip_name / f"epoch_{epoch:03d}.gif"
        imageio.mimsave(str(gif_path), gif_frames, fps=gif_fps, loop=0)
        print(f"    Saved diagnostic GIF to {gif_path}")

    # Create side-by-side GIF with track angles plot
    if create_sidebyside_gif and gif_frames and annotations_root and domain and clip_path:
        try:
            # Generate track angles plot
            from evaluation.eval_utils import load_mot_tracks_with_boxes, compute_track_angles, _generate_track_colors
            from torchvision.ops import box_iou as torchvision_box_iou

            gt_file = annotations_root / domain / clip_name / "gt.txt"

            # Check if GT file exists
            if not gt_file.exists():
                print(f"    [sidebyside] GT file not found: {gt_file}, skipping side-by-side GIF")
                return

            # Create temporary MOT file from tracker (include dead tracks too)
            temp_pred_file = diag_dir / "temp_pred_tracks.txt"
            all_tracker_tracks = list(tracker.tracks) + list(getattr(tracker, 'dead_tracks', []))
            with open(temp_pred_file, 'w') as f:
                for track in all_tracker_tracks:
                    if track.hits >= tracker.min_hits:
                        for fid, box_xyxy in zip(track.frame_ids, track.boxes):
                            # Scale back to original coordinates
                            x1, y1, x2, y2 = box_xyxy
                            if original_size:
                                x1 = x1 / scale_x
                                y1 = y1 / scale_y
                                x2 = x2 / scale_x
                                y2 = y2 / scale_y
                            w, h = x2 - x1, y2 - y1
                            # MOT format: frame (1-indexed), track_id, x, y, w, h, conf, -1, -1
                            f.write(f"{fid + frame_offset + 1},{track.track_id},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},1.0,-1,-1\n")

            # Load tracks and compute angles
            gt_tracks = load_mot_tracks_with_boxes(str(gt_file))
            pred_tracks = load_mot_tracks_with_boxes(str(temp_pred_file))
            print(f"    [sidebyside] Loaded {len(gt_tracks)} GT tracks, {len(pred_tracks)} pred tracks")
            gt_angles = compute_track_angles(gt_tracks, original_size[0], original_size[1])
            pred_angles = compute_track_angles(pred_tracks, original_size[0], original_size[1])

            # Compute GT-Pred track matching to determine TP (green) vs FN (red) GT tracks
            # A GT track is considered matched (TP) if a pred track has IoU > 0.3 for >= 30% of GT frames
            gt_matched = set()  # Set of GT track IDs that are matched
            iou_match_thresh = 0.3
            frame_match_ratio = 0.3

            # Convert tracks to dict[frame_id -> box_xyxy] for easier lookup
            # load_mot_tracks_with_boxes returns Dict[track_id, List[Tuple[frame_id, box_xyxy]]]
            gt_tracks_by_frame = {}
            for gt_tid, frame_boxes in gt_tracks.items():
                gt_tracks_by_frame[gt_tid] = {fid: box for fid, box in frame_boxes}

            pred_tracks_by_frame = {}
            for pred_tid, frame_boxes in pred_tracks.items():
                pred_tracks_by_frame[pred_tid] = {fid: box for fid, box in frame_boxes}

            for gt_tid, gt_frame_dict in gt_tracks_by_frame.items():
                gt_frames = set(gt_frame_dict.keys())
                if not gt_frames:
                    continue

                best_match_frames = 0
                for pred_tid, pred_frame_dict in pred_tracks_by_frame.items():
                    # Count frames where GT and pred overlap with IoU > threshold
                    matched_frames = 0
                    for frame_id in gt_frames:
                        if frame_id in pred_frame_dict:
                            gt_box = gt_frame_dict[frame_id]  # xyxy
                            pred_box = pred_frame_dict[frame_id]  # xyxy
                            # Already in xyxy format
                            gt_xyxy = torch.tensor([[gt_box[0], gt_box[1], gt_box[2], gt_box[3]]])
                            pred_xyxy = torch.tensor([[pred_box[0], pred_box[1], pred_box[2], pred_box[3]]])
                            iou = torchvision_box_iou(gt_xyxy, pred_xyxy)[0, 0].item()
                            if iou >= iou_match_thresh:
                                matched_frames += 1
                    best_match_frames = max(best_match_frames, matched_frames)

                # If best matching pred covers >= 30% of GT frames, consider GT track as matched (TP)
                if best_match_frames >= len(gt_frames) * frame_match_ratio:
                    gt_matched.add(gt_tid)

            n_gt_tp = len(gt_matched)
            n_gt_fn = len(gt_tracks) - n_gt_tp
            print(f"    [sidebyside] GT tracks: {n_gt_tp} TP (matched), {n_gt_fn} FN (unmatched)")

            # Generate colors for predicted tracks
            pred_colors = _generate_track_colors(list(pred_tracks.keys()))

            # Create side-by-side frames
            sidebyside_frames = []
            frame_height, frame_width = gif_frames[0].shape[:2]

            for frame_idx, annotated_frame in zip(indices, gif_frames):
                # Create track angle plot for this frame
                fig, ax = plt.subplots(figsize=(frame_width / 100, frame_height / 100), dpi=100, facecolor='black')
                ax.set_facecolor('black')
                ax.spines['bottom'].set_color('white')
                ax.spines['top'].set_color('white')
                ax.spines['left'].set_color('white')
                ax.spines['right'].set_color('white')
                ax.tick_params(colors='white', which='both')

                current_frame_1indexed = frame_idx + frame_offset + 1

                # Plot GT tracks first (underneath pred tracks)
                # Green dashed = TP (matched), Red dashed = FN (unmatched)
                for track_id, angles in gt_angles.items():
                    visible = [(f, a) for f, a in angles if f <= current_frame_1indexed]
                    if visible:
                        frame_vals, angle_vals = zip(*visible)
                        if track_id in gt_matched:
                            # TP - matched GT track in green
                            color = (0.2, 0.9, 0.2)  # Bright green
                        else:
                            # FN - unmatched GT track in red
                            color = (1.0, 0.2, 0.2)  # Bright red
                        ax.plot(frame_vals, angle_vals, '--', color=color, linewidth=2.5, alpha=0.8)
                        # Add small circle markers for GT
                        ax.scatter(frame_vals, angle_vals, s=12, c=[color], marker='o', alpha=0.6, edgecolors='white', linewidths=0.3)

                # Plot predicted tracks on top (solid colored lines)
                for track_id, angles in pred_angles.items():
                    visible = [(f, a) for f, a in angles if f <= current_frame_1indexed]
                    if visible:
                        frame_vals, angle_vals = zip(*visible)
                        color = tuple(c/255 for c in pred_colors.get(track_id, (0, 255, 0)))
                        ax.plot(frame_vals, angle_vals, '-', color=color, linewidth=1.5, alpha=0.9)
                        ax.scatter(frame_vals, angle_vals, s=16, c=[color], marker='s', alpha=0.9, edgecolors='none')

                # Add vertical line for current frame (time indicator)
                ax.axvline(x=current_frame_1indexed, color='cyan', linestyle='-', linewidth=2, alpha=0.8)
                ax.axhline(y=0, color='white', linestyle=':', alpha=0.3)

                ax.set_xlabel('Frame', fontsize=8, color='white')
                ax.set_ylabel('Angle (°)', fontsize=8, color='white')
                ax.set_xlim(frame_offset + 1, frame_offset + T + 5)
                ax.set_ylim(-95, 95)
                ax.set_title(f'Track Angles - Epoch {epoch} | GT: {n_gt_tp} TP (green), {n_gt_fn} FN (red)', fontsize=9, color='white')

                # Add legend
                from matplotlib.lines import Line2D
                legend_elements = [
                    Line2D([0], [0], color=(0.2, 0.9, 0.2), linestyle='--', linewidth=2, label=f'GT TP ({n_gt_tp})'),
                    Line2D([0], [0], color=(1.0, 0.2, 0.2), linestyle='--', linewidth=2, label=f'GT FN ({n_gt_fn})'),
                    Line2D([0], [0], color='white', linestyle='-', linewidth=1.5, label=f'Pred ({len(pred_tracks)})'),
                ]
                ax.legend(handles=legend_elements, loc='upper right', fontsize=7,
                         facecolor='black', edgecolor='gray', labelcolor='white')

                plt.tight_layout()

                # Convert plot to image (using buffer_rgba for compatibility)
                fig.canvas.draw()
                buf = fig.canvas.buffer_rgba()
                plot_img = np.asarray(buf)[:, :, :3]  # Drop alpha channel
                plt.close(fig)

                # Resize plot to match frame height
                from PIL import Image as PILImage
                plot_pil = PILImage.fromarray(plot_img)
                plot_pil = plot_pil.resize((frame_width, frame_height), PILImage.Resampling.LANCZOS)
                plot_img = np.array(plot_pil)

                # Concatenate side by side
                sidebyside = np.concatenate([annotated_frame, plot_img], axis=1)
                sidebyside_frames.append(sidebyside)

            # Save side-by-side GIF
            sidebyside_gif_path = output_dir / "diagnostics" / clip_name / f"epoch_{epoch:03d}_sidebyside.gif"
            imageio.mimsave(str(sidebyside_gif_path), sidebyside_frames, fps=gif_fps, loop=0)
            print(f"    Saved side-by-side GIF to {sidebyside_gif_path}")

            # Clean up temp file
            temp_pred_file.unlink(missing_ok=True)

        except Exception as e:
            import traceback
            print(f"    Warning: Could not create side-by-side GIF: {e}")
            traceback.print_exc()


def save_clip_summary(
    clip_name: str,
    clip_stats: Dict[str, List[float]],
    output_dir: Path,
    target_count: int,
):
    """Save a summary plot for a single clip showing learning progress."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f"Clip: {clip_name} (GT count: {target_count})", fontsize=14)

    epochs = range(1, len(clip_stats.get('n_detections', [])) + 1)
    if len(epochs) == 0:
        plt.close()
        return

    # Detection and track counts
    ax = axes[0, 0]
    if 'n_detections' in clip_stats:
        ax.plot(epochs, clip_stats['n_detections'], 'b-', label='Detections', marker='o', markersize=3)
    if 'n_tracks' in clip_stats:
        ax.plot(epochs, clip_stats['n_tracks'], 'g-', label='Valid Tracks', marker='s', markersize=3)
    ax.axhline(y=target_count, color='r', linestyle='--', label=f'GT Count ({target_count})')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Count')
    ax.set_title('Detection & Track Counts')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Loss
    ax = axes[0, 1]
    if 'loss' in clip_stats:
        ax.plot(epochs, clip_stats['loss'], 'b-', label='Total Loss', marker='o', markersize=3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Clip Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Average confidence
    ax = axes[1, 0]
    if 'avg_confidence' in clip_stats:
        ax.plot(epochs, clip_stats['avg_confidence'], 'purple', label='Avg Confidence', marker='o', markersize=3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Confidence')
    ax.set_title('Average Detection Confidence')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    # Track/GT ratio
    ax = axes[1, 1]
    if 'n_tracks' in clip_stats and target_count > 0:
        ratios = [t / target_count for t in clip_stats['n_tracks']]
        ax.plot(epochs, ratios, 'g-', label='Tracks/GT Ratio', marker='o', markersize=3)
        ax.axhline(y=1.0, color='r', linestyle='--', label='Perfect (1.0)')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Ratio')
    ax.set_title('Track Count / GT Count')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / "diagnostics" / f"{clip_name}_summary.png"
    ensure_dir(str(output_path.parent))
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_all_clips_summary(
    all_clip_stats: Dict[str, Dict[str, List[float]]],
    clip_fish_counts: Dict[str, int],
    output_dir: Path,
):
    """Save a combined summary showing all diagnostic clips."""
    n_clips = len(all_clip_stats)
    if n_clips == 0:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Learning Progress Across {n_clips} Diagnostic Clips", fontsize=14)

    colors = plt.cm.tab10(np.linspace(0, 1, n_clips))

    # Track counts across clips
    ax = axes[0, 0]
    for i, (clip_name, stats) in enumerate(all_clip_stats.items()):
        if 'n_tracks' in stats and len(stats['n_tracks']) > 0:
            epochs = range(1, len(stats['n_tracks']) + 1)
            gt = clip_fish_counts.get(clip_name, 0)
            ax.plot(epochs, stats['n_tracks'], color=colors[i], label=f"{clip_name} (GT:{gt})", alpha=0.8)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Track Count')
    ax.set_title('Valid Tracks per Clip')
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)

    # Loss across clips
    ax = axes[0, 1]
    for i, (clip_name, stats) in enumerate(all_clip_stats.items()):
        if 'loss' in stats and len(stats['loss']) > 0:
            epochs = range(1, len(stats['loss']) + 1)
            ax.plot(epochs, stats['loss'], color=colors[i], label=clip_name, alpha=0.8)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Loss per Clip')
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)

    # Track/GT ratio
    ax = axes[1, 0]
    for i, (clip_name, stats) in enumerate(all_clip_stats.items()):
        gt = clip_fish_counts.get(clip_name, 0)
        if 'n_tracks' in stats and len(stats['n_tracks']) > 0 and gt > 0:
            epochs = range(1, len(stats['n_tracks']) + 1)
            ratios = [t / gt for t in stats['n_tracks']]
            ax.plot(epochs, ratios, color=colors[i], label=clip_name, alpha=0.8)
    ax.axhline(y=1.0, color='black', linestyle='--', label='Perfect', alpha=0.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Tracks / GT')
    ax.set_title('Track Accuracy (closer to 1.0 is better)')
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)

    # Average confidence
    ax = axes[1, 1]
    for i, (clip_name, stats) in enumerate(all_clip_stats.items()):
        if 'avg_confidence' in stats and len(stats['avg_confidence']) > 0:
            epochs = range(1, len(stats['avg_confidence']) + 1)
            ax.plot(epochs, stats['avg_confidence'], color=colors[i], label=clip_name, alpha=0.8)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Confidence')
    ax.set_title('Average Detection Confidence')
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    diag_path = output_dir / "diagnostics" / "all_clips_summary.png"
    ensure_dir(str(diag_path.parent))
    plt.savefig(diag_path, dpi=150)
    plt.close()


def plot_per_clip_gt_coverage(
    clip_gt_stats: Dict[str, Tuple[int, int]],  # clip_name -> (covered_gt, total_gt)
    output_path: Path,
    epoch: int,
):
    """
    Plot per-clip GT coverage as a bar chart.

    Shows for each clip:
    - Blue bar: number of GT tracks covered (detected)
    - Red bar (stacked): number of GT tracks missed

    Args:
        clip_gt_stats: Dict mapping clip_name -> (covered_gt, total_gt)
        output_path: Path to save the plot
        epoch: Current epoch number for title
    """
    import matplotlib.pyplot as plt
    import numpy as np

    if not clip_gt_stats:
        return

    # Sort clips by total GT count (descending) for better visualization
    sorted_clips = sorted(clip_gt_stats.items(), key=lambda x: x[1][1], reverse=True)

    covered = [stats[0] for _, stats in sorted_clips]
    total_gt = [stats[1] for _, stats in sorted_clips]
    missed = [t - c for c, t in zip(covered, total_gt)]

    # Per-clip bars become unreadable (and exceed matplotlib's 65k-pixel cap)
    # for large clip counts. Switch to histogram aggregates above the threshold.
    PER_CLIP_BAR_THRESHOLD = 200
    if len(sorted_clips) > PER_CLIP_BAR_THRESHOLD:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        ax1 = axes[0]
        ax1.hist(total_gt, bins=50, color='#4CAF50', alpha=0.8, edgecolor='black')
        ax1.set_xlabel('GT Tracks per Clip', fontsize=10)
        ax1.set_ylabel('Number of Clips', fontsize=10)
        ax1.set_title(f'GT Track Count Distribution (Epoch {epoch})', fontsize=12)
        ax1.grid(axis='y', alpha=0.3)

        ax2 = axes[1]
        miss_rates = [(m / t * 100) if t > 0 else 0 for m, t in zip(missed, total_gt)]
        ax2.hist(miss_rates, bins=50, range=(0, 100), color='#F44336', alpha=0.8, edgecolor='black')
        ax2.set_xlabel('Per-Clip GT Miss Rate (%)', fontsize=10)
        ax2.set_ylabel('Number of Clips', fontsize=10)
        ax2.set_title(f'Miss Rate Distribution (Epoch {epoch})', fontsize=12)
        ax2.axvline(x=50, color='red', linestyle='--', alpha=0.5, label='50%')
        ax2.axvline(x=20, color='orange', linestyle='--', alpha=0.5, label='20%')
        ax2.legend(loc='upper right')
        ax2.grid(axis='y', alpha=0.3)

        total_covered = sum(covered)
        total_missed = sum(missed)
        total_all = sum(total_gt)
        overall_miss_rate = (total_missed / total_all * 100) if total_all > 0 else 0
        fig.suptitle(
            f'GT Coverage Summary ({len(sorted_clips)} clips): '
            f'{total_covered}/{total_all} tracks detected '
            f'({100-overall_miss_rate:.1f}% coverage, {overall_miss_rate:.1f}% miss rate)',
            fontsize=11, y=0.98
        )
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(output_path, dpi=120, bbox_inches='tight')
        plt.close()
        return

    clip_names = [name[:30] + '...' if len(name) > 30 else name for name, _ in sorted_clips]

    # Create figure
    fig, axes = plt.subplots(2, 1, figsize=(max(14, len(clip_names) * 0.3), 12))

    # Plot 1: Stacked bar chart (covered vs missed)
    ax1 = axes[0]
    x = np.arange(len(clip_names))
    width = 0.8

    ax1.bar(x, covered, width, label='Detected GT Tracks', color='#4CAF50', alpha=0.8)
    ax1.bar(x, missed, width, bottom=covered, label='Missed GT Tracks', color='#F44336', alpha=0.8)

    ax1.set_xlabel('Clip', fontsize=10)
    ax1.set_ylabel('Number of GT Tracks', fontsize=10)
    ax1.set_title(f'Per-Clip GT Track Coverage (Epoch {epoch})', fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(clip_names, rotation=90, fontsize=6)
    ax1.legend(loc='upper right')
    ax1.grid(axis='y', alpha=0.3)

    # Add total GT annotation on top of bars
    for i, (c, m, t) in enumerate(zip(covered, missed, total_gt)):
        if t > 0:
            ax1.annotate(f'{t}', (i, t + 0.1), ha='center', va='bottom', fontsize=5, color='black')

    # Plot 2: Miss rate percentage
    ax2 = axes[1]
    miss_rates = [(m / t * 100) if t > 0 else 0 for m, t in zip(missed, total_gt)]

    colors = ['#F44336' if r > 50 else '#FF9800' if r > 20 else '#4CAF50' for r in miss_rates]
    ax2.bar(x, miss_rates, width, color=colors, alpha=0.8)

    ax2.set_xlabel('Clip', fontsize=10)
    ax2.set_ylabel('GT Miss Rate (%)', fontsize=10)
    ax2.set_title(f'Per-Clip GT Miss Rate (Epoch {epoch}) - Red: >50%, Orange: >20%, Green: ≤20%', fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(clip_names, rotation=90, fontsize=6)
    ax2.set_ylim(0, 105)
    ax2.axhline(y=50, color='red', linestyle='--', alpha=0.5, label='50% threshold')
    ax2.axhline(y=20, color='orange', linestyle='--', alpha=0.5, label='20% threshold')
    ax2.grid(axis='y', alpha=0.3)

    # Summary statistics
    total_covered = sum(covered)
    total_missed = sum(missed)
    total_all = sum(total_gt)
    overall_miss_rate = (total_missed / total_all * 100) if total_all > 0 else 0

    fig.suptitle(
        f'GT Coverage Summary: {total_covered}/{total_all} tracks detected '
        f'({100-overall_miss_rate:.1f}% coverage, {overall_miss_rate:.1f}% miss rate)',
        fontsize=11, y=0.98
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_track_loss_breakdown(
    loss_history: Dict[str, List[float]],
    output_path: Path,
):
    """
    Plot track and count loss component breakdown for debugging.

    Shows:
    - CE loss vs Background loss (the two competing forces)
    - All track loss components over time
    - Confidence statistics
    - Track count vs GT
    - Count loss components
    - CE/Background ratio over time
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import MaxNLocator

    # Check if we have the necessary data
    if 'track_ce' not in loss_history or not loss_history['track_ce']:
        return

    fig, axes = plt.subplots(4, 2, figsize=(14, 18))
    epochs = range(1, len(loss_history['track_ce']) + 1)

    # Plot 1: CE loss vs Background loss (the competing forces)
    ax = axes[0, 0]
    ax.plot(epochs, loss_history['track_ce'], 'r-', linewidth=2, label='CE Loss (push UP)', marker='o', markersize=4)
    ax.plot(epochs, loss_history['track_background'], 'b-', linewidth=2, label='Background Loss (push DOWN)', marker='s', markersize=4)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss Value')
    ax.set_title('Track: CE vs Background\n(If CE >> Background, tracks explode)')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Plot 2: All track loss components
    ax = axes[0, 1]
    ax.plot(epochs, loss_history['track_ce'], 'r-', label='CE', alpha=0.8)
    ax.plot(epochs, loss_history['track_bbox'], 'g-', label='BBox', alpha=0.8)
    ax.plot(epochs, loss_history['track_giou'], 'purple', label='GIoU', alpha=0.8)
    ax.plot(epochs, loss_history['track_background'], 'b-', label='Background', alpha=0.8)
    ax.plot(epochs, loss_history['track_untracked'], 'orange', label='Untracked', alpha=0.8)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss Value')
    ax.set_title('All Track Loss Components')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Plot 3: Count loss components
    ax = axes[1, 0]
    if 'count_soft' in loss_history and loss_history['count_soft']:
        ax.plot(epochs, loss_history['count_soft'], 'b-', label='Soft Count', alpha=0.8, marker='o', markersize=3)
        ax.plot(epochs, loss_history['count_penalty'], 'r-', label='Count Penalty', alpha=0.8, marker='s', markersize=3)
        ax.plot(epochs, loss_history['count_direction'], 'g-', label='Direction', alpha=0.8, marker='^', markersize=3)
        ax.plot(epochs, loss_history['count_overcounting'], 'purple', label='Overcounting', alpha=0.8, marker='v', markersize=3)
        ax.plot(epochs, loss_history['count_undercounting'], 'orange', label='Undercounting', alpha=0.8, marker='d', markersize=3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss Value')
    ax.set_title('Count Loss Components')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Plot 4: Track count vs GT with ratio
    ax = axes[1, 1]
    if 'n_tracks' in loss_history and 'n_gt' in loss_history:
        ax.plot(epochs, loss_history['n_tracks'], 'b-', linewidth=2, label='Avg Tracks', marker='o', markersize=4)
        ax.plot(epochs, loss_history['n_gt'], 'r--', linewidth=2, label='Avg GT', marker='s', markersize=4)
        gt_vals = np.array(loss_history['n_gt'])
        track_vals = np.array(loss_history['n_tracks'])
        ratios = np.where(gt_vals > 0, track_vals / gt_vals, 0)
        ax2 = ax.twinx()
        ax2.plot(epochs, ratios, 'g:', linewidth=1.5, alpha=0.7, label='Tracks/GT Ratio')
        ax2.set_ylabel('Ratio', color='green')
        ax2.axhline(y=1.0, color='green', linestyle='--', alpha=0.3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Count')
    ax.set_title('Track Count vs GT')
    ax.legend(loc='upper left')
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Plot 5: Confidence statistics
    ax = axes[2, 0]
    if 'avg_matched_conf' in loss_history:
        ax.plot(epochs, loss_history['avg_matched_conf'], 'g-', linewidth=2,
                label='Avg Matched Confidence', marker='o', markersize=4)
    if 'high_conf_ratio' in loss_history:
        ax.plot(epochs, loss_history['high_conf_ratio'], 'r--', linewidth=2,
                label='High Conf Ratio (>0.5)', marker='s', markersize=4)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Value')
    ax.set_title('Confidence Trends\n(Rising = more confident predictions)')
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Plot 6: CE/Background ratio over time (key diagnostic)
    ax = axes[2, 1]
    ce_vals = np.array(loss_history['track_ce'])
    bg_vals = np.array(loss_history['track_background'])
    ce_bg_ratio = np.where(bg_vals > 1e-6, ce_vals / bg_vals, 0)
    ax.plot(epochs, ce_bg_ratio, 'purple', linewidth=2, marker='o', markersize=4)
    ax.axhline(y=1.0, color='green', linestyle='--', alpha=0.5, label='Balanced (1.0)')
    ax.axhline(y=3.0, color='orange', linestyle='--', alpha=0.5, label='Warning (3.0)')
    ax.axhline(y=5.0, color='red', linestyle='--', alpha=0.5, label='Danger (5.0)')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('CE / Background Ratio')
    ax.set_title('CE/Background Ratio\n(>3 = explosion risk, >5 = likely exploding)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Plot 7: Adaptive Background Weight
    ax = axes[3, 0]
    if 'avg_effective_bg_weight' in loss_history and loss_history['avg_effective_bg_weight']:
        ax.plot(epochs, loss_history['avg_effective_bg_weight'], 'b-', linewidth=2,
                label='Avg Effective BG Weight', marker='o', markersize=4)
        # Show baseline weight as reference
        if loss_history['avg_effective_bg_weight']:
            baseline = min(loss_history['avg_effective_bg_weight'])
            ax.axhline(y=baseline, color='gray', linestyle='--', alpha=0.5, label=f'Baseline ({baseline:.2f})')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Weight')
    ax.set_title('Adaptive Background Weight\n(Increases when overcounting)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Plot 8: Count Error (overcounting detection)
    ax = axes[3, 1]
    if 'avg_count_error' in loss_history and loss_history['avg_count_error']:
        ax.plot(epochs, loss_history['avg_count_error'], 'r-', linewidth=2,
                label='Avg Count Error', marker='o', markersize=4)
        if 'max_count_error' in loss_history:
            ax.plot(epochs, loss_history['max_count_error'], 'r:', linewidth=1.5,
                    label='Max Count Error', alpha=0.7)
        ax.axhline(y=0, color='green', linestyle='--', alpha=0.5, label='No overcounting')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Count Error (n_tracks - target)')
    ax.set_title('Overcounting Detection\n(>0 = more tracks than GT)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_drop_loss_effects(
    loss_history: Dict[str, List[float]],
    output_path: Path,
    drop_loss_epochs: int = 10,
):
    """
    Plot drop loss effects on training.

    Shows:
    - Drop probability schedule over epochs
    - Background drop rate (actual vs scheduled)
    - Background loss values with drop enabled vs fully computed
    - CE/Background ratio evolution (key metric for explosion risk)
    - Track counts to see if drop loss helps prevent explosion
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import MaxNLocator

    # Check if we have the necessary data
    if 'drop_loss_prob' not in loss_history or not loss_history['drop_loss_prob']:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    epochs = range(1, len(loss_history['drop_loss_prob']) + 1)

    # Plot 1: Drop probability schedule
    ax = axes[0, 0]
    ax.plot(epochs, loss_history['drop_loss_prob'], 'b-', linewidth=2,
            label='Drop Probability', marker='o', markersize=4)
    if 'bg_drop_rate' in loss_history:
        ax.plot(epochs, loss_history['bg_drop_rate'], 'r--', linewidth=1.5,
                label='Actual Drop Rate', marker='s', markersize=3, alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Probability')
    ax.set_title(f'Drop Loss Schedule\n(decays over {drop_loss_epochs} epochs)')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    # Add vertical line at drop_loss_epochs
    if drop_loss_epochs < len(epochs):
        ax.axvline(x=drop_loss_epochs, color='gray', linestyle=':', alpha=0.7,
                   label=f'Drop ends (epoch {drop_loss_epochs})')

    # Plot 2: Background samples dropped vs kept
    ax = axes[0, 1]
    if 'bg_dropped_count' in loss_history and 'bg_kept_count' in loss_history:
        dropped = np.array(loss_history['bg_dropped_count'])
        kept = np.array(loss_history['bg_kept_count'])
        total = dropped + kept
        # Normalize to show proportion
        ax.bar(epochs, kept / np.maximum(total, 1) * 100, label='Kept (%)', color='#4CAF50', alpha=0.7)
        ax.bar(epochs, dropped / np.maximum(total, 1) * 100, bottom=kept / np.maximum(total, 1) * 100,
               label='Dropped (%)', color='#F44336', alpha=0.7)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Percentage')
        ax.set_title('Background Samples: Kept vs Dropped')
        ax.legend(loc='upper right')
        ax.set_ylim(0, 105)
    ax.grid(alpha=0.3, axis='y')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Plot 3: Background loss and CE loss over time
    ax = axes[1, 0]
    if 'track_background' in loss_history:
        ax.plot(epochs, loss_history['track_background'], 'b-', linewidth=2,
                label='Background Loss', marker='o', markersize=4)
    if 'track_ce' in loss_history:
        ax.plot(epochs, loss_history['track_ce'], 'r-', linewidth=2,
                label='CE Loss', marker='s', markersize=4)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss Value')
    ax.set_title('Background vs CE Loss\n(Drop loss affects background early)')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    # Shade the drop loss active region
    if drop_loss_epochs < len(epochs):
        ax.axvspan(0.5, drop_loss_epochs + 0.5, alpha=0.1, color='blue',
                   label='Drop active')

    # Plot 4: Track count vs GT (to see if drop helps prevent explosion)
    ax = axes[1, 1]
    if 'n_tracks' in loss_history and 'n_gt' in loss_history:
        ax.plot(epochs, loss_history['n_tracks'], 'b-', linewidth=2,
                label='Avg Tracks', marker='o', markersize=4)
        ax.plot(epochs, loss_history['n_gt'], 'r--', linewidth=2,
                label='Avg GT', marker='s', markersize=4)
        # Show ratio
        tracks = np.array(loss_history['n_tracks'])
        gt = np.array(loss_history['n_gt'])
        ratios = np.where(gt > 0, tracks / gt, 0)
        ax2 = ax.twinx()
        ax2.plot(epochs, ratios, 'g:', linewidth=1.5, alpha=0.7, label='Tracks/GT')
        ax2.set_ylabel('Ratio', color='green')
        ax2.axhline(y=1.0, color='green', linestyle='--', alpha=0.3)
        ax2.axhline(y=2.0, color='orange', linestyle='--', alpha=0.3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Count')
    ax.set_title('Track Count Evolution\n(Drop should prevent early explosion)')
    ax.legend(loc='upper left')
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    # Shade the drop loss active region
    if drop_loss_epochs < len(epochs):
        ax.axvspan(0.5, drop_loss_epochs + 0.5, alpha=0.1, color='blue')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_loss_history(
    loss_history: Dict[str, List[float]],
    output_path: Path,
    warmup_epochs: int = 5,
):
    """Plot training loss history with raw (solid) and weighted (dashed) lines."""
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(4, 2, figsize=(14, 18))

    epochs = range(1, len(loss_history.get('total', [])) + 1)

    def safe_log_data(data):
        return [max(v, 1e-8) for v in data]

    def _plot_raw_weighted(ax, raw_key, weighted_key, color, label):
        """Plot raw as solid and weighted as dashed on the same axes."""
        raw = loss_history.get(raw_key, [])
        wtd = loss_history.get(weighted_key, [])
        if raw:
            ax.plot(epochs, safe_log_data(raw), color=color, linestyle='-',
                    linewidth=1.5, label=f'{label} (raw)')
        if wtd:
            ax.plot(epochs, safe_log_data(wtd), color=color, linestyle='--',
                    linewidth=1.5, alpha=0.7, label=f'{label} (weighted)')

    # Total loss (log scale)
    ax = axes[0, 0]
    if 'total' in loss_history and loss_history['total']:
        ax.plot(epochs, safe_log_data(loss_history['total']), 'b-',
                linewidth=1.5, label='Total Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (log scale)')
    ax.set_title('Total Loss')
    ax.set_yscale('log')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')
    if warmup_epochs > 0 and warmup_epochs < len(epochs):
        ax.axvline(x=warmup_epochs + 0.5, color='gray', linestyle=':',
                   alpha=0.7, label='Warmup → TS')

    # DINO loss
    ax = axes[0, 1]
    _plot_raw_weighted(ax, 'dino', 'dino_w', 'tab:red', 'DINO')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (log scale)')
    ax.set_title('DINO Loss')
    ax.set_yscale('log')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    # Track loss
    ax = axes[1, 0]
    _plot_raw_weighted(ax, 'track', 'track_w', 'tab:cyan', 'Track')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (log scale)')
    ax.set_title('Track Loss')
    ax.set_yscale('log')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    # Count loss
    ax = axes[1, 1]
    _plot_raw_weighted(ax, 'count', 'count_w', 'tab:green', 'Count')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (log scale)')
    ax.set_title('Count Loss')
    ax.set_yscale('log')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    # Track statistics
    ax = axes[2, 0]
    if 'n_tracks' in loss_history:
        ax.plot(epochs, loss_history['n_tracks'], 'b-', label='Avg Tracks')
    if 'n_gt' in loss_history:
        ax.plot(epochs, loss_history['n_gt'], 'r--', label='Avg GT')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Count')
    ax.set_title('Track Statistics')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Detection statistics (tracked vs untracked)
    ax = axes[2, 1]
    if 'n_tracked_dets' in loss_history:
        ax.plot(epochs, loss_history['n_tracked_dets'], 'g-', label='Tracked Dets')
    if 'n_untracked_dets' in loss_history:
        ax.plot(epochs, loss_history['n_untracked_dets'], 'r-', label='Untracked Dets')
    # Also show total detections
    if 'n_tracked_dets' in loss_history and 'n_untracked_dets' in loss_history:
        total_dets = [t + u for t, u in zip(loss_history['n_tracked_dets'],
                                             loss_history['n_untracked_dets'])]
        ax.plot(epochs, total_dets, 'b--', alpha=0.5, label='Total Dets')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Count')
    ax.set_title('Detection Statistics')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    ax.grid(True, alpha=0.3)

    # All weighted losses overlaid for balance comparison
    ax = axes[3, 0]
    for key, color, label in [
        ('dino_w', 'tab:red', 'DINO'),
        ('track_w', 'tab:cyan', 'Track'),
        ('count_w', 'tab:green', 'Count'),
    ]:
        if key in loss_history and loss_history[key]:
            ax.plot(epochs, safe_log_data(loss_history[key]), color=color,
                    linewidth=1.5, label=label)
    if 'total' in loss_history and loss_history['total']:
        ax.plot(epochs, safe_log_data(loss_history['total']), color='black',
                linewidth=1.5, linestyle=':', alpha=0.6, label='Total')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (log scale)')
    ax.set_title('Weighted Losses (Balance Check)')
    ax.set_yscale('log')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    # Tracking efficiency and GT miss rate
    ax = axes[3, 1]
    if 'n_tracked_dets' in loss_history and 'n_untracked_dets' in loss_history:
        tracked = loss_history['n_tracked_dets']
        untracked = loss_history['n_untracked_dets']
        efficiency = []
        for t, u in zip(tracked, untracked):
            total = t + u
            efficiency.append(t / total * 100 if total > 0 else 0)
        ax.plot(epochs, efficiency, 'g-', linewidth=1.5, label='Tracking Efficiency')
    if 'gt_miss_pct' in loss_history:
        ax.plot(epochs, loss_history['gt_miss_pct'], 'r-', linewidth=1.5, label='GT Miss Rate')
    ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    ax.axhline(y=100, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Percentage (%)')
    ax.set_title('Tracking Quality')
    ax.set_ylim(-5, 105)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_tracker_uncertainty(
    loss_history: Dict[str, List[float]],
    output_path: Path,
    warmup_epochs: int = 0,
):
    """
    Plot tracker uncertainty metrics over epochs.

    Uncertainty indicators:
    - Confidence spread (std): higher std = more uncertain predictions
    - Tracked/untracked ratio: more untracked = more uncertainty
    - Track count error: further from GT = more uncertainty
    - High confidence ratio: lower ratio = more uncertainty
    """
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    epochs = list(range(1, len(loss_history.get('avg_matched_conf', [])) + 1))
    if not epochs:
        plt.close()
        return

    # 1. Confidence statistics over epochs
    ax = axes[0, 0]
    if 'avg_matched_conf' in loss_history and loss_history['avg_matched_conf']:
        ax.plot(epochs, loss_history['avg_matched_conf'], 'b-', linewidth=2,
                label='Mean Confidence', marker='o', markersize=3)
    if 'conf_std' in loss_history and loss_history['conf_std']:
        # Plot std as shaded region
        mean_conf = np.array(loss_history['avg_matched_conf'])
        std_conf = np.array(loss_history['conf_std'])
        ax.fill_between(epochs, mean_conf - std_conf, mean_conf + std_conf,
                        alpha=0.3, color='blue', label='±1 Std Dev')
    if 'high_conf_ratio' in loss_history and loss_history['high_conf_ratio']:
        ax2 = ax.twinx()
        ax2.plot(epochs, [r * 100 for r in loss_history['high_conf_ratio']],
                 'g--', linewidth=1.5, alpha=0.7, label='High Conf % (>0.5)')
        ax2.set_ylabel('High Confidence %', color='green')
        ax2.set_ylim(0, 100)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Confidence')
    ax.set_title('Detection Confidence Over Training\n(Higher = More Certain)')
    ax.set_ylim(0, 1)
    ax.legend(loc='lower left')
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if warmup_epochs > 0 and warmup_epochs < len(epochs):
        ax.axvline(x=warmup_epochs + 0.5, color='gray', linestyle=':', alpha=0.7)

    # 2. Tracked vs Untracked detections (uncertainty indicator)
    ax = axes[0, 1]
    if 'n_tracked_dets' in loss_history and 'n_untracked_dets' in loss_history:
        tracked = np.array(loss_history['n_tracked_dets'])
        untracked = np.array(loss_history['n_untracked_dets'])
        total = tracked + untracked

        # Stacked area plot
        ax.fill_between(epochs, 0, tracked, alpha=0.6, color='green', label='Tracked')
        ax.fill_between(epochs, tracked, total, alpha=0.6, color='red', label='Untracked')

        # Untracked ratio line on secondary axis
        ax2 = ax.twinx()
        untracked_ratio = np.where(total > 0, untracked / total * 100, 0)
        ax2.plot(epochs, untracked_ratio, 'k--', linewidth=2, label='Untracked %')
        ax2.set_ylabel('Untracked Ratio %', color='black')
        ax2.set_ylim(0, 100)

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Detection Count')
    ax.set_title('Tracked vs Untracked Detections\n(More Untracked = More Uncertainty)')
    ax.legend(loc='upper left')
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # 3. Track count error (absolute deviation from GT)
    ax = axes[0, 2]
    if 'n_tracks' in loss_history and 'n_gt' in loss_history:
        tracks = np.array(loss_history['n_tracks'])
        gt = np.array(loss_history['n_gt'])
        count_error = tracks - gt
        abs_error = np.abs(count_error)

        # Plot error with color by sign
        colors = ['red' if e > 0 else 'blue' for e in count_error]
        ax.bar(epochs, count_error, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1)

        # Moving average of absolute error
        if len(abs_error) >= 3:
            window = min(5, len(abs_error))
            ma_error = np.convolve(abs_error, np.ones(window)/window, mode='valid')
            ma_epochs = range(window, len(epochs) + 1)
            ax2 = ax.twinx()
            ax2.plot(ma_epochs, ma_error, 'k-', linewidth=2, alpha=0.7, label=f'MA({window}) |Error|')
            ax2.set_ylabel('Smoothed |Error|')
            ax2.legend(loc='upper right')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Track Count Error (Pred - GT)')
    ax.set_title('Track Count Error\n(Red=Over, Blue=Under)')
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # 4. Uncertainty score (composite metric)
    ax = axes[1, 0]
    uncertainty_scores = []
    if (loss_history.get('avg_matched_conf') and
        loss_history.get('n_tracked_dets') and
        loss_history.get('n_untracked_dets') and
        loss_history.get('n_tracks') and
        loss_history.get('n_gt')):

        for i in range(len(epochs)):
            # Components of uncertainty (normalized to 0-1)
            conf_uncertainty = 1 - loss_history['avg_matched_conf'][i]  # Lower conf = higher uncertainty

            tracked = loss_history['n_tracked_dets'][i]
            untracked = loss_history['n_untracked_dets'][i]
            total = tracked + untracked
            untracked_uncertainty = untracked / total if total > 0 else 0.5

            gt = loss_history['n_gt'][i]
            tracks = loss_history['n_tracks'][i]
            count_error = abs(tracks - gt) / max(gt, 1)
            count_uncertainty = min(count_error, 1.0)  # Cap at 1.0

            # Weighted combination
            uncertainty = (
                0.4 * conf_uncertainty +
                0.3 * untracked_uncertainty +
                0.3 * count_uncertainty
            )
            uncertainty_scores.append(uncertainty)

        ax.plot(epochs, uncertainty_scores, 'purple', linewidth=2, marker='o', markersize=4)
        ax.fill_between(epochs, 0, uncertainty_scores, alpha=0.3, color='purple')

        # Trend line
        if len(uncertainty_scores) >= 3:
            z = np.polyfit(epochs, uncertainty_scores, 1)
            p = np.poly1d(z)
            ax.plot(epochs, p(epochs), 'k--', linewidth=1.5, alpha=0.7, label='Trend')
            trend_dir = "↓ Decreasing" if z[0] < 0 else "↑ Increasing"
            ax.text(0.95, 0.95, trend_dir, transform=ax.transAxes, ha='right', va='top',
                    fontsize=10, fontweight='bold',
                    color='green' if z[0] < 0 else 'red')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Uncertainty Score')
    ax.set_title('Composite Tracker Uncertainty\n(0.4×conf + 0.3×untracked + 0.3×count_err)')
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if warmup_epochs > 0 and warmup_epochs < len(epochs):
        ax.axvline(x=warmup_epochs + 0.5, color='gray', linestyle=':', alpha=0.7)

    # 5. Confidence distribution evolution (heatmap-like)
    ax = axes[1, 1]
    if 'conf_histogram' in loss_history and loss_history['conf_histogram']:
        # conf_histogram is list of (epoch, histogram_bins, histogram_counts)
        hist_data = loss_history['conf_histogram']
        if hist_data:
            # Create 2D array for heatmap
            n_bins = len(hist_data[0][1]) if hist_data else 10
            heatmap = np.zeros((n_bins, len(hist_data)))
            for i, (ep, bins, counts) in enumerate(hist_data):
                if len(counts) == n_bins:
                    heatmap[:, i] = counts / max(counts.sum(), 1)  # Normalize

            im = ax.imshow(heatmap, aspect='auto', origin='lower', cmap='YlOrRd',
                          extent=[0.5, len(hist_data)+0.5, 0, 1])
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Confidence')
            ax.set_title('Confidence Distribution Evolution')
            plt.colorbar(im, ax=ax, label='Density')
    else:
        ax.text(0.5, 0.5, 'No histogram data\ncollected', transform=ax.transAxes,
                ha='center', va='center', fontsize=12)
        ax.set_title('Confidence Distribution Evolution')

    # 6. Summary statistics table
    ax = axes[1, 2]
    ax.axis('off')

    if epochs:
        # Compute summary statistics
        stats_text = "Tracker Uncertainty Summary\n" + "="*35 + "\n\n"

        if loss_history.get('avg_matched_conf'):
            conf = loss_history['avg_matched_conf']
            stats_text += f"Confidence:\n"
            stats_text += f"  Start: {conf[0]:.3f}\n"
            stats_text += f"  End:   {conf[-1]:.3f}\n"
            stats_text += f"  Δ:     {conf[-1] - conf[0]:+.3f}\n\n"

        if loss_history.get('n_tracks') and loss_history.get('n_gt'):
            tracks = np.array(loss_history['n_tracks'])
            gt = np.array(loss_history['n_gt'])
            errors = tracks - gt
            stats_text += f"Track Count Error:\n"
            stats_text += f"  Mean:  {errors.mean():+.2f}\n"
            stats_text += f"  Std:   {errors.std():.2f}\n"
            stats_text += f"  Final: {errors[-1]:+.2f}\n\n"

        if loss_history.get('n_tracked_dets') and loss_history.get('n_untracked_dets'):
            tracked = np.array(loss_history['n_tracked_dets'])
            untracked = np.array(loss_history['n_untracked_dets'])
            total = tracked + untracked
            ratios = np.where(total > 0, tracked / total, 0)
            stats_text += f"Tracked Ratio:\n"
            stats_text += f"  Start: {ratios[0]*100:.1f}%\n"
            stats_text += f"  End:   {ratios[-1]*100:.1f}%\n"
            stats_text += f"  Δ:     {(ratios[-1] - ratios[0])*100:+.1f}%\n\n"

        if uncertainty_scores:
            stats_text += f"Composite Uncertainty:\n"
            stats_text += f"  Start: {uncertainty_scores[0]:.3f}\n"
            stats_text += f"  End:   {uncertainty_scores[-1]:.3f}\n"
            stats_text += f"  Δ:     {uncertainty_scores[-1] - uncertainty_scores[0]:+.3f}\n"

        ax.text(0.1, 0.9, stats_text, transform=ax.transAxes,
                fontfamily='monospace', fontsize=10, va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle('Tracker Uncertainty Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved tracker uncertainty plot to {output_path}")


def plot_per_clip_uncertainty(
    clip_stats: Dict[str, Dict[str, List[float]]],
    clip_fish_counts: Dict[str, int],
    output_path: Path,
    epoch: int = -1,
):
    """
    Plot tracker uncertainty metrics per clip.

    Shows which clips have higher uncertainty and may need attention.
    """
    if not clip_stats:
        return

    n_clips = len(clip_stats)
    if n_clips == 0:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    clip_names = list(clip_stats.keys())
    # Truncate clip names for readability
    short_names = [name[:20] + '...' if len(name) > 20 else name for name in clip_names]
    x = np.arange(len(clip_names))

    # Get final (or specified) epoch values for each clip
    def get_final_value(stats, key, default=0):
        if key in stats and stats[key]:
            idx = epoch if epoch >= 0 and epoch < len(stats[key]) else -1
            return stats[key][idx]
        return default

    # 1. Confidence by clip
    ax = axes[0, 0]
    confs = [get_final_value(clip_stats[c], 'avg_confidence', 0.5) for c in clip_names]
    colors = ['red' if c < 0.3 else 'orange' if c < 0.5 else 'green' for c in confs]
    ax.barh(x, confs, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
    ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, label='0.5 threshold')
    ax.set_yticks(x)
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_xlabel('Average Confidence')
    ax.set_xlim(0, 1)
    ax.set_title('Detection Confidence by Clip')
    ax.invert_yaxis()

    # 2. Track count error by clip
    ax = axes[0, 1]
    track_errors = []
    for c in clip_names:
        n_tracks = get_final_value(clip_stats[c], 'n_tracks', 0)
        gt_count = clip_fish_counts.get(c, 0)
        error = n_tracks - gt_count if gt_count > 0 else 0
        track_errors.append(error)

    colors = ['red' if e > 0 else 'blue' if e < 0 else 'green' for e in track_errors]
    ax.barh(x, track_errors, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
    ax.set_yticks(x)
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_xlabel('Track Count Error (Pred - GT)')
    ax.set_title('Track Count Error by Clip\n(Red=Over, Blue=Under)')
    ax.invert_yaxis()

    # 3. Detections per frame by clip
    ax = axes[1, 0]
    dets = [get_final_value(clip_stats[c], 'n_detections', 0) for c in clip_names]
    ax.barh(x, dets, color='steelblue', alpha=0.7, edgecolor='black', linewidth=0.5)
    ax.set_yticks(x)
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_xlabel('Avg Detections per Frame')
    ax.set_title('Detection Density by Clip')
    ax.invert_yaxis()

    # 4. Composite uncertainty by clip
    ax = axes[1, 1]
    uncertainties = []
    for c in clip_names:
        conf = get_final_value(clip_stats[c], 'avg_confidence', 0.5)
        n_tracks = get_final_value(clip_stats[c], 'n_tracks', 0)
        gt_count = clip_fish_counts.get(c, 1)

        conf_uncertainty = 1 - conf
        count_error = abs(n_tracks - gt_count) / max(gt_count, 1)
        count_uncertainty = min(count_error, 1.0)

        uncertainty = 0.5 * conf_uncertainty + 0.5 * count_uncertainty
        uncertainties.append(uncertainty)

    # Sort by uncertainty
    sorted_indices = np.argsort(uncertainties)[::-1]
    sorted_names = [short_names[i] for i in sorted_indices]
    sorted_uncertainties = [uncertainties[i] for i in sorted_indices]

    colors = ['darkred' if u > 0.6 else 'orange' if u > 0.4 else 'green' for u in sorted_uncertainties]
    ax.barh(range(len(sorted_names)), sorted_uncertainties, color=colors,
            alpha=0.7, edgecolor='black', linewidth=0.5)
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names, fontsize=8)
    ax.set_xlabel('Uncertainty Score')
    ax.set_xlim(0, 1)
    ax.set_title('Composite Uncertainty by Clip\n(Sorted, Higher = More Uncertain)')
    ax.axvline(x=0.4, color='orange', linestyle='--', alpha=0.5)
    ax.axvline(x=0.6, color='red', linestyle='--', alpha=0.5)

    epoch_str = f"Epoch {epoch}" if epoch >= 0 else "Final Epoch"
    plt.suptitle(f'Per-Clip Tracker Uncertainty ({epoch_str})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved per-clip uncertainty plot to {output_path}")


# =============================================================================
# Comprehensive Diagnostic Analyses
# =============================================================================

class DiagnosticCollector:
    """Collects diagnostic data across epochs for comprehensive analysis."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all collected data."""
        # Per-detection data (for confidence calibration, FP analysis)
        self.all_detections = []  # List of dicts with detection info

        # Per-epoch aggregates
        self.epoch_score_histograms = []  # Score distributions per epoch
        self.epoch_iou_distributions = []  # IoU of matches per epoch

        # Track-level data
        self.track_data = []  # Track fragmentation info

        # Spatial data for heatmaps
        self.fp_locations = []  # (x, y) of false positives
        self.tp_locations = []  # (x, y) of true positives
        self.fn_locations = []  # (x, y) of false negatives (missed GT)

    def add_frame_detections(
        self,
        pred_boxes: np.ndarray,  # [N, 4] xyxy in image_size coords
        pred_scores: np.ndarray,  # [N]
        gt_boxes: np.ndarray,  # [M, 4] xyxy in image_size coords
        image_size: int,
        frame_idx: int,
        clip_name: str,
        epoch: int,
        iou_threshold: float = 0.3,
    ):
        """Add detections from a single frame for analysis."""
        if len(pred_boxes) == 0 and len(gt_boxes) == 0:
            return

        # Normalize coordinates to [0, 1] for spatial analysis

        # Match predictions to GT using IoU
        matched_pred = set()
        matched_gt = set()
        match_ious = []

        if len(pred_boxes) > 0 and len(gt_boxes) > 0:
            from torchvision.ops import box_iou as box_iou_fn
            pred_tensor = torch.from_numpy(np.array(pred_boxes, dtype=np.float32))
            gt_tensor = torch.from_numpy(np.array(gt_boxes, dtype=np.float32))
            iou_matrix = box_iou_fn(pred_tensor, gt_tensor).numpy()

            # Greedy matching (highest IoU first)
            while True:
                if iou_matrix.size == 0:
                    break
                max_iou = iou_matrix.max()
                if max_iou < iou_threshold:
                    break
                pred_idx, gt_idx = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
                matched_pred.add(pred_idx)
                matched_gt.add(gt_idx)
                match_ious.append(max_iou)
                iou_matrix[pred_idx, :] = -1
                iou_matrix[:, gt_idx] = -1

        # Record true positives
        for pred_idx in matched_pred:
            box = pred_boxes[pred_idx]
            center_x = (box[0] + box[2]) / 2 / image_size
            center_y = (box[1] + box[3]) / 2 / image_size
            self.tp_locations.append((center_x, center_y, epoch))
            self.all_detections.append({
                'type': 'TP',
                'score': pred_scores[pred_idx],
                'epoch': epoch,
                'frame': frame_idx,
                'clip': clip_name,
                'x': center_x,
                'y': center_y,
            })

        # Record false positives (unmatched predictions)
        for pred_idx in range(len(pred_boxes)):
            if pred_idx not in matched_pred:
                box = pred_boxes[pred_idx]
                center_x = (box[0] + box[2]) / 2 / image_size
                center_y = (box[1] + box[3]) / 2 / image_size
                self.fp_locations.append((center_x, center_y, epoch))
                self.all_detections.append({
                    'type': 'FP',
                    'score': pred_scores[pred_idx],
                    'epoch': epoch,
                    'frame': frame_idx,
                    'clip': clip_name,
                    'x': center_x,
                    'y': center_y,
                })

        # Record false negatives (unmatched GT)
        for gt_idx in range(len(gt_boxes)):
            if gt_idx not in matched_gt:
                box = gt_boxes[gt_idx]
                center_x = (box[0] + box[2]) / 2 / image_size
                center_y = (box[1] + box[3]) / 2 / image_size
                self.fn_locations.append((center_x, center_y, epoch))

        # Store IoUs for this frame
        if match_ious:
            self.epoch_iou_distributions.extend([(iou, epoch) for iou in match_ious])

    def add_epoch_scores(self, all_scores: List[float], epoch: int):
        """Add all detection scores for an epoch."""
        self.epoch_score_histograms.append((epoch, all_scores))

    def add_track_info(
        self,
        pred_track_lengths: List[int],
        gt_track_lengths: List[int],
        n_pred_tracks: int,
        n_gt_tracks: int,
        epoch: int,
        clip_name: str,
    ):
        """Add track fragmentation info for a clip."""
        self.track_data.append({
            'epoch': epoch,
            'clip': clip_name,
            'n_pred_tracks': n_pred_tracks,
            'n_gt_tracks': n_gt_tracks,
            'pred_track_lengths': pred_track_lengths,
            'gt_track_lengths': gt_track_lengths,
            'fragmentation_ratio': n_pred_tracks / max(n_gt_tracks, 1),
        })


def plot_confidence_calibration(
    diagnostics: DiagnosticCollector,
    output_path: Path,
    n_bins: int = 10,
):
    """
    Plot confidence calibration: are high-confidence predictions actually correct?

    A well-calibrated model should have accuracy ≈ confidence for each bin.
    """
    import matplotlib.pyplot as plt

    if not diagnostics.all_detections:
        return

    # Get latest epoch's data
    epochs = set(d['epoch'] for d in diagnostics.all_detections)
    if not epochs:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Calibration curve for latest epoch
    ax = axes[0]
    latest_epoch = max(epochs)
    latest_dets = [d for d in diagnostics.all_detections if d['epoch'] == latest_epoch]

    if latest_dets:
        # Bin by confidence
        bins = np.linspace(0, 1, n_bins + 1)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_accuracies = []
        bin_counts = []

        for i in range(n_bins):
            bin_dets = [d for d in latest_dets if bins[i] <= d['score'] < bins[i+1]]
            if bin_dets:
                accuracy = sum(1 for d in bin_dets if d['type'] == 'TP') / len(bin_dets)
                bin_accuracies.append(accuracy)
                bin_counts.append(len(bin_dets))
            else:
                bin_accuracies.append(np.nan)
                bin_counts.append(0)

        # Plot calibration curve
        ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration', alpha=0.5)
        ax.bar(bin_centers, bin_accuracies, width=0.08, alpha=0.7, label='Actual accuracy')
        ax.set_xlabel('Confidence')
        ax.set_ylabel('Accuracy (TP rate)')
        ax.set_title(f'Confidence Calibration (Epoch {latest_epoch})')
        ax.legend()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)

    # Plot 2: Calibration over epochs
    ax = axes[1]
    epoch_calibration = []
    for epoch in sorted(epochs):
        epoch_dets = [d for d in diagnostics.all_detections if d['epoch'] == epoch]
        if not epoch_dets:
            continue
        # Compute Expected Calibration Error (ECE)
        bins = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        total = len(epoch_dets)
        for i in range(n_bins):
            bin_dets = [d for d in epoch_dets if bins[i] <= d['score'] < bins[i+1]]
            if bin_dets:
                bin_conf = np.mean([d['score'] for d in bin_dets])
                bin_acc = sum(1 for d in bin_dets if d['type'] == 'TP') / len(bin_dets)
                ece += len(bin_dets) / total * abs(bin_acc - bin_conf)
        epoch_calibration.append((epoch, ece))

    if epoch_calibration:
        epochs_list, ece_list = zip(*epoch_calibration)
        ax.plot(epochs_list, ece_list, 'b-', marker='o', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Expected Calibration Error (ECE)')
        ax.set_title('Calibration Error Over Epochs\n(Lower is better)')
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_fp_spatial_heatmap(
    diagnostics: DiagnosticCollector,
    output_path: Path,
    grid_size: int = 20,
):
    """
    Plot spatial heatmap of false positives.

    Shows where in the image FPs tend to occur (edges, center, etc.)
    """
    import matplotlib.pyplot as plt

    if not diagnostics.fp_locations:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Get latest epoch
    epochs = set(loc[2] for loc in diagnostics.fp_locations)
    latest_epoch = max(epochs) if epochs else 0

    for ax_idx, (title, locations) in enumerate([
        ('False Positives', [(x, y) for x, y, e in diagnostics.fp_locations if e == latest_epoch]),
        ('True Positives', [(x, y) for x, y, e in diagnostics.tp_locations if e == latest_epoch]),
        ('False Negatives (Missed GT)', [(x, y) for x, y, e in diagnostics.fn_locations if e == latest_epoch]),
    ]):
        ax = axes[ax_idx]

        if not locations:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{title} (Epoch {latest_epoch})')
            continue

        # Create 2D histogram
        x_coords = [loc[0] for loc in locations]
        y_coords = [loc[1] for loc in locations]

        heatmap, xedges, yedges = np.histogram2d(
            x_coords, y_coords, bins=grid_size, range=[[0, 1], [0, 1]]
        )

        # Plot heatmap
        im = ax.imshow(
            heatmap.T, origin='lower', extent=[0, 1, 0, 1],
            cmap='hot', aspect='equal'
        )
        plt.colorbar(im, ax=ax, label='Count')
        ax.set_xlabel('X (normalized)')
        ax.set_ylabel('Y (normalized)')
        ax.set_title(f'{title} (Epoch {latest_epoch}, n={len(locations)})')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_score_histogram_over_epochs(
    diagnostics: DiagnosticCollector,
    output_path: Path,
):
    """
    Plot detection score histograms over epochs.

    Shows how the score distribution evolves during training.
    """
    import matplotlib.pyplot as plt

    if not diagnostics.epoch_score_histograms:
        return

    n_epochs = len(diagnostics.epoch_score_histograms)
    n_cols = min(5, n_epochs)
    n_rows = (n_epochs + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)

    for idx, (epoch, scores) in enumerate(diagnostics.epoch_score_histograms):
        row, col = idx // n_cols, idx % n_cols
        ax = axes[row, col]

        if scores:
            ax.hist(scores, bins=20, range=(0, 1), alpha=0.7, color='blue', edgecolor='black')
            ax.axvline(x=np.mean(scores), color='red', linestyle='--', label=f'Mean: {np.mean(scores):.2f}')
            ax.axvline(x=np.median(scores), color='green', linestyle='--', label=f'Median: {np.median(scores):.2f}')
        ax.set_xlabel('Score')
        ax.set_ylabel('Count')
        ax.set_title(f'Epoch {epoch}')
        ax.set_xlim(0, 1)
        ax.legend(fontsize=6)

    # Hide empty subplots
    for idx in range(n_epochs, n_rows * n_cols):
        row, col = idx // n_cols, idx % n_cols
        axes[row, col].axis('off')

    plt.suptitle('Detection Score Distribution Over Epochs', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_track_fragmentation(
    diagnostics: DiagnosticCollector,
    output_path: Path,
):
    """
    Plot track fragmentation analysis.

    Shows:
    - Ratio of predicted tracks to GT tracks (should be ~1)
    - Track length distributions
    """
    import matplotlib.pyplot as plt

    if not diagnostics.track_data:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Group by epoch
    epochs = sorted(set(d['epoch'] for d in diagnostics.track_data))

    # Plot 1: Fragmentation ratio over epochs
    ax = axes[0, 0]
    epoch_frag_ratios = []
    for epoch in epochs:
        epoch_data = [d for d in diagnostics.track_data if d['epoch'] == epoch]
        ratios = [d['fragmentation_ratio'] for d in epoch_data]
        epoch_frag_ratios.append((epoch, np.mean(ratios), np.std(ratios)))

    if epoch_frag_ratios:
        epochs_list, means, stds = zip(*epoch_frag_ratios)
        ax.errorbar(epochs_list, means, yerr=stds, fmt='o-', capsize=3)
        ax.axhline(y=1.0, color='green', linestyle='--', label='Ideal (1.0)')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Pred Tracks / GT Tracks')
        ax.set_title('Track Fragmentation Ratio')
        ax.legend()
        ax.grid(alpha=0.3)

    # Plot 2: Predicted vs GT track counts
    ax = axes[0, 1]
    for epoch in epochs[-3:]:  # Last 3 epochs
        epoch_data = [d for d in diagnostics.track_data if d['epoch'] == epoch]
        pred_counts = [d['n_pred_tracks'] for d in epoch_data]
        gt_counts = [d['n_gt_tracks'] for d in epoch_data]
        ax.scatter(gt_counts, pred_counts, alpha=0.5, label=f'Epoch {epoch}')
    max_val = max(
        max([d['n_pred_tracks'] for d in diagnostics.track_data], default=1),
        max([d['n_gt_tracks'] for d in diagnostics.track_data], default=1)
    )
    ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.5, label='y=x')
    ax.set_xlabel('GT Track Count')
    ax.set_ylabel('Predicted Track Count')
    ax.set_title('Predicted vs GT Track Counts')
    ax.legend()
    ax.grid(alpha=0.3)

    # Plot 3: Track length distribution (latest epoch)
    ax = axes[1, 0]
    latest_epoch = max(epochs)
    latest_data = [d for d in diagnostics.track_data if d['epoch'] == latest_epoch]
    all_pred_lengths = []
    all_gt_lengths = []
    for d in latest_data:
        all_pred_lengths.extend(d['pred_track_lengths'])
        all_gt_lengths.extend(d['gt_track_lengths'])

    if all_pred_lengths or all_gt_lengths:
        bins = np.linspace(0, max(max(all_pred_lengths, default=1), max(all_gt_lengths, default=1)) + 5, 20)
        if all_pred_lengths:
            ax.hist(all_pred_lengths, bins=bins, alpha=0.5, label=f'Predicted (n={len(all_pred_lengths)})', color='blue')
        if all_gt_lengths:
            ax.hist(all_gt_lengths, bins=bins, alpha=0.5, label=f'GT (n={len(all_gt_lengths)})', color='green')
        ax.set_xlabel('Track Length (frames)')
        ax.set_ylabel('Count')
        ax.set_title(f'Track Length Distribution (Epoch {latest_epoch})')
        ax.legend()
        ax.grid(alpha=0.3)

    # Plot 4: Average track length over epochs
    ax = axes[1, 1]
    epoch_avg_lengths = []
    for epoch in epochs:
        epoch_data = [d for d in diagnostics.track_data if d['epoch'] == epoch]
        all_pred = []
        all_gt = []
        for d in epoch_data:
            all_pred.extend(d['pred_track_lengths'])
            all_gt.extend(d['gt_track_lengths'])
        pred_avg = np.mean(all_pred) if all_pred else 0
        gt_avg = np.mean(all_gt) if all_gt else 0
        epoch_avg_lengths.append((epoch, pred_avg, gt_avg))

    if epoch_avg_lengths:
        epochs_list, pred_avgs, gt_avgs = zip(*epoch_avg_lengths)
        ax.plot(epochs_list, pred_avgs, 'b-o', label='Predicted')
        ax.plot(epochs_list, gt_avgs, 'g--s', label='GT')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Average Track Length')
        ax.set_title('Average Track Length Over Epochs')
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_box_quality(
    diagnostics: DiagnosticCollector,
    output_path: Path,
):
    """
    Plot box quality analysis.

    Shows:
    - IoU distribution of matched predictions
    - Box size analysis
    """
    import matplotlib.pyplot as plt

    if not diagnostics.epoch_iou_distributions:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Group IoUs by epoch
    epochs = sorted(set(iou[1] for iou in diagnostics.epoch_iou_distributions))

    # Plot 1: IoU distribution for latest epoch
    ax = axes[0]
    latest_epoch = max(epochs)
    latest_ious = [iou for iou, e in diagnostics.epoch_iou_distributions if e == latest_epoch]

    if latest_ious:
        ax.hist(latest_ious, bins=20, range=(0, 1), alpha=0.7, color='blue', edgecolor='black')
        ax.axvline(x=np.mean(latest_ious), color='red', linestyle='--',
                   label=f'Mean: {np.mean(latest_ious):.2f}')
        ax.axvline(x=np.median(latest_ious), color='green', linestyle='--',
                   label=f'Median: {np.median(latest_ious):.2f}')
        ax.set_xlabel('IoU')
        ax.set_ylabel('Count')
        ax.set_title(f'IoU Distribution of Matches (Epoch {latest_epoch})')
        ax.legend()
        ax.grid(alpha=0.3)

    # Plot 2: Mean IoU over epochs
    ax = axes[1]
    epoch_mean_ious = []
    for epoch in epochs:
        epoch_ious = [iou for iou, e in diagnostics.epoch_iou_distributions if e == epoch]
        if epoch_ious:
            epoch_mean_ious.append((epoch, np.mean(epoch_ious), np.std(epoch_ious)))

    if epoch_mean_ious:
        epochs_list, means, stds = zip(*epoch_mean_ious)
        ax.errorbar(epochs_list, means, yerr=stds, fmt='o-', capsize=3, color='blue')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Mean IoU')
        ax.set_title('Mean IoU of Matches Over Epochs')
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_fp_analysis(
    diagnostics: DiagnosticCollector,
    output_path: Path,
):
    """
    Comprehensive false positive analysis.

    Shows:
    - FP score distribution vs TP score distribution
    - FP rate over epochs
    - Temporal pattern of FPs (which frames have more FPs)
    """
    import matplotlib.pyplot as plt

    if not diagnostics.all_detections:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    epochs = sorted(set(d['epoch'] for d in diagnostics.all_detections))
    latest_epoch = max(epochs) if epochs else 0

    # Plot 1: Score distribution - TP vs FP
    ax = axes[0, 0]
    latest_dets = [d for d in diagnostics.all_detections if d['epoch'] == latest_epoch]
    tp_scores = [d['score'] for d in latest_dets if d['type'] == 'TP']
    fp_scores = [d['score'] for d in latest_dets if d['type'] == 'FP']

    if tp_scores or fp_scores:
        bins = np.linspace(0, 1, 21)
        if tp_scores:
            ax.hist(tp_scores, bins=bins, alpha=0.5, label=f'TP (n={len(tp_scores)})', color='green')
        if fp_scores:
            ax.hist(fp_scores, bins=bins, alpha=0.5, label=f'FP (n={len(fp_scores)})', color='red')
        ax.set_xlabel('Score')
        ax.set_ylabel('Count')
        ax.set_title(f'Score Distribution: TP vs FP (Epoch {latest_epoch})')
        ax.legend()
        ax.grid(alpha=0.3)

    # Plot 2: FP rate over epochs
    ax = axes[0, 1]
    epoch_fp_rates = []
    for epoch in epochs:
        epoch_dets = [d for d in diagnostics.all_detections if d['epoch'] == epoch]
        if epoch_dets:
            fp_rate = sum(1 for d in epoch_dets if d['type'] == 'FP') / len(epoch_dets)
            epoch_fp_rates.append((epoch, fp_rate))

    if epoch_fp_rates:
        epochs_list, fp_rates = zip(*epoch_fp_rates)
        ax.plot(epochs_list, fp_rates, 'r-o', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('FP Rate')
        ax.set_title('False Positive Rate Over Epochs')
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)

    # Plot 3: Temporal pattern (FP rate by frame index)
    ax = axes[1, 0]
    latest_dets = [d for d in diagnostics.all_detections if d['epoch'] == latest_epoch]
    if latest_dets:
        frame_fp_counts = defaultdict(lambda: {'fp': 0, 'total': 0})
        for d in latest_dets:
            frame_idx = d['frame']
            frame_fp_counts[frame_idx]['total'] += 1
            if d['type'] == 'FP':
                frame_fp_counts[frame_idx]['fp'] += 1

        frames = sorted(frame_fp_counts.keys())
        fp_rates_by_frame = [
            frame_fp_counts[f]['fp'] / max(frame_fp_counts[f]['total'], 1)
            for f in frames
        ]
        ax.plot(frames, fp_rates_by_frame, 'r-', alpha=0.7)
        ax.set_xlabel('Frame Index')
        ax.set_ylabel('FP Rate')
        ax.set_title(f'FP Rate by Frame (Epoch {latest_epoch})')
        ax.grid(alpha=0.3)

    # Plot 4: Mean FP score vs Mean TP score over epochs
    ax = axes[1, 1]
    epoch_scores = []
    for epoch in epochs:
        epoch_dets = [d for d in diagnostics.all_detections if d['epoch'] == epoch]
        tp_s = [d['score'] for d in epoch_dets if d['type'] == 'TP']
        fp_s = [d['score'] for d in epoch_dets if d['type'] == 'FP']
        if tp_s or fp_s:
            epoch_scores.append((
                epoch,
                np.mean(tp_s) if tp_s else 0,
                np.mean(fp_s) if fp_s else 0
            ))

    if epoch_scores:
        epochs_list, tp_means, fp_means = zip(*epoch_scores)
        ax.plot(epochs_list, tp_means, 'g-o', label='Mean TP Score')
        ax.plot(epochs_list, fp_means, 'r-s', label='Mean FP Score')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Mean Score')
        ax.set_title('Mean Scores: TP vs FP Over Epochs')
        ax.legend()
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_miss_analysis(
    diagnostics: DiagnosticCollector,
    output_path: Path,
):
    """
    Analyze missed detections (false negatives).

    Shows:
    - Miss rate over epochs
    - Spatial distribution of misses
    - Miss rate by frame position
    """
    import matplotlib.pyplot as plt

    if not diagnostics.fn_locations:
        # No misses - that's good!
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    epochs = sorted(set(loc[2] for loc in diagnostics.fn_locations))

    # Plot 1: Miss count over epochs
    ax = axes[0]
    epoch_miss_counts = []
    for epoch in epochs:
        count = sum(1 for loc in diagnostics.fn_locations if loc[2] == epoch)
        epoch_miss_counts.append((epoch, count))

    if epoch_miss_counts:
        epochs_list, counts = zip(*epoch_miss_counts)
        ax.bar(epochs_list, counts, color='red', alpha=0.7)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Miss Count')
        ax.set_title('False Negatives (Missed GT) Over Epochs')
        ax.grid(alpha=0.3, axis='y')

    # Plot 2: Spatial distribution of misses (latest epoch)
    ax = axes[1]
    latest_epoch = max(epochs)
    latest_misses = [(x, y) for x, y, e in diagnostics.fn_locations if e == latest_epoch]

    if latest_misses:
        x_coords, y_coords = zip(*latest_misses)
        heatmap, xedges, yedges = np.histogram2d(
            x_coords, y_coords, bins=15, range=[[0, 1], [0, 1]]
        )
        im = ax.imshow(heatmap.T, origin='lower', extent=[0, 1, 0, 1], cmap='Reds', aspect='equal')
        plt.colorbar(im, ax=ax, label='Count')
        ax.set_xlabel('X (normalized)')
        ax.set_ylabel('Y (normalized)')
        ax.set_title(f'Spatial Distribution of Misses (Epoch {latest_epoch})')

    # Plot 3: Miss positions (scatter)
    ax = axes[2]
    if latest_misses:
        x_coords, y_coords = zip(*latest_misses)
        ax.scatter(x_coords, y_coords, c='red', alpha=0.5, s=20)
        ax.set_xlabel('X (normalized)')
        ax.set_ylabel('Y (normalized)')
        ax.set_title(f'Miss Locations (Epoch {latest_epoch}, n={len(latest_misses)})')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_all_diagnostics(
    diagnostics: DiagnosticCollector,
    output_dir: Path,
):
    """Save all diagnostic plots to the output directory."""
    output_dir = Path(output_dir)
    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    print("  Saving diagnostic plots...")

    try:
        plot_confidence_calibration(diagnostics, diag_dir / "confidence_calibration.png")
    except Exception as e:
        print(f"    [Warning] Could not save confidence calibration: {e}")

    try:
        plot_fp_spatial_heatmap(diagnostics, diag_dir / "spatial_heatmaps.png")
    except Exception as e:
        print(f"    [Warning] Could not save spatial heatmaps: {e}")

    try:
        plot_score_histogram_over_epochs(diagnostics, diag_dir / "score_histograms.png")
    except Exception as e:
        print(f"    [Warning] Could not save score histograms: {e}")

    try:
        plot_track_fragmentation(diagnostics, diag_dir / "track_fragmentation.png")
    except Exception as e:
        print(f"    [Warning] Could not save track fragmentation: {e}")

    try:
        plot_box_quality(diagnostics, diag_dir / "box_quality.png")
    except Exception as e:
        print(f"    [Warning] Could not save box quality: {e}")

    try:
        plot_fp_analysis(diagnostics, diag_dir / "fp_analysis.png")
    except Exception as e:
        print(f"    [Warning] Could not save FP analysis: {e}")

    try:
        plot_miss_analysis(diagnostics, diag_dir / "miss_analysis.png")
    except Exception as e:
        print(f"    [Warning] Could not save miss analysis: {e}")

    print(f"  Diagnostic plots saved to {diag_dir}")


def compute_gradient_stats(lora_params: List[torch.nn.Parameter]) -> Dict[str, float]:
    """Compute aggregate gradient statistics over LoRA parameters."""
    grads = [p.grad.detach() for p in lora_params if p.grad is not None]
    if not grads:
        return {"norm": 0.0, "abs_mean": 0.0, "abs_max": 0.0}

    total_sq = 0.0
    total_abs = 0.0
    total_count = 0
    max_abs = 0.0

    for g in grads:
        g_float = g.float()
        total_sq += torch.sum(g_float * g_float).item()
        abs_g = g_float.abs()
        total_abs += abs_g.sum().item()
        total_count += abs_g.numel()
        max_abs = max(max_abs, abs_g.max().item())

    grad_norm = float(np.sqrt(total_sq))
    grad_abs_mean = total_abs / max(total_count, 1)
    return {"norm": grad_norm, "abs_mean": grad_abs_mean, "abs_max": max_abs}


def compute_per_layer_lora_grad_stats(model: nn.Module) -> Dict[str, float]:
    """
    Compute gradient statistics per LoRA layer.

    This helps identify which layers are learning vs dead/inactive.
    Returns dict mapping layer name -> gradient norm.
    """
    layer_stats = {}
    for name, module in model.named_modules():
        if hasattr(module, 'lora_A') and hasattr(module, 'lora_B'):
            grad_norm = 0.0
            if module.lora_A.grad is not None:
                grad_norm += module.lora_A.grad.norm().item()
            if module.lora_B.grad is not None:
                grad_norm += module.lora_B.grad.norm().item()
            if grad_norm > 0:
                # Simplify name for readability
                short_name = name.replace('module.', '').replace('.wrapped_module', '')
                layer_stats[short_name] = grad_norm
    return layer_stats


def compute_track_quality_metrics(tracker) -> Dict[str, float]:
    """
    Compute track quality metrics that don't require ground truth.

    Returns:
        - avg_track_length: Average number of frames per track
        - max_track_length: Longest track
        - fragmentation_rate: Ratio of short tracks (< 3 frames) to total
        - n_total_tracks: Total number of tracks created
        - n_long_tracks: Tracks with >= 5 frames
    """
    if not hasattr(tracker, 'tracks') or not tracker.tracks:
        return {
            'avg_track_length': 0.0,
            'max_track_length': 0.0,
            'fragmentation_rate': 1.0,
            'n_total_tracks': 0,
            'n_long_tracks': 0,
        }

    # Get track lengths - handle both dict and list of tracks
    if hasattr(tracker, 'tracks') and isinstance(tracker.tracks, dict):
        tracks = list(tracker.tracks.values())
    elif hasattr(tracker, 'sam3_tracker') and hasattr(tracker.sam3_tracker, 'tracks'):
        tracks = list(tracker.sam3_tracker.tracks.values())
    else:
        tracks = []

    if not tracks:
        return {
            'avg_track_length': 0.0,
            'max_track_length': 0.0,
            'fragmentation_rate': 1.0,
            'n_total_tracks': 0,
            'n_long_tracks': 0,
        }

    track_lengths = []
    for t in tracks:
        if hasattr(t, 'frame_indices'):
            track_lengths.append(len(t.frame_indices))
        elif hasattr(t, 'hits'):
            track_lengths.append(t.hits)
        else:
            track_lengths.append(1)

    n_total = len(track_lengths)
    n_fragments = sum(1 for l in track_lengths if l < 3)
    n_long = sum(1 for l in track_lengths if l >= 5)

    return {
        'avg_track_length': float(np.mean(track_lengths)) if track_lengths else 0.0,
        'max_track_length': float(max(track_lengths)) if track_lengths else 0.0,
        'fragmentation_rate': n_fragments / max(n_total, 1),
        'n_total_tracks': n_total,
        'n_long_tracks': n_long,
    }


def compute_embedding_discriminability(tracker) -> Dict[str, float]:
    """
    Compute embedding discriminability metrics for SAM3 tracker.

    Measures how well the tracker distinguishes between different objects
    by computing inter-track vs intra-track similarity.

    Returns:
        - off_diag_similarity: Mean pairwise similarity between different tracks
          (lower = more discriminative)
        - n_tracks_with_embeddings: Number of tracks with valid embeddings
    """
    # Try to extract embeddings from tracker
    embeddings = []
    track_ids = []

    # Handle SAM3NativeTrackerAdapter wrapper
    if hasattr(tracker, 'sam3_tracker'):
        inner_tracker = tracker.sam3_tracker
    else:
        inner_tracker = tracker

    if not hasattr(inner_tracker, 'tracks'):
        return {'off_diag_similarity': 0.0, 'n_tracks_with_embeddings': 0}

    tracks = inner_tracker.tracks
    if isinstance(tracks, dict):
        tracks = list(tracks.values())

    for track in tracks:
        # Try to get embeddings from score tensors (these encode detection features)
        if hasattr(track, 'score_tensors') and track.score_tensors:
            # Use score tensor statistics as a proxy for embeddings
            score_stack = torch.stack(track.score_tensors)
            # Create a simple embedding from score statistics
            emb = torch.tensor([
                score_stack.mean().item(),
                score_stack.std().item() if len(score_stack) > 1 else 0.0,
                len(track.score_tensors),
            ])
            embeddings.append(emb)
            track_ids.append(track.track_id if hasattr(track, 'track_id') else len(track_ids))

    if len(embeddings) < 2:
        return {'off_diag_similarity': 0.0, 'n_tracks_with_embeddings': len(embeddings)}

    # Compute pairwise cosine similarity
    emb_tensor = torch.stack(embeddings).float()
    # Normalize for cosine similarity
    emb_norm = F.normalize(emb_tensor, p=2, dim=1)
    sim_matrix = torch.mm(emb_norm, emb_norm.t())

    # Compute off-diagonal mean (similarity between different tracks)
    n = len(embeddings)
    off_diag_sum = sim_matrix.sum() - sim_matrix.trace()
    off_diag_mean = off_diag_sum / (n * (n - 1)) if n > 1 else 0.0

    return {
        'off_diag_similarity': float(off_diag_mean),
        'n_tracks_with_embeddings': len(embeddings),
    }


def plot_sam3_tracker_learning_diagnostics(
    learning_history: Dict[str, List],
    output_path: Path,
    warmup_epochs: int = 5,
):
    """
    Plot comprehensive SAM3 tracker learning diagnostics.

    Shows:
    1. Per-layer LoRA gradient heatmap
    2. Track quality metrics (length, fragmentation)
    3. Embedding discriminability
    4. Probe clip consistency
    """
    from matplotlib.ticker import MaxNLocator

    if not learning_history:
        print("  No SAM3 tracker learning data to plot")
        return

    fig = plt.figure(figsize=(20, 16))

    # Create grid: 3 rows, 3 columns
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    epochs = list(range(1, len(learning_history.get('avg_track_length', [0])) + 1))
    if len(epochs) == 0:
        plt.close()
        return

    # Panel 1: Track Length Evolution (top-left)
    ax1 = fig.add_subplot(gs[0, 0])
    if 'avg_track_length' in learning_history and learning_history['avg_track_length']:
        ax1.plot(epochs, learning_history['avg_track_length'], 'b-', linewidth=2,
                 marker='o', markersize=4, label='Avg Track Length')
        if 'max_track_length' in learning_history:
            ax1.plot(epochs, learning_history['max_track_length'], 'g--', linewidth=1.5,
                     marker='s', markersize=3, alpha=0.7, label='Max Track Length')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Frames')
    ax1.set_title('Track Length (longer = better association)')
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    if warmup_epochs > 0 and warmup_epochs < len(epochs):
        ax1.axvline(x=warmup_epochs + 0.5, color='gray', linestyle='--', alpha=0.7)

    # Panel 2: Fragmentation Rate (top-middle)
    ax2 = fig.add_subplot(gs[0, 1])
    if 'fragmentation_rate' in learning_history and learning_history['fragmentation_rate']:
        ax2.plot(epochs, learning_history['fragmentation_rate'], 'r-', linewidth=2,
                 marker='o', markersize=4)
        ax2.fill_between(epochs, 0, learning_history['fragmentation_rate'], alpha=0.3, color='red')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Fragmentation Rate')
    ax2.set_title('Track Fragmentation (lower = better)')
    ax2.set_ylim(0, 1)
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.grid(True, alpha=0.3)
    if warmup_epochs > 0 and warmup_epochs < len(epochs):
        ax2.axvline(x=warmup_epochs + 0.5, color='gray', linestyle='--', alpha=0.7)

    # Panel 3: Long Tracks Count (top-right)
    ax3 = fig.add_subplot(gs[0, 2])
    if 'n_long_tracks' in learning_history and learning_history['n_long_tracks']:
        ax3.bar(epochs, learning_history['n_long_tracks'], color='green', alpha=0.7, label='Long Tracks (>=5 frames)')
        if 'n_total_tracks' in learning_history:
            ax3.plot(epochs, learning_history['n_total_tracks'], 'b--', linewidth=1.5,
                     marker='s', markersize=3, label='Total Tracks')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Count')
    ax3.set_title('Track Counts')
    ax3.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Panel 4: Embedding Discriminability (middle-left)
    ax4 = fig.add_subplot(gs[1, 0])
    if 'off_diag_similarity' in learning_history and learning_history['off_diag_similarity']:
        vals = learning_history['off_diag_similarity']
        ax4.plot(epochs, vals, 'm-', linewidth=2, marker='o', markersize=4)
        ax4.fill_between(epochs, 0, vals, alpha=0.3, color='magenta')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Inter-Track Similarity')
    ax4.set_title('Embedding Discriminability (lower = more distinct)')
    ax4.set_ylim(0, 1)
    ax4.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax4.grid(True, alpha=0.3)
    if warmup_epochs > 0 and warmup_epochs < len(epochs):
        ax4.axvline(x=warmup_epochs + 0.5, color='gray', linestyle='--', alpha=0.7)

    # Panel 5: Probe Clip Consistency (middle-middle)
    ax5 = fig.add_subplot(gs[1, 1])
    if 'probe_track_consistency' in learning_history and learning_history['probe_track_consistency']:
        ax5.plot(epochs, learning_history['probe_track_consistency'], 'c-', linewidth=2,
                 marker='o', markersize=4)
    ax5.set_xlabel('Epoch')
    ax5.set_ylabel('Consistency Score')
    ax5.set_title('Probe Clip Track Consistency (higher = stable IDs)')
    ax5.set_ylim(0, 1.1)
    ax5.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax5.grid(True, alpha=0.3)
    if warmup_epochs > 0 and warmup_epochs < len(epochs):
        ax5.axvline(x=warmup_epochs + 0.5, color='gray', linestyle='--', alpha=0.7)

    # Panel 6: Probe Clip Track Count (middle-right)
    ax6 = fig.add_subplot(gs[1, 2])
    if 'probe_n_tracks' in learning_history and learning_history['probe_n_tracks']:
        ax6.plot(epochs, learning_history['probe_n_tracks'], 'orange', linewidth=2,
                 marker='o', markersize=4, label='Probe Tracks')
        if 'probe_target_count' in learning_history and learning_history['probe_target_count']:
            ax6.axhline(y=learning_history['probe_target_count'][0], color='green',
                        linestyle='--', linewidth=2, label='Target Count')
    ax6.set_xlabel('Epoch')
    ax6.set_ylabel('Track Count')
    ax6.set_title('Probe Clip: Tracks vs Target')
    ax6.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax6.legend()
    ax6.grid(True, alpha=0.3)

    # Panel 7: Per-Layer Gradient Heatmap (bottom row, spans 2 columns)
    ax7 = fig.add_subplot(gs[2, 0:2])
    if 'per_layer_grads' in learning_history and learning_history['per_layer_grads']:
        # Build heatmap data
        all_layers = set()
        for epoch_data in learning_history['per_layer_grads']:
            all_layers.update(epoch_data.keys())
        all_layers = sorted(all_layers)

        if all_layers:
            heatmap_data = np.zeros((len(all_layers), len(epochs)))
            for epoch_idx, epoch_data in enumerate(learning_history['per_layer_grads']):
                for layer_idx, layer_name in enumerate(all_layers):
                    heatmap_data[layer_idx, epoch_idx] = epoch_data.get(layer_name, 0.0)

            # Log scale for better visualization
            heatmap_data = np.log10(heatmap_data + 1e-10)

            im = ax7.imshow(heatmap_data, aspect='auto', cmap='viridis',
                           extent=[0.5, len(epochs)+0.5, len(all_layers)-0.5, -0.5])
            ax7.set_xlabel('Epoch')
            ax7.set_ylabel('LoRA Layer')
            ax7.set_title('Per-Layer LoRA Gradient Magnitudes (log10 scale)')

            # Limit y-tick labels if too many
            if len(all_layers) <= 20:
                ax7.set_yticks(range(len(all_layers)))
                ax7.set_yticklabels([l[:30] for l in all_layers], fontsize=7)
            else:
                # Show every Nth label
                n = max(1, len(all_layers) // 15)
                ax7.set_yticks(range(0, len(all_layers), n))
                ax7.set_yticklabels([all_layers[i][:30] for i in range(0, len(all_layers), n)], fontsize=7)

            plt.colorbar(im, ax=ax7, label='log10(grad_norm)')
    else:
        ax7.text(0.5, 0.5, 'No per-layer gradient data', ha='center', va='center', transform=ax7.transAxes)
    ax7.xaxis.set_major_locator(MaxNLocator(integer=True))

    # Panel 8: Summary Statistics (bottom-right)
    ax8 = fig.add_subplot(gs[2, 2])
    ax8.axis('off')

    # Compute summary stats
    summary_lines = ['Learning Summary:\n']

    if 'avg_track_length' in learning_history and len(learning_history['avg_track_length']) >= 2:
        start_len = learning_history['avg_track_length'][warmup_epochs] if warmup_epochs < len(learning_history['avg_track_length']) else learning_history['avg_track_length'][0]
        end_len = learning_history['avg_track_length'][-1]
        change = end_len - start_len
        summary_lines.append(f"Track Length: {start_len:.1f} -> {end_len:.1f} ({change:+.1f})")

    if 'fragmentation_rate' in learning_history and len(learning_history['fragmentation_rate']) >= 2:
        start_frag = learning_history['fragmentation_rate'][warmup_epochs] if warmup_epochs < len(learning_history['fragmentation_rate']) else learning_history['fragmentation_rate'][0]
        end_frag = learning_history['fragmentation_rate'][-1]
        change = end_frag - start_frag
        summary_lines.append(f"Fragmentation: {start_frag:.2%} -> {end_frag:.2%} ({change:+.1%})")

    if 'off_diag_similarity' in learning_history and len(learning_history['off_diag_similarity']) >= 2:
        start_sim = learning_history['off_diag_similarity'][warmup_epochs] if warmup_epochs < len(learning_history['off_diag_similarity']) else learning_history['off_diag_similarity'][0]
        end_sim = learning_history['off_diag_similarity'][-1]
        change = end_sim - start_sim
        summary_lines.append(f"Inter-Track Sim: {start_sim:.3f} -> {end_sim:.3f} ({change:+.3f})")

    if 'probe_track_consistency' in learning_history and len(learning_history['probe_track_consistency']) >= 2:
        vals = [v for v in learning_history['probe_track_consistency'] if v > 0]
        if len(vals) >= 2:
            summary_lines.append(f"Probe Consistency: {vals[0]:.2f} -> {vals[-1]:.2f}")

    # Learning indicators
    summary_lines.append('\nLearning Indicators:')
    indicators = []

    if 'avg_track_length' in learning_history and len(learning_history['avg_track_length']) >= 2:
        if learning_history['avg_track_length'][-1] > learning_history['avg_track_length'][max(0, warmup_epochs)]:
            indicators.append('+ Track length increasing')
        else:
            indicators.append('- Track length not improving')

    if 'fragmentation_rate' in learning_history and len(learning_history['fragmentation_rate']) >= 2:
        if learning_history['fragmentation_rate'][-1] < learning_history['fragmentation_rate'][max(0, warmup_epochs)]:
            indicators.append('+ Fragmentation decreasing')
        else:
            indicators.append('- Fragmentation not improving')

    if 'per_layer_grads' in learning_history and learning_history['per_layer_grads']:
        last_grads = learning_history['per_layer_grads'][-1]
        n_active = sum(1 for v in last_grads.values() if v > 1e-8)
        n_total = len(last_grads)
        indicators.append(f'  {n_active}/{n_total} layers with gradients')

    summary_lines.extend(indicators)

    ax8.text(0.1, 0.9, '\n'.join(summary_lines), transform=ax8.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle('SAM3 Tracker Learning Diagnostics\n(Verify learning without ground truth track labels)', fontsize=14)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved SAM3 tracker learning diagnostics to {output_path}")


def plot_sam3_tracker_gradients(
    tracker_gradient_history: Dict[str, List[float]],
    output_path: Path,
    warmup_epochs: int = 5,
):
    """
    Plot SAM3 native tracker gradient flow over epochs.

    This shows whether the tracker is learning by visualizing:
    1. Gradient norm from count loss through tracker back to detector
    2. Soft count values and their relationship to target
    3. Confidence statistics from tracked detections
    """
    from matplotlib.ticker import MaxNLocator

    if not tracker_gradient_history or not tracker_gradient_history.get('count_grad_norm', []):
        print("  No SAM3 tracker gradient data to plot")
        return

    epochs = range(1, len(tracker_gradient_history.get('count_grad_norm', [])) + 1)
    if len(epochs) == 0:
        return

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    # Panel 1: Count loss gradient norm (shows gradient flow through tracker)
    ax = axes[0]
    if 'count_grad_norm' in tracker_gradient_history and tracker_gradient_history['count_grad_norm']:
        vals = [max(v, 1e-12) for v in tracker_gradient_history['count_grad_norm']]
        ax.plot(epochs, vals, 'b-', linewidth=2, marker='o', markersize=4, label='Count Grad Norm')
        ax.set_yscale('log')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Gradient Norm (log scale)')
    ax.set_title('Count Loss Gradient Flow Through Tracker')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if warmup_epochs > 0 and warmup_epochs < len(epochs):
        ax.axvline(x=warmup_epochs + 0.5, color='gray', linestyle='--', alpha=0.7, label='Warmup End')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    # Panel 2: Soft count vs target count
    ax = axes[1]
    if 'avg_soft_count' in tracker_gradient_history:
        ax.plot(epochs, tracker_gradient_history['avg_soft_count'], 'b-', linewidth=2,
                marker='o', markersize=4, label='Avg Soft Count')
    if 'avg_target_count' in tracker_gradient_history:
        ax.plot(epochs, tracker_gradient_history['avg_target_count'], 'r--', linewidth=2,
                marker='s', markersize=4, label='Avg Target Count')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Count')
    ax.set_title('Soft Count vs Target Count')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 3: Soft count error over epochs
    ax = axes[2]
    if 'avg_soft_count' in tracker_gradient_history and 'avg_target_count' in tracker_gradient_history:
        soft = np.array(tracker_gradient_history['avg_soft_count'])
        target = np.array(tracker_gradient_history['avg_target_count'])
        error = soft - target
        ax.bar(epochs, error, color=['green' if e <= 0 else 'red' for e in error], alpha=0.7)
        ax.axhline(0, color='black', linewidth=0.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Soft Count - Target')
    ax.set_title('Soft Count Error (negative=undercounting)')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)

    # Panel 4: Tracked confidence statistics
    ax = axes[3]
    if 'avg_track_conf_mean' in tracker_gradient_history:
        ax.plot(epochs, tracker_gradient_history['avg_track_conf_mean'], 'g-', linewidth=2,
                marker='o', markersize=4, label='Mean Track Conf')
    if 'avg_track_conf_std' in tracker_gradient_history:
        ax.fill_between(epochs,
                        np.array(tracker_gradient_history['avg_track_conf_mean']) -
                        np.array(tracker_gradient_history['avg_track_conf_std']),
                        np.array(tracker_gradient_history['avg_track_conf_mean']) +
                        np.array(tracker_gradient_history['avg_track_conf_std']),
                        alpha=0.3, color='green', label='±1 Std')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Confidence')
    ax.set_title('Tracked Detection Confidence')
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 5: Number of valid tracks
    ax = axes[4]
    if 'avg_n_tracks' in tracker_gradient_history:
        ax.plot(epochs, tracker_gradient_history['avg_n_tracks'], 'b-', linewidth=2,
                marker='o', markersize=4, label='Avg Valid Tracks')
    if 'avg_n_total_tracks' in tracker_gradient_history:
        ax.plot(epochs, tracker_gradient_history['avg_n_total_tracks'], 'b--', linewidth=1.5,
                marker='s', markersize=3, alpha=0.6, label='Avg Total Tracks')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Track Count')
    ax.set_title('Track Formation')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 6: Gradient accumulation check
    ax = axes[5]
    if 'has_tracker_grad' in tracker_gradient_history:
        has_grad = tracker_gradient_history['has_tracker_grad']
        colors = ['green' if g else 'red' for g in has_grad]
        ax.bar(epochs, [1 if g else 0 for g in has_grad], color=colors, alpha=0.7)
        grad_pct = 100 * sum(has_grad) / len(has_grad) if has_grad else 0
        ax.set_title(f'Gradient Flow Check ({grad_pct:.0f}% epochs with gradients)')
    else:
        ax.set_title('Gradient Flow Check (no data)')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Has Gradient')
    ax.set_ylim(-0.1, 1.1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)

    plt.suptitle('SAM3 Native Tracker Gradient Flow Analysis\n(Verifies learning through tracker)', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved SAM3 tracker gradient plot to {output_path}")


def plot_gradient_history(
    gradient_history: Dict[str, List[float]],
    output_path: Path,
    warmup_epochs: int = 5,
):
    """Plot gradient history across epochs."""
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    epochs = range(1, len(gradient_history.get('norm', [])) + 1)

    for ax, key, title, color in [
        (axes[0], 'norm', 'Gradient Norm', 'b'),
        (axes[1], 'abs_mean', 'Gradient |mean|', 'm'),
        (axes[2], 'abs_max', 'Gradient |max|', 'r'),
    ]:
        if key in gradient_history and gradient_history[key]:
            vals = [max(v, 1e-12) for v in gradient_history[key]]
            ax.plot(epochs, vals, color=color, label=title)
            ax.set_yscale('log')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Value (log scale)')
        ax.set_title(title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if warmup_epochs > 0 and warmup_epochs < len(epochs):
            ax.axvline(x=warmup_epochs + 0.5, color='gray', linestyle='--', alpha=0.7)
        ax.legend()
        ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_lora_weight_history(
    weight_history: Dict[str, List[float]],
    output_path: Path,
    warmup_epochs: int = 5,
):
    """Plot LoRA weight summary statistics across epochs."""
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    epochs = range(1, len(weight_history.get('l2_norm', [])) + 1)

    plots = [
        ('l2_norm', 'LoRA Weight L2 Norm', 'b', True),
        ('abs_mean', 'LoRA |weight| Mean', 'g', True),
        ('std', 'LoRA Weight Std', 'm', True),
        ('delta_l2', 'LoRA Delta L2 (epoch-to-epoch)', 'r', True),
    ]

    for ax, (key, title, color, use_log) in zip(axes.flatten(), plots):
        if key in weight_history and weight_history[key]:
            vals = weight_history[key]
            if use_log:
                vals = [max(v, 1e-12) for v in vals]
            ax.plot(epochs, vals, color=color, label=title)
            if use_log:
                ax.set_yscale('log')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Value')
        ax.set_title(title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if warmup_epochs > 0 and warmup_epochs < len(epochs):
            ax.axvline(x=warmup_epochs + 0.5, color='gray', linestyle='--', alpha=0.7)
        ax.legend()
        ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


# =============================================================================
# Forward Detector Helper
# =============================================================================


# =============================================================================
# Inference-Only Mode
# =============================================================================
def run_inference_only(args):
    """
    Run inference-only mode: load model, run detection+tracking, compute metrics.

    This provides the same metrics as eval_sam3_checkpoint.py but integrated
    into the training script for convenience.
    """
    print("\n" + "="*60)
    print("INFERENCE-ONLY MODE")
    print("="*60)

    # Setup paths
    video_root = Path(args.video_root)
    domain_dir = video_root / args.domain
    annotations_root = Path(args.annotations_root)
    output_dir = Path(args.output_dir) / args.domain
    ensure_dir(str(output_dir))

    # MOT output directory
    if args.save_mot_dir:
        mot_dir = Path(args.save_mot_dir) / args.domain / "preds"
    else:
        mot_dir = output_dir / "trackeval_mot_results" / args.domain / "preds"
    mot_dir.mkdir(parents=True, exist_ok=True)

    # Score threshold
    score_threshold = args.score_threshold if args.score_threshold is not None else args.track_low_thresh

    print(f"\nConfiguration:")
    print(f"  Domain: {args.domain}")
    print(f"  Video root: {domain_dir}")
    print(f"  Annotations: {annotations_root}")
    print(f"  LoRA checkpoint: {args.lora_checkpoint or 'None (base model)'}")
    print(f"  Score threshold: {score_threshold}")
    print(f"  MOT output: {mot_dir}")

    # =================================================================
    # Load clips
    # =================================================================
    clip_dirs = list_clip_dirs(domain_dir)

    # --cv-split-file selects which fold split to score (default: test).
    if args.cv_split_file:
        with open(args.cv_split_file, 'r') as f:
            cv_split_data = json.load(f)
        eval_split = args.cv_eval_split or 'test'
        eval_clips = set(cv_split_data[f'{eval_split}_clips'])
        clip_dirs = [d for d in clip_dirs if d.name in eval_clips]
        print(f"CV split: evaluating {eval_split} split ({len(clip_dirs)} clips)")
        print(f"  Train bins: {cv_split_data['train_bins']}, "
              f"Val: {cv_split_data['val_bin']}, Test: {cv_split_data['test_bin']}")

    # num_clips <= 0 means "all clips". (A bare `if args.num_clips:` sliced
    # [:-1] for the conventional -1 sentinel, silently dropping the
    # alphabetically-last clip from every run.)
    if args.num_clips and args.num_clips > 0:
        clip_dirs = clip_dirs[:args.num_clips]

    # Filter to specific clip if requested
    if args.clip_name:
        clip_dirs = [d for d in clip_dirs if d.name == args.clip_name]
        if not clip_dirs:
            print(f"ERROR: Clip '{args.clip_name}' not found in {domain_dir}")
            return

    print(f"\nFound {len(clip_dirs)} clips to evaluate")

    # =================================================================
    # Load model
    # =================================================================
    print("\n=== Loading SAM3 model ===")
    sam3_model = _lazy_build_sam3_video_model(checkpoint_path=None, load_from_HF=True, device=DEVICE)

    if args.lora_rank > 0:
        print("  Disabling activation checkpointing (required for LoRA)")
        disable_all_activation_checkpointing(sam3_model)

    # Freeze all parameters
    for param in sam3_model.parameters():
        param.requires_grad = False

    # Inject and load LoRA if checkpoint provided
    lora_modules = {}
    if args.lora_checkpoint and args.lora_rank > 0:
        print(f"\n=== Loading LoRA checkpoint: {args.lora_checkpoint} ===")

        # Load checkpoint FIRST so injection can honor the training-time
        # --lora-target: injecting into the full model when the checkpoint
        # was trained with target vision/language/decoder produces module
        # names that never match the saved keys — previously a silent
        # zero-key load that evaluated the stock base model.
        checkpoint = torch.load(args.lora_checkpoint, map_location="cpu")
        checkpoint_lora_state = checkpoint.get('lora_state_dict', checkpoint)
        ckpt_args = checkpoint.get('args') or {}
        ckpt_target = ckpt_args.get('lora_target', getattr(args, 'lora_target', 'full'))
        if ckpt_target != getattr(args, 'lora_target', 'full'):
            print(f"  NOTE: checkpoint was trained with --lora-target {ckpt_target}; using it for injection")

        # Determine target patterns for injection
        target_patterns = [
            "out_proj", "q_proj", "k_proj", "v_proj",
            "self_attn", "cross_attn", "attn",
            "linear1", "linear2", "lin1", "lin2",
            "mlp", "fc1", "fc2", "c_fc", "c_proj",
        ]
        # Mirror the training-side target selection so module names match
        if ckpt_target == "vision":
            target_module = sam3_model.detector.backbone.vision_backbone
        elif ckpt_target == "language":
            target_module = sam3_model.detector.backbone.language_backbone
        elif ckpt_target == "decoder":
            target_module = sam3_model.detector.transformer
            target_patterns.extend(["decoder", "transformer"])
        else:
            target_module = sam3_model

        # Inject LoRA
        lora_modules = inject_lora_into_model(
            target_module,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=0.0,  # No dropout for inference
            target_modules=target_patterns,
        )
        print(f"  Injected LoRA into {len(lora_modules)} modules")

        # Debug: show checkpoint keys format
        sample_keys = list(checkpoint_lora_state.keys())[:3]
        print(f"  Sample checkpoint keys: {sample_keys}")

        # Load weights - handle both nested and flat formats
        loaded_count = 0
        for name, module in lora_modules.items():
            # Try flat format first (name.lora_A)
            if f"{name}.lora_A" in checkpoint_lora_state:
                module.lora_A.data = checkpoint_lora_state[f"{name}.lora_A"].to(DEVICE)
                module.lora_B.data = checkpoint_lora_state[f"{name}.lora_B"].to(DEVICE)
                loaded_count += 1
            # Try nested format (name -> {lora_A, lora_B})
            elif name in checkpoint_lora_state and isinstance(checkpoint_lora_state[name], dict):
                module.lora_A.data = checkpoint_lora_state[name]['lora_A'].to(DEVICE)
                module.lora_B.data = checkpoint_lora_state[name]['lora_B'].to(DEVICE)
                loaded_count += 1

        print(f"  Loaded weights for {loaded_count}/{len(lora_modules)} modules")

        if loaded_count == 0:
            # A zero-key load means every downstream MOT file and metrics JSON
            # would silently attribute BASE-model predictions to this
            # checkpoint — indistinguishable from a collapsed checkpoint.
            raise RuntimeError(
                f"No LoRA weights loaded from {args.lora_checkpoint}: "
                f"checkpoint has {len(checkpoint_lora_state)} entries, none match the "
                f"{len(lora_modules)} injected modules (sample injected: "
                f"{list(lora_modules.keys())[:3]}; sample checkpoint: "
                f"{list(checkpoint_lora_state.keys())[:3]}). "
                "Check --lora-target/--lora-rank against the training config."
            )
        if loaded_count < len(lora_modules):
            print(
                f"  WARNING: only {loaded_count}/{len(lora_modules)} injected modules "
                "matched checkpoint keys — remaining modules stay at identity init"
            )

        # Verify LoRA weights are non-zero
        sample_module = next(iter(lora_modules.values()))
        lora_a_norm = sample_module.lora_A.data.norm().item()
        lora_b_norm = sample_module.lora_B.data.norm().item()
        print(f"  Sample LoRA weight norms: lora_A={lora_a_norm:.4f}, lora_B={lora_b_norm:.4f}")

    sam3_model.eval()

    # Create detector wrapper
    sam3_detector = SAM3Detector(sam3_model, device=DEVICE)

    # =================================================================
    # Run inference on all clips
    # =================================================================
    # Compute tracker params - use interpolation if --epoch is specified
    if args.epoch is not None:
        # Build warmup and strict param dicts (same as training)
        warmup_params = {
            'iou_threshold': args.track_iou_threshold,
            'max_age': args.warmup_track_max_age,
            'min_hits': args.warmup_track_min_hits,
            'high_thresh': args.warmup_track_high_thresh,
            'low_thresh': args.warmup_track_low_thresh,
            'angle_gate_threshold': args.track_angle_gate,
        }
        strict_params = {
            'iou_threshold': args.track_iou_threshold,
            'max_age': args.track_max_age,
            'min_hits': args.track_min_hits,
            'high_thresh': args.track_high_thresh,
            'low_thresh': args.track_low_thresh,
            'angle_gate_threshold': args.track_angle_gate,
        }
        tracker_params = get_tracker_params_for_epoch(
            epoch=args.epoch,
            warmup_epochs=args.warmup_epochs,
            transition_epochs=args.tracker_transition_epochs,
            warmup_params=warmup_params,
            strict_params=strict_params,
        )
        # Match training behavior by default, but never clobber an explicit
        # --score-threshold: --epoch only reconstructs tracker params.
        if args.score_threshold is None:
            score_threshold = tracker_params['low_thresh']
        else:
            print(f"  NOTE: keeping explicit --score-threshold {args.score_threshold} despite --epoch")
        print(f"\n=== Using epoch {args.epoch} interpolated tracker params ===")
    else:
        # Use command-line args directly
        tracker_params = {
            'iou_threshold': args.track_iou_threshold,
            'max_age': args.track_max_age,
            'min_hits': args.track_min_hits,
            'high_thresh': args.track_high_thresh,
            'low_thresh': args.track_low_thresh,
            'angle_gate_threshold': args.track_angle_gate,
        }

    print("\n=== Running inference ===")
    print(f"  Tracker params: min_hits={tracker_params['min_hits']}, max_age={tracker_params['max_age']}, "
          f"high_thresh={tracker_params['high_thresh']:.3f}, low_thresh={tracker_params['low_thresh']:.3f}, "
          f"iou_thresh={tracker_params['iou_threshold']:.3f}, angle_gate={tracker_params['angle_gate_threshold']:.1f}")
    print(f"  Score threshold: {score_threshold}")

    total_gt_tracks = 0
    total_pred_tracks = 0
    per_clip_results = []

    # Tracking metrics collectors (using shared function from eval_utils)
    clip_tracking_metrics = []  # List of per-clip {mAP50, HOTA, MOTA, IDF1, TP, FP, FN} dicts

    inf_amp_dtype = torch.float16 if args.model_type == "deformable_detr" else torch.bfloat16
    amp_ctx = torch.amp.autocast("cuda", dtype=inf_amp_dtype) if args.amp else nullcontext()

    for clip_idx, clip_dir in enumerate(tqdm(clip_dirs, desc="Processing clips")):
        clip_name = clip_dir.name

        # Compute frame offset (auto or manual)
        if args.auto_frame_offset is not None:
            gt_path = annotations_root / args.domain / clip_name / "gt.txt"
            n_files = len(list(clip_dir.glob("*.jpg")) + list(clip_dir.glob("*.png")))
            clip_frame_offset = compute_auto_frame_offset(
                gt_path, args.auto_frame_offset, args.max_frames, n_files
            )
        else:
            clip_frame_offset = args.frame_offset

        # Load frames
        frames, actual_offset, original_size = load_clip_frames(
            clip_dir, args.image_size, args.max_frames,
            frame_offset=clip_frame_offset,
        )
        T = frames.shape[0]
        frames = frames.to(DEVICE)

        # Debug: Print frame offset info
        print(f"\n[DEBUG] Clip: {clip_name}")
        print(f"[DEBUG]   Loaded frames: {T} frames (shape: {frames.shape})")
        print(f"[DEBUG]   actual_offset: {actual_offset} (will be added to frame indices when saving MOT)")
        print(f"[DEBUG]   Frame range in MOT file will be: {actual_offset+1} to {actual_offset+T} (1-indexed)")

        # Get GT count
        gt_path = annotations_root / args.domain / clip_name / "gt.txt"
        gt_count = get_fish_count_from_mot(
            gt_path, max_frames=args.max_frames, frame_offset=actual_offset,
        )
        total_gt_tracks += gt_count

        # Run detection
        with torch.no_grad(), amp_ctx:
            detections = sam3_detector.inference(
                frames,
                text_prompt=args.text_prompt,
                conf_threshold=score_threshold,
                debug=(clip_idx == 0),  # Debug first clip
            )

        # Debug: show detection stats for first clip
        if clip_idx == 0:
            total_dets = sum(len(d[0]) for d in detections)
            if total_dets > 0:
                all_scores = torch.cat([d[1] for d in detections if d[1].numel() > 0])
                print(f"\n  [DEBUG] First clip detection stats:")
                print(f"    Total detections: {total_dets}")
                print(f"    Score range: [{all_scores.min():.4f}, {all_scores.max():.4f}]")
                print(f"    Score threshold used: {score_threshold}")
            else:
                print(f"\n  [DEBUG] First clip: 0 detections at threshold {score_threshold}")

        # Build tracks
        KalmanBoxTracker.reset_count()
        tracker_type = getattr(args, 'tracker_type', 'kalman')

        # Parse SLDS/Kalman mixture options if needed
        slds_modes = None
        kalman_mix_filters = None
        if hasattr(args, 'tracker_slds_modes') and args.tracker_slds_modes:
            slds_modes = [m.strip() for m in args.tracker_slds_modes.split(',')]
        if hasattr(args, 'tracker_kalman_mix_filters') and args.tracker_kalman_mix_filters:
            kalman_mix_filters = [f.strip() for f in args.tracker_kalman_mix_filters.split(',')]
        slds_initial_mode = getattr(args, 'tracker_slds_initial_mode', 'cruise')

        if tracker_type == 'sam3':
            # SAM3's native memory tracker. Takes the same
            # (boxes_xyxy, scores, frame_idx) update interface as TrackManager,
            # but has no angle gate and no SLDS/mixture modes.
            tracker = SAM3NativeTrackerAdapter(
                sam3_model=sam3_model,
                iou_threshold=tracker_params['iou_threshold'],
                max_age=tracker_params['max_age'],
                min_hits=tracker_params['min_hits'],
                frame_width=args.image_size,
                frame_height=args.image_size,
                high_thresh=tracker_params['high_thresh'],
                low_thresh=tracker_params['low_thresh'],
            )
        else:
            tracker = TrackManager(
                iou_threshold=tracker_params['iou_threshold'],
                max_age=tracker_params['max_age'],
                min_hits=tracker_params['min_hits'],
                frame_width=args.image_size,
                frame_height=args.image_size,
                high_thresh=tracker_params['high_thresh'],
                low_thresh=tracker_params['low_thresh'],
                angle_gate_threshold=tracker_params['angle_gate_threshold'],
                tracker_type=tracker_type,
                slds_modes=slds_modes,
                slds_initial_mode=slds_initial_mode,
                kalman_mix_filters=kalman_mix_filters,
                record_gap_rehits=args.harvest_record_gap_rehits,
            )

        # Load GT annotations for mAP
        gt_annotations = load_mot_annotations(gt_path)

        # Debug: Print GT frame range
        if gt_annotations:
            gt_frames = sorted(gt_annotations.keys())
            total_gt_boxes = sum(len(boxes) for boxes in gt_annotations.values())
            print(f"[DEBUG]   GT annotations: {len(gt_frames)} frames with annotations")
            print(f"[DEBUG]   GT frame range: {min(gt_frames)} to {max(gt_frames)} (0-indexed)")
            print(f"[DEBUG]   Total GT boxes: {total_gt_boxes}")
            print(f"[DEBUG]   Overlap with loaded frames: {max(0, min(T-1, max(gt_frames)-actual_offset) - max(0, min(gt_frames)-actual_offset) + 1)} frames")

        for frame_idx in range(T):
            boxes_cxcywh, scores_t = detections[frame_idx]

            if boxes_cxcywh.numel() > 0:
                boxes_xyxy = box_cxcywh_to_xyxy(boxes_cxcywh).cpu().numpy()
                boxes_xyxy[:, [0, 2]] *= args.image_size
                boxes_xyxy[:, [1, 3]] *= args.image_size
                scores = scores_t.cpu().numpy()
                tracker.update(boxes_xyxy, scores, frame_idx)
            else:
                tracker.update(np.empty((0, 4)), np.empty((0,)), frame_idx)

        tracker.finalize()
        track_detections = tracker.get_track_consistent_detections()
        pred_count = len(track_detections)
        total_pred_tracks += pred_count

        # Save MOT predictions (with frame offset to match GT annotations)
        pred_file = mot_dir / f"{clip_name}.txt"
        save_tracks_to_mot(tracker, pred_file, args.image_size, original_size, frame_offset=actual_offset)

        # Debug: Show tracker state (same as training diagnostics)
        if clip_idx == 0 or args.print_per_clip:
            all_tracks = list(tracker.tracks) + list(getattr(tracker, 'dead_tracks', []))
            n_active = len(tracker.tracks)
            n_dead = len(getattr(tracker, 'dead_tracks', []))
            valid_tracks = [t for t in all_tracks if t.hits >= tracker.min_hits]
            print(f"    [tracker] {n_active} active + {n_dead} dead = {len(all_tracks)} total ({len(valid_tracks)} valid with hits >= {tracker.min_hits})")
            if valid_tracks:
                all_frame_ids = [fid for t in valid_tracks for fid in t.frame_ids]
                if all_frame_ids:
                    print(f"    [tracker] Valid tracks cover frames {min(all_frame_ids)} to {max(all_frame_ids)}")

        # Compute tracking metrics (HOTA, MOTA, IDF1)
        # Convert detections list to dict format for compute_clip_tracking_metrics
        # Must move to CPU to match training behavior
        frame_detections_dict = {}
        for frame_idx, (boxes_cxcywh, scores_t) in enumerate(detections):
            frame_detections_dict[frame_idx] = (boxes_cxcywh.cpu(), scores_t.cpu())

        clip_metrics = compute_clip_tracking_metrics(
            tracker=tracker,
            gt_annotations=gt_annotations,
            frame_detections=frame_detections_dict,
            frame_offset=actual_offset,
            n_frames=T,
            image_size=args.image_size,
            original_size=original_size,
            iou_threshold=0.5,
        )
        clip_tracking_metrics.append(clip_metrics)

        # Store per-clip results (using shared function metrics)
        count_error = pred_count - gt_count
        per_clip_results.append({
            'clip_name': clip_name,
            'gt_tracks': gt_count,
            'pred_tracks': pred_count,
            'count_error': count_error,
            'abs_error': abs(count_error),
            'mAP50': clip_metrics.get('mAP50', 0),
            'HOTA': clip_metrics.get('HOTA', 0),
            'MOTA': clip_metrics.get('MOTA', 0),
            'IDF1': clip_metrics.get('IDF1', 0),
        })

        # Generate angle plot if requested
        if args.generate_angle_plots:
            save_track_angles_plot(
                clip_name=clip_name,
                epoch=0,
                tracker=tracker,
                output_dir=output_dir,
                annotations_root=annotations_root,
                domain=args.domain,
                image_size=args.image_size,
                clip_path=clip_dir,
                max_frames=args.max_frames,
                frame_offset=actual_offset,
            )

        # Print per-clip if requested
        if args.print_per_clip:
            clip_map50 = clip_metrics.get('mAP50', 0)
            print(f"  {clip_name}: GT={gt_count}, Pred={pred_count}, Error={count_error:+d}, mAP50={clip_map50:.4f}")

        # Clean up
        del frames, detections
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # =================================================================
    # Compute metrics
    # =================================================================
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)

    # Aggregate detection metrics from shared function (compute_clip_tracking_metrics)
    # This ensures identical calculations to eval_mot.py
    map50_values = [m.get('mAP50', 0) for m in clip_tracking_metrics if m]
    precision_values = [m.get('precision', 0) for m in clip_tracking_metrics if m]
    recall_values = [m.get('recall', 0) for m in clip_tracking_metrics if m]
    tp_values = [m.get('TP', 0) for m in clip_tracking_metrics if m]
    fp_values = [m.get('FP', 0) for m in clip_tracking_metrics if m]
    fn_values = [m.get('FN', 0) for m in clip_tracking_metrics if m]

    # Average rates, sum counts
    mAP50 = np.mean(map50_values) if map50_values else 0.0
    precision = np.mean(precision_values) if precision_values else 0.0
    recall = np.mean(recall_values) if recall_values else 0.0
    total_tp = sum(tp_values)
    total_fp = sum(fp_values)
    total_fn = sum(fn_values)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    # Count metrics
    count_errors = [r['count_error'] for r in per_clip_results]
    abs_errors = [r['abs_error'] for r in per_clip_results]

    total_count_error = total_pred_tracks - total_gt_tracks
    mae = np.mean(abs_errors) if abs_errors else 0.0
    rmse = np.sqrt(np.mean([e**2 for e in count_errors])) if count_errors else 0.0
    exact_matches = sum(1 for e in count_errors if e == 0)
    within_one = sum(1 for e in abs_errors if e <= 1)

    print(f"\n=== Detection Metrics ===")
    print(f"  mAP@50:    {mAP50:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1:        {f1:.4f}")
    print(f"  TP: {total_tp}, FP: {total_fp}, FN: {total_fn}")

    print(f"\n=== Tracking Count Metrics ===")
    print(f"  Total GT tracks:   {total_gt_tracks}")
    print(f"  Total pred tracks: {total_pred_tracks}")
    print(f"  Net count error:   {total_count_error:+d} ({100*total_count_error/max(total_gt_tracks,1):+.1f}%)")
    print(f"  MAE:               {mae:.3f}")
    print(f"  RMSE:              {rmse:.3f}")
    print(f"  Exact matches:     {exact_matches}/{len(per_clip_results)} ({100*exact_matches/max(len(per_clip_results),1):.1f}%)")
    print(f"  Within ±1:         {within_one}/{len(per_clip_results)} ({100*within_one/max(len(per_clip_results),1):.1f}%)")

    # Aggregate HOTA, MOTA, IDF1 across clips
    hotas = [m.get('HOTA', 0) for m in clip_tracking_metrics if m]
    motas = [m.get('MOTA', 0) for m in clip_tracking_metrics if m]
    idf1s = [m.get('IDF1', 0) for m in clip_tracking_metrics if m]

    avg_hota = np.mean(hotas) if hotas else 0.0
    avg_mota = np.mean(motas) if motas else 0.0
    avg_idf1 = np.mean(idf1s) if idf1s else 0.0

    print(f"\n=== Tracking Quality Metrics (averaged across clips) ===")
    print(f"  HOTA: {avg_hota:.4f}")
    print(f"  MOTA: {avg_mota:.4f}")
    print(f"  IDF1: {avg_idf1:.4f}")

    # Run TrackEval if requested
    if args.run_trackeval:
        print(f"\n=== Running TrackEval ===")
        trackeval_metrics, per_seq_df = run_trackeval(
            track_dir=mot_dir.parent.parent,  # trackeval_mot_results/{domain}
            frames_dir=video_root,
            annos_root=annotations_root,
            domain=args.domain,
            clip_name=args.clip_name,
        )

        if trackeval_metrics:
            hota = trackeval_metrics.get('HOTA', 0)
            mota = trackeval_metrics.get('MOTA', 0)
            idf1 = trackeval_metrics.get('IDF1', 0)
            print(f"  HOTA: {hota:.4f}")
            print(f"  MOTA: {mota:.4f}")
            print(f"  IDF1: {idf1:.4f}")

    print(f"\n=== Output ===")
    print(f"  MOT predictions saved to: {mot_dir}")
    if args.generate_angle_plots:
        print(f"  Track angle plots saved to: {output_dir / args.domain / 'track_angles'}")

    # Save results to JSON
    results_json = {
        'domain': args.domain,
        'num_clips': len(per_clip_results),
        'checkpoint': args.lora_checkpoint,
        'score_threshold': score_threshold,
        'mAP50': mAP50,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'HOTA': avg_hota,
        'MOTA': avg_mota,
        'IDF1': avg_idf1,
        'total_gt_tracks': total_gt_tracks,
        'total_pred_tracks': total_pred_tracks,
        'net_count_error': total_count_error,
        'mae': mae,
        'rmse': rmse,
        'exact_match_rate': exact_matches / max(len(per_clip_results), 1),
        'within_one_rate': within_one / max(len(per_clip_results), 1),
        'per_clip_results': per_clip_results,
    }

    results_path = output_dir / "inference_results.json"
    with open(results_path, 'w') as f:
        json.dump(results_json, f, indent=2)
    print(f"  Results saved to: {results_path}")

    print("\n" + "="*60)
    print("INFERENCE COMPLETE")
    print("="*60)


# =============================================================================
# Distributed Training Setup
# =============================================================================
def setup_distributed():
    """
    Initialize distributed training.

    Returns:
        Tuple of (rank, world_size, local_rank, is_main_process)
    """
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
    else:
        # Single GPU or CPU mode
        rank = 0
        world_size = 1
        local_rank = 0

    is_main_process = (rank == 0)

    # Initialize process group for multi-GPU
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl', init_method='env://')
        if is_main_process:
            print(f"Initialized distributed training: world_size={world_size}, backend=nccl")

    return rank, world_size, local_rank, is_main_process


def cleanup_distributed():
    """Cleanup distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def reduce_metrics(metrics_dict, world_size, device):
    """
    Reduce metrics across all processes using all_reduce.

    Args:
        metrics_dict: Dictionary of metrics (int/float values)
        world_size: Number of processes
        device: Device for tensor operations

    Returns:
        Reduced metrics dictionary with averaged values
    """
    if world_size == 1:
        return metrics_dict

    reduced = {}
    for key, value in metrics_dict.items():
        if isinstance(value, (int, float)):
            tensor = torch.tensor(float(value), device=device)
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            reduced[key] = (tensor / world_size).item()
        else:
            # Keep non-numeric values as-is
            reduced[key] = value

    return reduced


# =============================================================================
# Main Training
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Unified detector training with track-aware supervision (SAM3 or YOLO)"
    )

    # Model type argument
    parser.add_argument("--model-type", type=str, default="sam3",
                        choices=["sam3", "yolo", "deformable_detr"],
                        help="Detector type to use: 'sam3', 'yolo', or 'deformable_detr'")
    parser.add_argument("--yolo-checkpoint", type=str, default=None,
                        help="Path to YOLO checkpoint (required for --model-type yolo)")
    parser.add_argument("--resume-checkpoint", type=str, default=None,
                        help="Resume training from a saved checkpoint_epoch_XXX.pt")

    # Deformable DETR arguments (--model-type deformable_detr)
    parser.add_argument("--ddetr-backbone", type=str, default="resnet50",
                        choices=["resnet18", "resnet50", "resnet101"],
                        help="ResNet backbone for Deformable DETR (default: resnet50)")
    parser.add_argument("--ddetr-checkpoint", type=str, default=None,
                        help="Deformable DETR checkpoint (.pth). If omitted, "
                             "uses ImageNet-pretrained backbone only.")
    parser.add_argument("--ddetr-num-classes", type=int, default=2,
                        help="Number of classes for Deformable DETR (default: 2 = bg + object)")
    parser.add_argument("--ddetr-num-queries", type=int, default=300,
                        help="Number of object queries (default: 300)")
    parser.add_argument("--ddetr-num-feature-levels", type=int, default=4,
                        help="Number of multi-scale feature levels (default: 4)")
    parser.add_argument("--ddetr-hidden-dim", type=int, default=256,
                        help="Transformer hidden dimension (default: 256)")
    parser.add_argument("--ddetr-target-short-edge", type=int, default=None,
                        help="Override DDT short-edge resize target (default: 800). "
                             "Increase for tiny objects (e.g. 1280 for SpotGEOv2 satellites). "
                             "Cost: ~quadratic in encoder FLOPs.")
    parser.add_argument("--ddetr-max-long-edge", type=int, default=None,
                        help="Override DDT long-edge cap (default: 1332). "
                             "Should scale with --ddetr-target-short-edge "
                             "(rule of thumb: ~1.6x).")

    # Data arguments
    parser.add_argument("--video-root", type=str, required=True)
    parser.add_argument("--domain", type=str, required=True)
    parser.add_argument("--annotations-root", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="./detector_tracks")

    # LoRA arguments (SAM3 only)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--lora-checkpoint", type=str, default=None,
                        help="Path to LoRA checkpoint to load")
    parser.add_argument("--lora-target", type=str, default="full",
                        choices=["full", "vision", "language", "decoder", "from_checkpoint"],
                        help="Which part of model to inject LoRA into. "
                             "'from_checkpoint' auto-detects from checkpoint keys.")

    # Training arguments
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-warmup-epochs", type=int, default=5,
                        help="Linear LR warmup epochs within teacher-student phase.")
    parser.add_argument("--lr-warmup-start-factor", type=float, default=0.1,
                        help="Starting LR factor for warmup (e.g., 0.1 means 10%% of --lr).")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=1008)
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Maximum number of frames to load per clip (None = load all frames)")
    parser.add_argument("--frame-offset", type=int, default=0,
                        help="Skip this many frames from the start of each clip. "
                             "Applied only when the clip has enough frames "
                             "(offset + max_frames <= total). Default is 0 (process from beginning).")
    parser.add_argument("--auto-frame-offset", type=int, default=None,
                        help="Automatically set frame offset to N frames before the first GT track. "
                             "If set, overrides --frame-offset. E.g., --auto-frame-offset 10 starts "
                             "10 frames before the first annotated track.")
    parser.add_argument("--all-windows", action="store_true",
                        help="Train on ALL frames of each clip by tiling non-overlapping "
                             "max_frames-sized windows. Each window contributes a separate "
                             "training sample with its own per-window target_count and "
                             "pseudo-labels (cached per (clip, window) when --freeze-pseudo-labels). "
                             "Overrides --auto-frame-offset / --frame-offset. Useful for sparse-GT "
                             "domains (e.g. elwha) where a single 100-frame window usually contains "
                             "zero directional crossings.")
    parser.add_argument("--max-zero-target-frac", type=float, default=1.0,
                        help="When --all-windows is on, cap the fraction of training units "
                             "whose count target is zero. e.g. 0.15 means zero-target windows "
                             "will be at most 15%% of the post-filter training set; positive-"
                             "target windows are always kept. Subsampling is deterministic "
                             "(seed=42). Default 1.0 = no filtering. Set to e.g. 0.15 on sparse-"
                             "GT domains so the model isn't drowned by 'suppress everything' "
                             "supervision from windows with no directional crossings.")
    parser.add_argument("--num-clips", type=int, default=None)
    parser.add_argument("--cv-split-file", type=str, default=None,
                        help="Path to a CV split JSON file (from exp_rolling_cv_splits.py). "
                             "Overrides --num-clips. Training uses train_clips; the val/test "
                             "clips are held out. Applies to all --model-type values.")
    parser.add_argument("--cv-eval-split", type=str, default=None,
                        choices=["train", "val", "test"],
                        help="Which split of --cv-split-file to evaluate in --inference-only mode "
                             "(default: test). Only used with --cv-split-file.")
    parser.add_argument("--text-prompt", type=str, default="sonarfish")

    # DINOv2 arguments
    parser.add_argument("--dino-weight", type=float, default=1.0)
    parser.add_argument("--dino-out-dim", type=int, default=256,
                        help="Output dimension for DINO head. Lower values (256) are easier to learn. "
                             "Higher values (4096+) require more epochs but may capture finer features.")
    parser.add_argument("--teacher-temp", type=float, default=0.04)
    parser.add_argument("--teacher-temp-warmup-from", type=float, default=0.07,
                        help="Teacher temp at DINO start; linearly annealed to --teacher-temp")
    parser.add_argument("--teacher-temp-warmup-epochs", type=int, default=10,
                        help="Epochs to linearly anneal teacher temp from warmup to final")
    parser.add_argument("--student-temp", type=float, default=0.1)
    parser.add_argument("--center-momentum", type=float, default=0.99,
                        help="Center EMA momentum for DINO loss (0.99 for LoRA, 0.9 for full)")
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--dino-warmup-epochs", type=int, default=5,
                        help="Epochs to train with ONLY track loss before enabling DINO. "
                             "Lets student learn meaningful features first so DINO has a signal.")
    parser.add_argument("--aug-strength", type=float, default=1.0,
                        help="Student augmentation strength (0=none, 1=full DINO augmentation). "
                             "CRITICAL for DINO loss to decrease - student must see different view than teacher.")
    parser.add_argument("--num-local-crops", type=int, default=6)
    parser.add_argument("--global-crop-scale-min", type=float, default=0.5)
    parser.add_argument("--global-crop-scale-max", type=float, default=1.0)
    parser.add_argument("--local-crop-scale-min", type=float, default=0.2)
    parser.add_argument("--local-crop-scale-max", type=float, default=0.5)
    parser.add_argument("--global-crop-size", type=int, default=320)
    parser.add_argument("--local-crop-size", type=int, default=128)
    parser.add_argument("--motion-aware-crop-prob", type=float, default=0.7)
    parser.add_argument("--student-blur-prob", type=float, default=0.15)
    parser.add_argument("--teacher-blur-prob", type=float, default=0.1)
    parser.add_argument("--student-color-jitter-prob", type=float, default=0.6)
    parser.add_argument("--dino-lora-delta-only", action="store_true",
                        help="Compute DINO loss on LoRA-delta features only (not full backbone output). "
                             "This gives DINO a cleaner signal when student/teacher share frozen weights, "
                             "since the difference between them comes entirely from LoRA adaptation. "
                             "Requires ~2x backbone compute for DINO but improves signal quality.")
    parser.add_argument("--dino-delta-scale", type=float, default=1.0,
                        help="Scale factor for LoRA delta features before DINO head (only used with "
                             "--dino-lora-delta-only). LoRA deltas are typically small; scaling up "
                             "can help DINO head produce non-uniform outputs. Try 10-100.")
    parser.add_argument("--init-lora-B-std", type=float, default=0.0,
                        help="Initialize lora_B with small non-zero values (std of normal init). "
                             "Required for --dino-lora-delta-only when checkpoint has no vision_backbone "
                             "LoRA. Set to 0.01-0.02 for non-zero delta at start. Default 0 = zeros.")

    # Track-aware loss arguments
    parser.add_argument("--track-weight", type=float, default=1.0)
    parser.add_argument("--count-loss-weight", type=float, default=5.0,
                        help="Weight for the overall count loss in total loss")
    parser.add_argument("--count-target-type", type=str, default="unique",
                        choices=["unique", "directed", "net", "max_dir"],
                        help="Per-clip count target the count loss is driven toward. "
                             "'unique' (default, legacy) = len(unique GT track ids); "
                             "'directed' = # GT tracks that cross x=0.5 (up+down — matches metric); "
                             "'net' = |# tracks crossing right-to-left - # crossing left-to-right| "
                             "(matches the published fishery net-count metric); "
                             "'max_dir' = max(up, down) (dominant-direction count). "
                             "'directed'/'net'/'max_dir' require image width per clip "
                             "(read from the first frame).")
    parser.add_argument("--count-loss-warmup-epochs", type=int, default=0,
                        help="Epochs to linearly ramp count loss weight from start factor to full. "
                             "0 means no warmup (use full weight from start).")
    parser.add_argument("--count-loss-warmup-start-factor", type=float, default=0.1,
                        help="Starting factor for count loss warmup (e.g., 0.1 means 10%% of --count-loss-weight)")
    parser.add_argument("--track-count-method", type=str, default="soft_sum",
                        choices=["soft_sum", "per_frame_track", "temporal_iou", "cluster", "straight_through"],
                        help="Count-loss method. GRADIENT-BEARING: 'soft_sum' (default) = per-frame "
                             "sum of all top-K query confidences vs target; 'per_frame_track' = "
                             "per-frame sum of track-matched confidences vs target (gradient flows "
                             "to every box in every frame a trajectory visits). METRIC-ONLY in this "
                             "trainer (logged clip-level count, NO training gradient — their inputs "
                             "are detached): 'temporal_iou', 'cluster', 'straight_through'; combine "
                             "with --count-method-legacy-gradient to also apply the generic "
                             "per-frame soft_sum gradient under these names (YOLO-lineage historical "
                             "behavior).")
    parser.add_argument("--count-method-legacy-gradient", action="store_true",
                        help="With a metric-only --track-count-method (temporal_iou/cluster/"
                             "straight_through), also apply the generic per-frame top-K soft-count "
                             "gradient (identical to soft_sum). This reproduces the YOLO-lineage "
                             "historical behavior in which the named methods silently trained with "
                             "the generic gradient; without it they contribute no count gradient "
                             "(SAM3 submission-lineage behavior).")
    parser.add_argument("--track-count-iou-threshold", type=float, default=0.3,
                        help="IoU threshold for temporal_iou method (default 0.3)")
    parser.add_argument("--track-count-cluster-similarity", type=float, default=0.5,
                        help="Spatial similarity scale for --track-count-method cluster. The two "
                             "trainers this file replaces disagreed here (0.5 in the YOLO lineage, "
                             "0.1 in the SAM3 lineage); 0.5 is the default so YOLO-lineage numbers "
                             "reproduce. Pass 0.1 to reproduce SAM3-lineage cluster metrics. "
                             "Metric-only: this method logs a count, it does not drive gradients.")
    parser.add_argument("--track-count-temperature", type=float, default=5.0,
                        help="Temperature for soft operations in track count methods (default 5.0)")
    parser.add_argument("--track-count-min-length", type=int, default=3,
                        help="Minimum frames for a detection chain to count as track (temporal_iou, default 3)")
    parser.add_argument("--ste-confidence-threshold", type=float, default=0.5,
                        help="Confidence threshold for straight_through method. Detections above this "
                             "threshold contribute ~1 to soft count, below contribute ~0. (default 0.5)")
    parser.add_argument("--count-penalty-weight", type=float, default=1.0,
                        help="Weight for the count penalty term within count loss")
    parser.add_argument("--overcounting-penalty-weight", type=float, default=0.0,
                        help="Weight for hard quadratic overcounting penalty: weight * max(0, n_tracks - target)^2. "
                             "NOTE: computed from Python ints inside the clip-level LOGGING-ONLY "
                             "count block — it shapes the logged count metric, not the gradient.")
    parser.add_argument("--undercounting-penalty-weight", type=float, default=0.0,
                        help="Weight for hard quadratic undercounting penalty: weight * max(0, target - n_tracks)^2. "
                             "NOTE: computed from Python ints inside the clip-level LOGGING-ONLY "
                             "count block — it shapes the logged count metric, not the gradient.")
    parser.add_argument("--untracked-penalty-weight", type=float, default=0.5)
    parser.add_argument("--background-loss-weight", type=float, default=0.3)
    parser.add_argument("--adaptive-bg-scale", type=float, default=0.5,
                        help="How much to increase background loss per unit of overcounting. "
                             "E.g., 0.5 means +50%% background weight per extra track above GT count.")
    parser.add_argument("--count-guided-pseudolabels", action="store_true",
                        help="Only use top-K tracks for supervision where K=target_count. "
                             "Aligns pseudo-labels with GT count signal.")
    parser.add_argument("--no-count-guided-pseudolabels", dest="count_guided_pseudolabels",
                        action="store_false",
                        help="Explicitly DISABLE count-guided top-K pseudo-label selection, "
                             "overriding an EARLIER --count-guided-pseudolabels on the same "
                             "command line (same pattern as --no-freeze-pseudo-labels: the "
                             "exp_yolo_*_offline_bytetrack_hungarian.sh scripts hard-code the "
                             "store_true and appended flags cannot undo it). Used by the "
                             "trajectory-only arm of the 2x2 ablation, where the GT count "
                             "must reach NO training consumer: pair with --count-loss-weight 0 "
                             "and --adaptive-bg-scale 0.")
    # ---- Count-target SOURCE (4-arm "unsupervised count" decider) ----
    parser.add_argument("--count-target-source", type=str, default="gt",
                        choices=["gt", "harvest", "const", "teacher_mass", "motion", "source_model"],
                        help="Where the per-window count target comes from. 'gt' (default) = "
                             "the GT count from gt.txt (--count-target-type). 'harvest' = the "
                             "SELF-count: the number of pseudo-label tracks the harvest tracker "
                             "produced for this (clip, window) the FIRST time it was harvested "
                             "(epoch 1 for the arms), pinned for every later epoch "
                             "(persisted in checkpoints) so it anchors the count loss and the "
                             "count-guided top-K even when labels are re-harvested (EMA policy). "
                             "No target label of any kind is consumed. 'const' = one scalar for "
                             "every window, --count-target-const (e.g. a dataset-level mean). "
                             "The resolved target feeds EVERY consumer exactly as the GT count "
                             "does (count loss, top-K, adaptive bg, logging n_gt); --count-noise-* "
                             "is applied on top of whichever source is chosen. gt.txt is still "
                             "read for the [count-source] diagnostic line only. 'teacher_mass' = "
                             "the EMA label teacher's own confidence mass on the window (mean over "
                             "frames of the sum of the teacher's detection confidences), recomputed "
                             "EVERY epoch under no_grad — a count-free trust-region on confidence "
                             "mass rather than a count; requires --pseudo-label-source ema, feeds "
                             "ONLY the count loss (hard error with --count-guided-pseudolabels; "
                             "--count-noise-* does not apply). 'source_model' = the FROZEN SOURCE "
                             "detector's own per-window track count, emitted ONCE (before adaptation) "
                             "over the unlabeled target windows at a label-free operating point and "
                             "cached in --count-source-cache; a fixed, source-derived anchor the "
                             "student cannot inflate (fixes teacher_mass's student-following defect). "
                             "TRACE-U. No target label of any kind is "
                             "consumed; hard error with --count-guided-pseudolabels.")
    parser.add_argument("--count-source-cache", type=str, default=None,
                        help="With --count-target-source source_model: path to a JSON mapping "
                             "clip name -> integer per-window count c_w, produced offline by the "
                             "frozen source detector (traceu_count_cache.py). Required for that mode.")
    # ---- TRACE-U P2: interior-hole ignore ----
    parser.add_argument("--interior-hole-ignore", action="store_true",
                        help="Mask interior-gap boxes of confirmed tracks out of the background "
                             "penalty. Harvest forensics: ~52%% of missed GT boxes are short "
                             "interior holes inside tracks that already exist, currently "
                             "supervised as BACKGROUND at the true object's location. This adds NO "
                             "positive gradient (unlike --trajectory-proposal-weight); it only "
                             "stops penalising queries that fall on the interpolated box. Fully "
                             "unsupervised (uses only the frozen harvest). Default off = identical.")
    parser.add_argument("--interior-hole-ignore-iou", type=float, default=0.5,
                        help="IoU above which an unmatched query is treated as landing on an "
                             "interior-hole box and spared the background penalty (default 0.5).")
    parser.add_argument("--interior-hole-max-gap", type=int, default=30,
                        help="Only interpolate interior gaps up to this many frames (default 30, "
                             "matching the harvest max_age; longer gaps are left as background).")
    # ---- Lever C: detector-INDEPENDENT count from motion energy ----
    # 'motion' = per-window count of temporal-difference blobs (|I_t - I_{t-1}| ->
    # robust MAD threshold -> min-area filter -> connected components), aggregated
    # over frames (median by default). Computed once per window and cached
    # (persisted in checkpoints). Unlike harvest/teacher_mass it carries
    # information the detector does not have, so it can feed the count loss,
    # the top-K budget AND --fn-recovery-weight (count -> recall).
    parser.add_argument("--motion-count-thresh-k", type=float, default=4.0,
                        help="motion count: threshold = median + k * MAD of the frame-difference image")
    parser.add_argument("--motion-count-min-area", type=int, default=30,
                        help="motion count: drop blobs smaller than this many pixels (at --image-size)")
    parser.add_argument("--motion-count-agg", type=str, default="median", choices=["median", "p90", "max"],
                        help="motion count: how per-frame blob counts aggregate to the window count")
    # ---- Lever D: count-consistency clip weighting ----
    parser.add_argument("--count-consistency-tau", type=float, default=0.0,
                        help="> 0 weights each window's losses by w = 1/(1 + |n_tracks - target|/tau): "
                             "windows whose harvest disagrees with the (self-derived) count target "
                             "are down-weighted. 0 = off.")
    parser.add_argument("--count-target-const", type=int, default=0,
                        help="With --count-target-source const: the per-window target count "
                             "(a positive integer; e.g. the dataset-level mean objects/window, "
                             "rounded). Must be > 0.")
    # ---- Symmetric count-guided selection (promotion) ----
    parser.add_argument("--count-guided-promote", action="store_true",
                        help="Make count-guided pseudo-label selection SYMMETRIC: when the "
                             "harvest has FEWER tracks than the count target, promote the "
                             "(target - n_tracks) best sub-tier candidates into the supervised "
                             "set instead of leaving the deficit unused. Candidates = tracks that "
                             "cleared the tracker's min_hits but failed --pseudo-min-track-length / "
                             "--pseudo-min-track-conf, plus sub-min_hits tracklets, ranked by "
                             "mean confidence then length. Promoted boxes are removed from the "
                             "untracked-penalty pool. Only fires with --count-guided-pseudolabels "
                             "and target > 0; candidates are captured at harvest time and frozen "
                             "with the labels.")
    parser.add_argument("--count-guided-promote-min-length", type=int, default=2,
                        help="Promotion candidates shorter than this (in detections) are never "
                             "promoted (default 2: single-detection fragments are excluded).")
    # ---- Count-calibrated per-clip harvest gates ----
    parser.add_argument("--count-calibrated-gates", action="store_true",
                        help="Choose the harvest tracker's (high, low) detection gates PER "
                             "(clip, window) from the count target: re-run the CPU tracker on the "
                             "same cached detections over a multiplicative ladder around the "
                             "nominal --track-high/low-thresh and keep the rung whose post-filter "
                             "track count is closest to the target (tie-break: a small surplus, "
                             "so top-K selection stays live). The detector is run once at "
                             "min(ladder) x low so rungs below nominal are possible; the "
                             "student's own detections are re-filtered at the nominal low so the "
                             "top-K query budget is unchanged. Chosen gates are cached with the "
                             "frozen labels and logged as [count-gates]. Requires target > 0; "
                             "falls back to the nominal gates otherwise.")
    parser.add_argument("--count-gates-ladder", type=str,
                        default="0.5,0.71,1.0,1.41,2.0,2.83,4.0,5.66,8.0,11.3,16.0",
                        help="Comma-separated multiplicative factors applied to BOTH nominal "
                             "gates for --count-calibrated-gates (factor 1.0 must be present).")
    parser.add_argument("--use-gt-supervision", action="store_true",
                        help="Use ground-truth boxes (from gt.txt) as supervision targets "
                             "instead of tracker-derived pseudo-labels. Bypasses the entire "
                             "tracker / count-guided pseudo-label flow. Diagnostic mode for "
                             "verifying the training pipeline learns at all on a given clip "
                             "set, independent of pseudo-label quality.")

    # ---- Count-only ablation (tracker-free) ----
    parser.add_argument("--count-only-loss", type=str, default="none",
                        choices=["none", "window", "frame"],
                        help="Tracker-free per-frame count loss that produces gradients even with "
                             "--track-weight 0 (the normal per-frame count loss is gated inside the "
                             "track-loss block). 'window': every frame's soft detection count is "
                             "regressed to the window's GT unique fish count. 'frame': each frame's "
                             "soft count is regressed to that frame's GT box count. Weighted by "
                             "--count-loss-weight (incl. its warmup).")
    parser.add_argument("--count-only-topk", type=int, default=0,
                        help="For --count-only-loss: if > 0, sum only the top-K query/anchor "
                             "sigmoids per frame. If 0, sum over all.")
    parser.add_argument("--count-only-threshold", type=float, default=0.0,
                        help="For --count-only-loss: if > 0, use the THRESHOLD-MATCHED count loss "
                             "(compute_threshold_count_loss) instead of the sum-of-sigmoids loss. "
                             "Regresses the smooth count of queries/anchors whose sigmoid >= this "
                             "threshold toward the target, so the loss counts detections AT the eval "
                             "operating point (set this to the predict.py --score-threshold, e.g. 0.3). "
                             "This removes the sum-of-sigmoids degeneracy where confidence spreads "
                             "across many sub-threshold queries. 0 = disabled (use the sum/top-K loss).")
    parser.add_argument("--count-only-temperature", type=float, default=0.3,
                        help="Temperature (tau) for the threshold-matched count loss soft step. "
                             "Smaller = closer to a hard supra-threshold count but narrower gradient "
                             "band (tau=0.1 is inert from a cold prior; 0.3 keeps gradient reachable "
                             "for queries self-training has lifted near the threshold). Validated in "
                             "test_count_only_peakedness.py: with self-training warming queries near "
                             "the threshold, tau in [0.1,0.5] all calibrate the count to the target.")

    # ---- False-negative recovery loss (all model types) ----
    parser.add_argument("--fn-recovery-weight", type=float, default=0.0,
                        help="Weight for false negative recovery loss. When undercounting "
                             "(n_tracks < target), this loss encourages 'borderline' queries (ranked "
                             "just below top-K) to increase their confidence, helping recover missed "
                             "detections. 0 = disabled.")
    parser.add_argument("--fn-recovery-margin", type=int, default=5,
                        help="Number of additional queries beyond top-K to consider as potential false "
                             "negatives. Larger values consider more candidates but may include more noise.")
    parser.add_argument("--fn-recovery-temperature", type=float, default=1.0,
                        help="Temperature for weighting borderline candidates. Lower = focus on the "
                             "highest-ranked borderline candidate. Higher = more uniform weighting.")
    parser.add_argument("--fn-recovery-trigger", type=str, default="window",
                        choices=["window", "frame"],
                        help="What the FN-recovery deficit compares target_count against. 'window' "
                             "(default; what every historical arm ran) = n_tracks, the window's "
                             "harvest cardinality — the trigger is then suppressed by surplus/junk "
                             "tracks even in frames that are missing objects. 'frame' = the number "
                             "of pseudo-label boxes present in THIS frame, so the term fires where "
                             "recall is actually missing. Measured (CFC22 "
                             "kenai-channel): window fires in 17.4%% of windows, frame in 64.3%% of "
                             "frames, and 52%% of missed GT boxes are interior holes inside an "
                             "already-harvested track.")

    # ---- Query-level count loss (runs alongside the track-loss count term) ----
    parser.add_argument("--query-count-loss-weight", type=float, default=0.0,
                        help="Weight for query-level count loss computed over ALL queries/anchors (not "
                             "just the filtered top-K). Provides gradient to queries below the "
                             "confidence threshold, so the model can 'activate' more queries when "
                             "undercounting. 0 = disabled. This is ADDITIVE to the per-frame count "
                             "term, not an alternative to it.")
    parser.add_argument("--query-count-soft-topk", type=int, default=0,
                        help="For query-level count loss: if > 0, only use top-K queries for the soft "
                             "count (more stable). If 0, use all queries (full gradient flow, noisier).")

    # ---- Trajectory proposal loss (SAM3 only; needs an EMA teacher) ----
    parser.add_argument("--trajectory-proposal-weight", type=float, default=0.0,
                        help="Weight for trajectory proposal loss (0 = disabled). When > 0, the EMA "
                             "teacher runs inference to build tracks, and gap-filling proposals are "
                             "used as soft positive supervision for the student. --model-type sam3 only.")
    parser.add_argument("--trajectory-interp-target", type=float, default=0.7,
                        help="Soft classification target for interpolated trajectory proposals")
    parser.add_argument("--trajectory-extrap-target", type=float, default=0.5,
                        help="Base soft classification target for extrapolated trajectory proposals")
    parser.add_argument("--trajectory-max-extrap-gap", type=int, default=3,
                        help="Max frames to extrapolate beyond last detection in a track")
    parser.add_argument("--trajectory-min-track-hits", type=int, default=5,
                        help="Minimum track hits before trusting a track's trajectory for proposals")
    parser.add_argument("--trajectory-warmup-epochs", type=int, default=5,
                        help="Epochs before enabling trajectory proposals (let tracker stabilize)")
    parser.add_argument("--trajectory-extrap-decay", type=float, default=2.0,
                        help="Exponential decay constant for extrapolation confidence")

    # ---- Vanilla self-training detection loss (tracker-free) ----
    parser.add_argument("--self-train-weight", type=float, default=0.0,
                        help="Weight for the vanilla self-training detection loss: per-frame "
                             "confident detections (NO trajectory association / tracker) are used "
                             "as pseudo-labels for a Hungarian-matched CE+bbox+GIoU detection loss "
                             "(compute_track_aware_loss). Supplies the localization signal a pure "
                             "count loss lacks, without any tracking. 0 = disabled.")
    parser.add_argument("--self-train-source", type=str, default="student",
                        choices=["student", "frozen", "ema"],
                        help="Pseudo-label source for --self-train-weight. 'student' (default, most "
                             "apples-to-apples with TRACE, which harvests student detections then "
                             "tracks them): the student's own per-frame detections. 'frozen': a "
                             "frozen copy of the source checkpoint (--self-train-frozen-checkpoint "
                             "or the initial --yolo-checkpoint). 'ema': an EMA (mean-teacher) copy "
                             "of the student, updated after each optimizer step at --ema-decay.")
    parser.add_argument("--self-train-frozen-checkpoint", type=str, default=None,
                        help="Checkpoint for --self-train-source frozen (defaults to --yolo-checkpoint).")
    parser.add_argument("--self-train-conf-thresh", type=float, default=None,
                        help="Confidence threshold for self-training pseudo-labels. Detections with "
                             "score >= this become per-frame pseudo-boxes. Model-type dependent "
                             "default: 0.1 for yolo/deformable_detr (matches the tracker low_thresh, "
                             "so self-training sees the same detection pool TRACE feeds its tracker) "
                             "and 0.3 for sam3 (the SAM3 EMA-teacher recipe). Pass explicitly to pin.")
    parser.add_argument("--freeze-pseudo-labels", action="store_true",
                        help="Generate tracker-derived pseudo-labels once on the first epoch "
                             "a clip is seen, cache them, and reuse on every subsequent "
                             "epoch. Eliminates the moving-target problem where tracker output "
                             "changes each epoch as the model changes, which causes CE loss to "
                             "chase a drifting supervision signal.")
    parser.add_argument("--no-freeze-pseudo-labels", dest="freeze_pseudo_labels",
                        action="store_false",
                        help="Explicitly DISABLE pseudo-label freezing, overriding an EARLIER "
                             "--freeze-pseudo-labels on the same command line. Needed because "
                             "exp_yolo_*_offline_bytetrack_hungarian.sh hard-code "
                             "--freeze-pseudo-labels, and a store_true cannot be undone by "
                             "appending flags; the EMA-label campaign appends this to turn "
                             "freezing back off. The dest's default (False) is still owned by the "
                             "store_true above, which argparse initializes first.")
    parser.add_argument("--freeze-self-train-labels", action="store_true",
                        help="With --freeze-pseudo-labels: ALSO cache the tracker-free "
                             "self-training pseudo-boxes (--self-train-weight > 0) per (clip, "
                             "window) at --freeze-pseudo-labels-from-epoch and reuse them on every "
                             "later epoch, exactly as the tracker-derived labels are. Without this "
                             "flag the self-training boxes are re-harvested from the current "
                             "--self-train-source every epoch even in a frozen run (historical "
                             "behavior of the earlier count-only runs). The 2x2 count-only "
                             "arms set it so that 'TRACE minus trajectory association' freezes the "
                             "SAME epoch-1 detection pool TRACE's tracker consumed, rather than "
                             "differing from the frozen TRACE arm in label freshness too.")
    parser.add_argument("--freeze-pseudo-labels-from-epoch", type=int, default=1,
                        help="With --freeze-pseudo-labels, the epoch at which labels get cached "
                             "(default 1 = 'freeze after epoch 0'). Earlier epochs refresh normally. "
                             "Matters when a detector's pseudo-label supply RAMPS UP rather than "
                             "starting rich (SAM3 does; see the SAM3 trainer's copy of this flag), "
                             "because freezing at epoch 1 would then freeze an almost-empty set.")
    parser.add_argument("--pseudo-label-source", type=str, default="student",
                        choices=["student", "ema"],
                        help="Which detector harvests the per-frame detections that the tracker "
                             "converts into pseudo-labels. 'student' (default; the recipe behind "
                             "every reported TRACE run): the model being trained, so labels are "
                             "re-derived from the current detector each epoch. 'ema': a mean-teacher "
                             "copy of the student, initialized from --yolo-checkpoint and moved "
                             "toward the student after every optimizer step at "
                             "--pseudo-label-ema-decay. Together with --freeze-pseudo-labels (labels "
                             "harvested once, then cached) these give the three label-refresh "
                             "policies. YOLO only.")
    parser.add_argument("--pseudo-label-ema-decay", type=float, default=None,
                        help="EMA decay for --pseudo-label-source ema (default: --ema-decay). "
                             "For yolo/deformable_detr this decays the dedicated pseudo-label "
                             "teacher; for sam3 the label teacher IS the DINO mean-teacher, whose "
                             "decay is --ema-decay, so this flag is ignored there.")
    parser.add_argument("--save-ema-weights", action="store_true",
                        help="Write the EMA teacher's weights to the periodic and best checkpoints "
                             "instead of the student's. Only meaningful with --pseudo-label-source "
                             "ema (yolo/deformable_detr) — without it the EMA teacher only produces "
                             "pseudo-labels and the exported detector is still the raw student. "
                             "Use this when 'the adapted detector is EMA-updated' should describe "
                             "the checkpoint you evaluate, not just the labelling path.")
    parser.add_argument("--pseudo-min-track-length", type=int, default=1,
                        help="Quality filter: drop tracker-derived tracks shorter than N "
                             "frames before they become supervision targets. Default 1 = "
                             "no filtering. Higher values keep only persistent tracks.")
    parser.add_argument("--pseudo-min-track-conf", type=float, default=0.0,
                        help="Quality filter: drop tracker-derived tracks with average "
                             "detection confidence below this value. Default 0 = no "
                             "filtering. Higher values keep only confidently-tracked targets.")
    parser.add_argument("--no-bg-untracked-rescaling", action="store_true",
                        help="Disable the magnitude-rescaling that pegs scaled_background "
                             "and scaled_untracked to ~track_loss_magnitude. With rescaling "
                             "the suppression terms always equal track_loss * weight, which "
                             "summed across hundreds of unmatched preds overwhelms CE on the "
                             "few matched preds — the model collapses to zero confidence. "
                             "Disabling restores raw bg/untracked magnitudes (much smaller) "
                             "so CE actually wins. Recommended when fine-tuning a calibrated "
                             "detector (e.g., the YOLO smoketest path).")
    parser.add_argument("--yolo-trainable-only-cls", action="store_true",
                        help="DEPRECATED: equivalent to --yolo-trainable-set cls. "
                             "Freeze YOLO backbone, neck, and box-regression head; only "
                             "the classification head (.cv3.*) is trainable.")
    parser.add_argument("--yolo-trainable-set", type=str, default="full",
                        choices=["cls", "head", "head_neck", "full"],
                        help="Which YOLO parameters to make trainable. "
                             "'cls' = Detect.cv3 only (cls head, ~16%% of params); "
                             "'head' = full Detect head (cv2+cv3, ~40%%); "
                             "'head_neck' = Detect head + neck/FPN (~70%%, backbone frozen); "
                             "'full' = entire model (default). Trainable scope shapes how "
                             "much room per_frame_track has to move beyond CE amplification.")
    parser.add_argument("--count-noise-sigma", type=float, default=0.0,
                        help="Relative std-dev of multiplicative noise applied to target_count per clip. "
                             "0 disables. Perturbation is deterministic per (clip_name, count-noise-seed).")
    parser.add_argument("--count-noise-mode", type=str, default="gaussian",
                        choices=["gaussian", "under_only", "over_only", "fixed_pct", "bucket", "additive",
                                 "additive_up", "additive_down", "scale", "zero"],
                        help="Noise model: gaussian = N(0, sigma^2); under_only = -|N(0, sigma^2)| "
                             "(simulates annotator undercount); over_only = +|N(0, sigma^2)|; "
                             "fixed_pct = exactly +/-sigma with per-clip random sign "
                             "(+/-10/20/30%% arms); bucket = interval counts, "
                             "count replaced by the midpoint of its --count-bucket-width bucket "
                             "(sigma ignored; bucketing active whenever mode=bucket); "
                             "additive = count +/- round(sigma) fish with per-clip random "
                             "sign (sigma in FISH, corrupts every nonzero count); "
                             "additive_up/additive_down = same magnitude but EVERY clip "
                             "shifted the same direction (systematic over/under-count).")
    parser.add_argument("--count-noise-seed", type=int, default=0,
                        help="Seed for per-clip count noise. Vary this to get different noisy-label draws.")
    parser.add_argument("--count-noise-frac", type=float, default=1.0,
                        help="For --count-noise-mode scale: fraction of clips (deterministic per-clip "
                             "draw) that receive the corruption; the rest keep clean labels.")
    parser.add_argument("--count-bucket-width", type=int, default=5,
                        help="Bucket width for --count-noise-mode bucket: 0 stays 0, then "
                             "[1..w]->midpoint, [w+1..2w]->midpoint, ... (default 5: 1-5->3, 6-10->8).")
    parser.add_argument("--track-ce-weight", type=float, default=2.0,
                        help="BCE weight inside track loss (DETR default=20, lower for LoRA)")
    parser.add_argument("--track-bbox-weight", type=float, default=1.0,
                        help="L1 box weight inside track loss (DETR default=5)")
    parser.add_argument("--track-giou-weight", type=float, default=0.5,
                        help="GIoU weight inside track loss (DETR default=2)")
    parser.add_argument("--max-track-queries", type=int, default=100,
                        help="Max queries kept for differentiable track loss (caps top-K)")
    parser.add_argument("--drop-loss-prob", type=float, default=0.4)
    parser.add_argument("--drop-loss-epochs", type=int, default=10)

    # Tracker arguments (strict - used after warmup)
    parser.add_argument("--track-iou-threshold", type=float, default=DEFAULT_IOU_THRESHOLD)
    parser.add_argument("--track-max-age", type=int, default=DEFAULT_MAX_AGE)
    parser.add_argument("--track-min-hits", type=int, default=DEFAULT_MIN_HITS)
    parser.add_argument("--track-high-thresh", type=float, default=DEFAULT_CONF_THRES_HIGH)
    parser.add_argument("--track-low-thresh", type=float, default=DEFAULT_CONF_THRES_LOW)
    parser.add_argument("--track-angle-gate", type=float, default=DEFAULT_ANGLE_GATE_THRESHOLD)
    parser.add_argument("--tracker-type", type=str, default="kalman",
                        choices=["kalman", "bytetrack", "sam3", "slds", "kalman_mixture"],
                        help="Tracker backend: 'kalman' (default, angle-gated), 'bytetrack' (ByteTrack), "
                             "'sam3' (SAM3's native memory tracker; requires --model-type sam3), "
                             "'slds' (Switching Linear Dynamical System), 'kalman_mixture' (bank of "
                             "Kalman filters). None of these have trainable parameters — the tracker "
                             "is a fixed association function in every backend.")
    parser.add_argument("--tracker-slds-modes", type=str, default="cruise,dart,hover,current_fast,current_slow",
                        help="SLDS dynamics modes (comma-separated). Choices: cruise, dart, hover, current_fast, current_slow")
    parser.add_argument("--tracker-slds-initial-mode", type=str, default="cruise",
                        help="SLDS initial dynamics mode (default: cruise)")
    parser.add_argument("--tracker-kalman-mix-filters", type=str, default="low_noise,medium_noise,high_noise,directional",
                        help="Kalman mixture filter configs (comma-separated)")
    parser.add_argument("--tracklet-stitching", action="store_true",
                        help="Offline tracker: after each clip's causal tracking pass, merge "
                             "fragmented tracklets whose endpoints align under constant-velocity "
                             "extrapolation (TrackManager.stitch_tracklets, Hungarian assignment) "
                             "before pseudo-label harvesting.")
    parser.add_argument("--stitch-max-gap", type=int, default=30,
                        help="Max temporal gap (frames) between tracklets eligible for stitching (default: 30)")
    parser.add_argument("--stitch-dist-ratio", type=float, default=2.0,
                        help="Max extrapolated-center distance for stitching, as a multiple of the "
                             "earlier tracklet's last box diagonal (default: 2.0)")
    parser.add_argument("--stitch-min-component-hits", type=int, default=2,
                        help="Minimum tracklet `hits` to participate in stitching (default: 2). "
                             "UNITS WARNING: under --tracker-type bytetrack, hits counts "
                             "ASSOCIATIONS, not observed frames — ByteTrack starts a track at "
                             "hits=0 (tracker/bytetrack.py) and increments only on a match, so "
                             "hits == observed_frames - 1. Hence 1 admits tracklets seen in >=2 "
                             "frames, and only 0 admits single-detection tracklets. (The native "
                             "kalman backend starts at hits=1, so the same value means one more "
                             "frame there.) Lower it on domains where inter-frame motion exceeds "
                             "box size (e.g. SpotGEOv2 streaks), where causal IoU association "
                             "cannot link detections at all.")

    # SAM3 native memory-tracker adaptation: train the
    # tracker.* LoRA (memory attention/encoder/mask-decoder) by seeding SAM3's
    # real track_step propagation from a FROZEN pseudo-label track's box and
    # penalizing the propagated mask against that track's boxes across the
    # window. Harvest labels still come from the unified external tracker, so
    # these arms share epoch-1 labels with the plain sam3 arms exactly.
    parser.add_argument("--adapt-sam3-tracker", action="store_true",
                        help="Train tracker.* LoRA via the real memory-tracker forward, "
                             "supervised by frozen pseudo-label tracks (sam3 only)")
    parser.add_argument("--sam3-tracker-consistency-weight", type=float, default=1.0,
                        help="Weight of the memory-tracker frozen-track loss")
    parser.add_argument("--sam3-tracker-max-frames", type=int, default=6,
                        help="Frames per propagation window for the tracker loss")
    parser.add_argument("--sam3-tracker-tracks-per-clip", type=int, default=2,
                        help="How many frozen tracks to propagate per window "
                             "(longest first); each costs one track_step window forward")

    # Count-FREE anti-collapse anchor (unsupervised-TRACE idea).
    # Replaces the two-sided count loss with a one-sided hinge against a small
    # constant floor: loss = relu(floor - soft_count) per frame. No count of any
    # provenance is consumed by the LOSS; it only vetoes the confidence-collapse
    # minimum (the flood minimum is handled by the tracker's min-hits filters).
    # Justified by the count-noise sweep: the count VALUE is inert (x10 == clean,
    # only ~0 targets hurt), i.e. the standard loss's upper constraint does no
    # measurable work. Pair with --no-count-guided-pseudolabels for a fully
    # count-free run (the top-K selector is a separate count consumer).
    parser.add_argument("--count-hinge-floor", type=float, default=0.0,
                        help="> 0 switches the count loss to the one-sided hinge "
                             "relu(floor - soft_count); the resolved count target is "
                             "then NOT consumed by the loss (default 0 = off)")

    # Warmup tracker arguments (lenient - used during warmup, then transitions to strict)
    # These help build up pseudo-labels gradually
    parser.add_argument("--warmup-track-max-age", type=int, default=30,
                        help="Max age during warmup (more lenient, default: 30)")
    parser.add_argument("--warmup-track-min-hits", type=int, default=3,
                        help="Min hits during warmup (more lenient, default: 3)")
    parser.add_argument("--warmup-track-high-thresh", type=float, default=0.1,
                        help="High thresh during warmup (more lenient, default: 0.1)")
    parser.add_argument("--warmup-track-low-thresh", type=float, default=0.05,
                        help="Low thresh during warmup (more lenient, default: 0.05)")
    parser.add_argument("--tracker-transition-epochs", type=int, default=5,
                        help="Number of epochs to transition from warmup to strict tracker params (default: 5)")
    parser.add_argument("--harvest-record-gap-rehits", action="store_true",
                        help="Harvest tracker records the first re-detection after every gap (ByteTrack "
                             "otherwise drops it: hit_streak resets on a miss and update() returns only "
                             "hit_streak >= min_hits). Off by default so reported harvests are unchanged.")
    parser.add_argument("--freeze-tracker-params", action="store_true",
                        help="Pin the tracker hyperparameters to the STRICT values (--track-*) for "
                             "every epoch: no lenient warmup values, no interpolation. Implemented by "
                             "overwriting the warmup dict with the strict dict, so the epoch schedule "
                             "in get_tracker_params_for_epoch becomes the identity regardless of "
                             "--warmup-epochs / --tracker-transition-epochs. Use this when you want "
                             "the tracker to be a constant function of the detections so the only "
                             "thing varying across epochs is the detector. Equivalent to passing each "
                             "--warmup-track-* equal to its --track-* counterpart, but stated once and "
                             "recorded in args.json.")

    # Performance
    parser.add_argument("--amp", action="store_true",
                        help="Enable automatic mixed precision (bfloat16). "
                             "Roughly halves backbone memory/compute with no GradScaler needed.")
    parser.add_argument("--dino-motion-threshold", type=float, default=0.0,
                        help="Skip DINO loss for batches where total motion mask energy is below "
                             "this fraction of pixels (e.g. 0.001). 0 disables skipping.")

    # Distributed training

    # Diagnostics
    parser.add_argument("--save-every", type=int, default=5,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--divergence-abort", action="store_true",
                        help="Abort training early if total loss diverges (NaN/Inf, or "
                             "exceeds --divergence-factor x running best loss).")
    parser.add_argument("--divergence-factor", type=float, default=10.0,
                        help="Multiplier on best-so-far loss above which training is "
                             "aborted (only when --divergence-abort is set). Default 10.0.")
    parser.add_argument("--eval-every", type=int, default=0,
                        help="Run held-out evaluation (predict.py) every N epochs on "
                             "train and test splits from --eval-cv-split-file. "
                             "0 disables. Currently YOLO only.")
    parser.add_argument("--eval-cv-split-file", type=str, default=None,
                        help="CV split JSON (train_clips/test_clips fields) used by "
                             "the periodic eval. Required when --eval-every > 0.")
    parser.add_argument("--eval-video-root", type=str, default=None,
                        help="Video root passed to predict.py during periodic eval. "
                             "Defaults to --video-root, but should point at the original "
                             "video root (not a staging dir) so test clips resolve.")
    parser.add_argument("--early-stop-patience", type=int, default=0,
                        help="Stop training if held-out test_mAP50 from eval_history "
                             "has not improved over the running peak for N consecutive "
                             "eval calls. 0 disables. Requires --eval-every > 0.")
    parser.add_argument("--early-stop-min-improvement", type=float, default=1e-4,
                        help="Minimum improvement in test_mAP50 to reset the patience "
                             "counter. Smaller values are treated as no improvement.")
    parser.add_argument("--select-best-on", type=str, default="test",
                        choices=["val", "test"],
                        help="Which split's mAP50 drives best-checkpoint saving and "
                             "early-stop. 'val' (rolling-CV) saves best_val_yolo.pt and "
                             "leaves test untouched until final Stage 2 eval. "
                             "'test' (default, legacy) saves best_test_yolo.pt.")
    parser.add_argument("--num-diagnostic-clips", type=int, default=5,
                        help="Number of clips to track for detailed diagnostics")
    parser.add_argument("--diagnostic-epoch-interval", type=int, default=1,
                        help="Save frame visualizations every N epochs (stats saved every epoch)")
    parser.add_argument(
        "--debug-dino-batch-stats",
        action="store_true",
        help="Print one-batch DINO diagnostics (K, teacher/student entropy/max_prob/logits_std, grad norm, optimizer step).",
    )

    # Inference-only mode arguments
    parser.add_argument("--inference-only", action="store_true",
                        help="Run inference only (no training). Computes mAP50, HOTA, MOTA, IDF1, count metrics.")
    parser.add_argument("--clip-name", type=str, default=None,
                        help="Evaluate single clip by name (for debugging). If not specified, evaluates all clips.")
    parser.add_argument("--save-mot-dir", type=str, default=None,
                        help="Directory to save MOT format predictions. Default: output_dir/trackeval_mot_results")
    parser.add_argument("--run-trackeval", action="store_true",
                        help="Run TrackEval metrics (HOTA, MOTA, IDF1) after tracking.")
    parser.add_argument("--score-threshold", type=float, default=None,
                        help="Score threshold for detections in inference mode. Default: uses track-low-thresh.")
    parser.add_argument("--generate-angle-plots", action="store_true",
                        help="Generate track angle plots for each clip.")
    parser.add_argument("--print-per-clip", action="store_true",
                        help="Print per-clip tracking count results.")
    parser.add_argument("--epoch", type=int, default=None,
                        help="Epoch number to match training tracker params. Uses interpolated warmup/strict "
                             "params based on --warmup-epochs and --tracker-transition-epochs.")
    parser.add_argument("--tracker-config", type=str, default=None,
                        help="Path to training args.json to load tracker params from. "
                             "Overrides tracker CLI args with values from training config.")

    # SFT proximal regularization (stay close to source-finetuned weights)
    parser.add_argument("--sft-proximal-weight", type=float, default=0.0,
                        help="L2 penalty weight toward SFT checkpoint weights. 0 = disabled. "
                             "Penalizes ||theta - theta_SFT||^2 to prevent catastrophic drift.")
    parser.add_argument("--sft-proximal-warmup-epochs", type=int, default=0,
                        help="Linearly ramp proximal weight from 0 to full over this many epochs.")

    # CleanAdapt pseudo-label filtering (Dasgupta et al., Pattern Recognition 2025)
    parser.add_argument("--cleanadapt-enable", action="store_true",
                        help="Enable CleanAdapt loss-based pseudo-label filtering.")
    parser.add_argument("--cleanadapt-keep-ratio", type=float, default=0.7,
                        help="Fraction of frames to keep (smallest loss). Default: 0.7")
    parser.add_argument("--cleanadapt-history-len", type=int, default=5,
                        help="Number of recent losses to average per frame. Default: 5")
    parser.add_argument("--cleanadapt-warmup-iters", type=int, default=50,
                        help="Iterations before CleanAdapt filtering activates. Default: 50")
    parser.add_argument("--cleanadapt-schedule", type=str, default="constant",
                        choices=["constant", "linear", "cosine"],
                        help="How keep_ratio evolves. Default: constant")
    parser.add_argument("--cleanadapt-mode", type=str, default="soft",
                        choices=["hard", "soft"],
                        help="hard = drop frame entirely; soft = down-weight loss. Default: soft")

    args = parser.parse_args()
    if args.auto_frame_offset is not None and args.auto_frame_offset < 0:
        # Sentinel: the exp scripts hard-code --auto-frame-offset 10
        # and argparse is last-wins, so an appended "--auto-frame-offset -1" is
        # the only way to switch the annotation-placed window OFF from the
        # command line and fall back to the fixed --frame-offset (no gt.txt read).
        print(f"--auto-frame-offset {args.auto_frame_offset} < 0: auto placement OFF, "
              f"using fixed --frame-offset {args.frame_offset}")
        args.auto_frame_offset = None

    # ---- Post-parse validation and per-model-type default resolution ----
    # --pseudo-label-source ema is supported for all three backbones. For
    # yolo/deformable_detr a dedicated teacher is built from the source
    # checkpoint and decayed at --pseudo-label-ema-decay; for sam3 the DINO
    # mean-teacher (decayed at --ema-decay) is reused as the label teacher.

    if args.tracker_type == "sam3" and args.model_type != "sam3":
        parser.error("--tracker-type sam3 requires --model-type sam3: the adapter drives "
                     "SAM3's memory tracker with the SAM3 model itself.")

    if args.trajectory_proposal_weight > 0 and args.model_type != "sam3":
        parser.error("--trajectory-proposal-weight > 0 requires --model-type sam3: the "
                     "proposals come from the SAM3 EMA teacher.")

    if args.save_ema_weights and args.pseudo_label_source != "ema":
        parser.error("--save-ema-weights requires --pseudo-label-source ema (there is no EMA "
                     "teacher to export otherwise).")

    if args.save_ema_weights and args.model_type == "sam3":
        parser.error("--save-ema-weights is implemented for --model-type yolo and "
                     "deformable_detr. For sam3 the exported artifact is the LoRA state dict; "
                     "the DINO mean-teacher already carries its own copy.")

    # The dedicated frozen/EMA self-train teacher (and its per-step update) is
    # only built in the YOLO setup branch; other model types would silently
    # fall through to student self-labeling, mislabeling the arm.
    if args.self_train_weight > 0 and args.self_train_source in ("frozen", "ema"):
        if args.model_type == "deformable_detr":
            parser.error("--self-train-source frozen|ema is implemented for --model-type yolo "
                         "only; deformable_detr would silently fall back to student "
                         "self-labeling.")
        if args.model_type == "sam3" and args.self_train_source == "frozen":
            parser.error("--self-train-source frozen is not implemented for --model-type sam3; "
                         "use 'ema' (DINO mean-teacher) or 'student'.")

    if args.freeze_self_train_labels and not args.freeze_pseudo_labels:
        parser.error("--freeze-self-train-labels requires --freeze-pseudo-labels (it extends "
                     "the same per-(clip, window) frozen cache to the self-training boxes).")

    # ---- count-target source / promotion / calibrated gates (decider) ----
    if args.count_target_source == "const" and not args.count_target_const > 0:
        parser.error("--count-target-source const requires --count-target-const > 0 "
                     f"(got {args.count_target_const}).")
    if args.count_target_source == "teacher_mass":
        if args.count_guided_pseudolabels:
            parser.error("--count-target-source teacher_mass feeds ONLY the count loss; the "
                         "count-guided top-K consumer is undefined for a float confidence mass. "
                         "Pass --no-count-guided-pseudolabels (count-free selection).")
        if args.pseudo_label_source != "ema":
            parser.error("--count-target-source teacher_mass requires --pseudo-label-source ema "
                         "(the target is the EMA label teacher's own confidence mass).")
        if args.count_noise_sigma > 0 or args.count_noise_mode in ("bucket", "zero"):
            parser.error("--count-noise-* does not compose with teacher_mass (the target is "
                         "self-derived each epoch; noising it tests nothing).")
    if args.count_target_source == "source_model":
        if not args.count_source_cache or not os.path.isfile(args.count_source_cache):
            parser.error("--count-target-source source_model requires --count-source-cache "
                         f"pointing to an existing clip->c_w JSON (got {args.count_source_cache!r}).")
        if args.count_guided_pseudolabels:
            parser.error("--count-target-source source_model feeds ONLY the count loss; keep the "
                         "count-guided top-K closed (a biased c_w must not truncate labels). "
                         "Pass --no-count-guided-pseudolabels.")
    if args.count_target_source != "const" and args.count_target_const > 0:
        print(f"[count-source] NOTE: --count-target-const {args.count_target_const} is ignored "
              f"because --count-target-source is '{args.count_target_source}'.")
    if args.count_guided_promote and not args.count_guided_pseudolabels:
        print("[count-promote] NOTE: --count-guided-promote given without "
              "--count-guided-pseudolabels; promotion is INERT.")
    if args.count_only_loss == "frame" and args.count_target_source != "gt":
        parser.error("--count-only-loss frame regresses each frame to its gt.txt per-frame box "
                     "count and cannot honour --count-target-source "
                     f"'{args.count_target_source}'; use --count-only-loss window (which consumes "
                     "the resolved target) or --count-target-source gt.")
    if args.count_guided_promote and args.count_target_source == "harvest":
        _noisy = args.count_noise_sigma > 0 or args.count_noise_mode in ("bucket", "zero")
        if args.freeze_pseudo_labels and not _noisy:
            print("[count-promote] NOTE: with --count-target-source harvest under FROZEN labels "
                  "(and no --count-noise-*) the target equals the cached harvest count, so the "
                  "deficit is always 0 and promotion is INERT.")
        else:
            print("[count-promote] NOTE: --count-target-source harvest pins the FIRST harvest's "
                  "n_tracks; promotion fires only on epochs whose re-harvest falls below that pin.")
    if args.count_target_source == "harvest" and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        print("[count-source] WARNING: under DDP each rank pins the self-counts of its own clip "
              "shard and the checkpoint persists rank 0's shard only; a --resume-checkpoint on "
              "ranks >= 1 will re-pin from the resumed weights' harvest.")
    count_gates_ladder = None
    if args.count_calibrated_gates:
        try:
            count_gates_ladder = sorted({float(x) for x in args.count_gates_ladder.split(",") if x.strip()})
        except ValueError:
            parser.error(f"--count-gates-ladder must be comma-separated floats (got '{args.count_gates_ladder}')")
        if not any(abs(f - 1.0) < 1e-9 for f in count_gates_ladder):
            parser.error("--count-gates-ladder must contain the nominal factor 1.0")
        if min(count_gates_ladder) <= 0:
            parser.error("--count-gates-ladder factors must be > 0")
        if args.count_target_source == "harvest":
            parser.error("--count-calibrated-gates is meaningless with --count-target-source "
                         "harvest (the target IS the harvest count).")
        if args.tracker_type == "sam3":
            parser.error("--count-calibrated-gates is not supported for --tracker-type sam3 "
                         "(high_thresh is inert there).")
    if args.freeze_self_train_labels and args.self_train_weight <= 0:
        print("[self-train] NOTE: --freeze-self-train-labels given but --self-train-weight is 0; "
              "no self-training boxes are harvested, so the flag is inert.")

    if (args.count_loss_weight > 0
            and args.track_count_method in ("temporal_iou", "cluster", "straight_through")):
        if args.count_method_legacy_gradient:
            print(f"[count-method] NOTE: '{args.track_count_method}' produces the logged count "
                  "metric only; the TRAINING gradient is the generic per-frame top-K soft count "
                  "(identical to soft_sum) via --count-method-legacy-gradient "
                  "(YOLO-lineage historical behavior).")
        else:
            print(f"[count-method] WARNING: --track-count-method {args.track_count_method} is "
                  "METRIC-ONLY in this trainer — it logs a clip-level count but contributes NO "
                  "training gradient (SAM3 submission-lineage behavior). Pass "
                  "--count-method-legacy-gradient to also apply the generic per-frame "
                  "soft-count gradient.")

    # --self-train-conf-thresh historically differed between the two trainers this
    # file replaces: 0.1 for the YOLO lineage (matching the tracker low_thresh, so
    # self-training sees the same detection pool the tracker does) and 0.3 for the
    # SAM3 lineage. Preserve both rather than silently changing either.
    if args.self_train_conf_thresh is None:
        args.self_train_conf_thresh = 0.3 if args.model_type == "sam3" else 0.1
        if args.self_train_weight > 0:
            print(f"[self-train] --self-train-conf-thresh defaulted to "
                  f"{args.self_train_conf_thresh} for --model-type {args.model_type}")

    # --freeze-tracker-params: make the epoch schedule the identity by pinning the
    # lenient warmup values to the strict ones. Done here so args.json records the
    # effective values, not just the intent.
    if args.freeze_tracker_params:
        args.warmup_track_max_age = args.track_max_age
        args.warmup_track_min_hits = args.track_min_hits
        args.warmup_track_high_thresh = args.track_high_thresh
        args.warmup_track_low_thresh = args.track_low_thresh

    # =================================================================
    # Initialize distributed training
    # =================================================================
    rank, world_size, local_rank, is_main_process = setup_distributed()

    # Update device to use local rank for this process
    if world_size > 1:
        device = f"cuda:{local_rank}"
    else:
        device = DEVICE

    # Load tracker config from file if provided (for inference-only mode)
    if args.tracker_config and args.inference_only:
        print(f"\n=== Loading tracker config from: {args.tracker_config} ===")
        with open(args.tracker_config, 'r') as f:
            train_args = json.load(f)

        # Override tracker args with training config values
        args.warmup_epochs = train_args.get('warmup_epochs', args.warmup_epochs)
        args.tracker_transition_epochs = train_args.get('tracker_transition_epochs', args.tracker_transition_epochs)

        # Strict params
        args.track_iou_threshold = train_args.get('track_iou_threshold', args.track_iou_threshold)
        args.track_max_age = train_args.get('track_max_age', args.track_max_age)
        args.track_min_hits = train_args.get('track_min_hits', args.track_min_hits)
        args.track_high_thresh = train_args.get('track_high_thresh', args.track_high_thresh)
        args.track_low_thresh = train_args.get('track_low_thresh', args.track_low_thresh)
        args.track_angle_gate = train_args.get('track_angle_gate', args.track_angle_gate)

        # Warmup params
        args.warmup_track_max_age = train_args.get('warmup_track_max_age', args.warmup_track_max_age)
        args.warmup_track_min_hits = train_args.get('warmup_track_min_hits', args.warmup_track_min_hits)
        args.warmup_track_high_thresh = train_args.get('warmup_track_high_thresh', args.warmup_track_high_thresh)
        args.warmup_track_low_thresh = train_args.get('warmup_track_low_thresh', args.warmup_track_low_thresh)

        # Also load other useful params
        if 'text_prompt' in train_args and args.text_prompt == "sonarfish":
            args.text_prompt = train_args['text_prompt']
        if 'image_size' in train_args and args.image_size == 1008:  # Only if default
            args.image_size = train_args['image_size']

        # NOTE: max_frames and frame_offset are NOT loaded from config
        # to preserve the new default behavior (full clip processing).
        # If you need specific values, set them explicitly on CLI:
        #   --max-frames 100 --frame-offset 50

        print(f"  Loaded warmup_epochs={args.warmup_epochs}, transition_epochs={args.tracker_transition_epochs}")
        print(f"  Strict: min_hits={args.track_min_hits}, max_age={args.track_max_age}, "
              f"high={args.track_high_thresh:.3f}, low={args.track_low_thresh:.3f}")
        print(f"  Warmup: min_hits={args.warmup_track_min_hits}, max_age={args.warmup_track_max_age}, "
              f"high={args.warmup_track_high_thresh:.3f}, low={args.warmup_track_low_thresh:.3f}")

    if is_main_process:
        print(f"Using device: {device}")
        if world_size > 1:
            print(f"Distributed training: rank {rank}/{world_size}")

    # Dispatch to inference-only mode if requested
    if args.inference_only:
        if world_size > 1:
            if is_main_process:
                print("WARNING: Inference-only mode not optimized for multi-GPU. Using single GPU.")
            cleanup_distributed()
            # Only rank 0 runs inference: without this every rank would write
            # the same MOT/results files concurrently (corrupted duplicates).
            if not is_main_process:
                return
        run_inference_only(args)
        return

    # Create output directory (only on main process)
    output_dir = Path(args.output_dir) / args.domain
    if is_main_process:
        ensure_dir(str(output_dir))

    # Save args (only on main process)
    if is_main_process:
        with open(output_dir / "args.json", "w") as f:
            json.dump(vars(args), f, indent=2)

    # Synchronize all processes before continuing
    if world_size > 1:
        dist.barrier()

    # =================================================================
    # Load data
    # =================================================================
    if is_main_process:
        print("\n=== Loading data ===")
    video_root = Path(args.video_root)
    domain_dir = video_root / args.domain
    annotations_root = Path(args.annotations_root)

    clip_dirs = list_clip_dirs(domain_dir)

    # --cv-split-file narrows to the fold's train clips BEFORE any --num-clips
    # slice or window construction, so val/test bins never enter training.
    if args.cv_split_file:
        with open(args.cv_split_file, 'r') as f:
            cv_split_data = json.load(f)
        train_clip_names = set(cv_split_data['train_clips'])
        clip_dirs = [d for d in clip_dirs if d.name in train_clip_names]
        if is_main_process:
            train_bins = ','.join(cv_split_data['train_bins'])
            print(f"Using CV split: Train=[{train_bins}], Val=[{cv_split_data['val_bin']}], "
                  f"Test=[{cv_split_data['test_bin']}]")
            print(f"CV split: {len(clip_dirs)} train clips "
                  f"({len(cv_split_data['val_clips'])} val clips held out)")

    # num_clips <= 0 means "all clips". (A bare `if args.num_clips:` sliced
    # [:-1] for the conventional -1 sentinel, silently dropping the
    # alphabetically-last clip from every run.)
    if args.num_clips and args.num_clips > 0:
        clip_dirs = clip_dirs[:args.num_clips]
    if is_main_process:
        print(f"Found {len(clip_dirs)} clips in {domain_dir}")

    # Build the list of (clip_dir, frame_offset, window_idx) training units.
    # In legacy mode (no --all-windows) this is one unit per clip at the auto/
    # manual frame_offset; in --all-windows mode it tiles every clip with
    # non-overlapping max_frames-sized windows.
    clip_windows = build_clip_windows(clip_dirs, args)
    if is_main_process and getattr(args, "all_windows", False):
        n_clips = len({c.name for c, _, _ in clip_windows})
        print(f"  --all-windows: {len(clip_windows)} training units across {n_clips} clips "
              f"(avg {len(clip_windows)/max(n_clips,1):.1f} windows/clip)")

    # Load fish counts per (clip, window_offset). Keyed by composite key so the
    # legacy single-window and the tiled multi-window cases coexist cleanly.
    clip_fish_counts = {}
    for clip_dir, win_offset, _win_idx in clip_windows:
        gt_path = annotations_root / args.domain / clip_dir.name / "gt.txt"
        if args.count_target_type == "unique":
            clip_fish_counts[(clip_dir.name, win_offset)] = get_fish_count_from_mot(
                gt_path, max_frames=args.max_frames, frame_offset=win_offset,
            )
        else:
            iw = get_image_width_for_clip(clip_dir)
            clip_fish_counts[(clip_dir.name, win_offset)] = get_directed_count_from_mot(
                gt_path, max_frames=args.max_frames, frame_offset=win_offset,
                image_width=iw, mode=args.count_target_type, line_norm=0.5,
            )

    # Subsample zero-target windows if requested. Avoids the failure mode on
    # sparse-GT domains (e.g. elwha) where ~93% of windows have target=0 and
    # the count loss collapses everything to "no detections per frame".
    if getattr(args, "all_windows", False) and args.max_zero_target_frac < 1.0:
        zero_w = [w for w in clip_windows if clip_fish_counts[(w[0].name, w[1])] == 0]
        pos_w  = [w for w in clip_windows if clip_fish_counts[(w[0].name, w[1])] >  0]
        frac = args.max_zero_target_frac
        # Solve: zero_keep / (zero_keep + len(pos_w)) <= frac
        max_zero_keep = int(round(frac * len(pos_w) / (1.0 - frac))) if frac < 1.0 else len(zero_w)
        if pos_w and len(zero_w) > max_zero_keep:
            rng = random.Random(42)   # deterministic subsample
            zero_w = rng.sample(zero_w, max_zero_keep)
        clip_windows = sorted(pos_w + zero_w, key=lambda w: (w[0].name, w[1]))
        # Filter clip_fish_counts in sync
        keep_keys = {(w[0].name, w[1]) for w in clip_windows}
        clip_fish_counts = {k: v for k, v in clip_fish_counts.items() if k in keep_keys}
        if is_main_process:
            kept_zero = sum(1 for w in clip_windows if clip_fish_counts[(w[0].name, w[1])] == 0)
            kept_pos  = len(clip_windows) - kept_zero
            print(f"  --max-zero-target-frac={frac}: kept {len(clip_windows)} windows "
                  f"({kept_pos} positive, {kept_zero} zero = {100*kept_zero/max(len(clip_windows),1):.1f}% zero)")

    # Per-clip aggregate (over the FULL clip, not windowed) — backward-compat
    # view used by diagnostic / summary helpers downstream that key by clip
    # name. In single-window mode this equals clip_fish_counts[(name, off)];
    # in multi-window mode it's the full-clip count, which is what summary
    # plots want to display anyway.
    clip_fish_counts_by_name: Dict[str, int] = {}
    for clip_dir in clip_dirs:
        gt_path = annotations_root / args.domain / clip_dir.name / "gt.txt"
        if args.count_target_type == "unique":
            clip_fish_counts_by_name[clip_dir.name] = get_fish_count_from_mot(gt_path)
        else:
            iw = get_image_width_for_clip(clip_dir)
            clip_fish_counts_by_name[clip_dir.name] = get_directed_count_from_mot(
                gt_path, image_width=iw, mode=args.count_target_type, line_norm=0.5,
            )

    # =================================================================
    # Load models
    # =================================================================
    yolo_model = None
    sam3_model = None
    detector = None  # Common interface for inference
    trainable_model = None  # Model whose parameters we're training
    lora_modules = {}
    lora_params = []
    target_patterns = []
    student_model = None
    ema_teacher = None
    student_augmentation = None
    selftrain_teacher_detector = None  # frozen/EMA teacher for --self-train-source frozen|ema
    selftrain_teacher_model = None     # the EMA teacher nn.Module (source == ema), updated each step
    pl_teacher_detector = None  # EMA teacher that harvests tracker input for --pseudo-label-source ema
    pl_teacher_model = None     # that teacher's nn.Module, EMA-updated after each optimizer step
    pl_ema_update_logged = False  # one-time diagnostic for the EMA teacher update
    pl_student_module = None    # the student nn.Module the EMA teacher tracks
    teacher_sam3_detector = None  # SAM3 mean-teacher wrapped for inference (sam3 only)

    # SAM3-specific variables (will remain None for YOLO)
    checkpoint_lora_state = None

    if args.model_type == "yolo":
        # =============================================================
        # YOLO model loading - no LoRA, no DINOv2
        # =============================================================
        if not HAS_ULTRALYTICS:
            raise ImportError("ultralytics package not found. Install with: pip install ultralytics")
        if not args.yolo_checkpoint:
            raise ValueError("--yolo-checkpoint is required for --model-type yolo")

        if is_main_process:
            print(f"\n=== Loading YOLO model ===")
            print(f"  Checkpoint: {args.yolo_checkpoint}")

        yolo_model = YOLO(args.yolo_checkpoint)
        yolo_model.model.to(device)

        # CRITICAL: Pre-fuse the model before the optimizer is built. Ultralytics
        # auto-fuses on the first inference call (which we trigger every batch via
        # _predict_eval_mode for the tracker pre-pass). When that happens after the
        # optimizer is constructed, fuse() swaps Conv+BN for new fused-Conv tensors
        # and the optimizer is left holding refs to the orphan unfused parameters —
        # backward fills grads on the live (fused) tensors, but optimizer.step()
        # updates the orphans, so the live model never changes.
        # Fusing here keeps optimizer's params and the live model in sync.
        if hasattr(yolo_model.model, "fuse"):
            yolo_model.model.fuse()
            if is_main_process:
                print("  YOLO model pre-fused (Conv+BN merged) so optimizer params stay live.")

        # Create detector wrapper (with unwrapped model initially)
        yolo_detector = YOLODetector(yolo_model, device=device, image_size=args.image_size)
        detector = yolo_detector
        trainable_model = yolo_model.model
        yolo_model_unwrapped = yolo_model.model  # Keep reference to unwrapped model

        # Frozen/EMA self-training teacher for --self-train-source frozen|ema:
        # a separate YOLO whose confident per-frame detections are pseudo-labels
        # (student self-labeling needs no such model). 'frozen' is never updated;
        # 'ema' is EMA-updated toward the student after each optimizer step.
        if args.self_train_weight > 0 and args.self_train_source in ("frozen", "ema"):
            tchr_ckpt = args.self_train_frozen_checkpoint or args.yolo_checkpoint
            if is_main_process:
                print(f"  Loading {args.self_train_source.upper()} self-training teacher: {tchr_ckpt}")
            teacher_yolo = YOLO(tchr_ckpt)
            teacher_yolo.model.to(device)
            if hasattr(teacher_yolo.model, "fuse"):
                teacher_yolo.model.fuse()
            for p in teacher_yolo.model.parameters():
                p.requires_grad = False
            teacher_yolo.model.eval()
            selftrain_teacher_detector = YOLODetector(teacher_yolo, device=device, image_size=args.image_size)
            if args.self_train_source == "ema":
                selftrain_teacher_model = teacher_yolo.model

        # EMA pseudo-label teacher for --pseudo-label-source ema: a mean-teacher
        # copy of the student whose per-frame detections (not the student's) are
        # fed to the tracker. Initialized from the same source checkpoint as the
        # student, so epoch-1 pseudo-labels are identical to the student arm's;
        # afterwards it lags the student at --pseudo-label-ema-decay.
        if args.pseudo_label_source == "ema":
            if is_main_process:
                print(f"  Loading EMA pseudo-label teacher: {args.yolo_checkpoint}")
            pl_teacher_yolo = YOLO(args.yolo_checkpoint)
            pl_teacher_yolo.model.to(device)
            if hasattr(pl_teacher_yolo.model, "fuse"):
                pl_teacher_yolo.model.fuse()
            for p in pl_teacher_yolo.model.parameters():
                p.requires_grad = False
            pl_teacher_yolo.model.eval()
            pl_teacher_detector = YOLODetector(pl_teacher_yolo, device=device, image_size=args.image_size)
            pl_teacher_model = pl_teacher_yolo.model
            pl_student_module = yolo_model.model

        # Get trainable parameters. Default = entire YOLO model trainable.
        # With --yolo-trainable-only-cls, only the classification branch of the
        # Detect head (model.{last}.cv3.*) trains; backbone, neck, FPN, and the
        # box-regression branch (model.{last}.cv2.*) stay frozen so box outputs
        # cannot drift. Note: ".cv3." also appears inside C3/CSP modules in the
        # backbone — must scope to the Detect head index specifically.
        # Resolve trainable-set selection. --yolo-trainable-set is the
        # primary flag. --yolo-trainable-only-cls is kept for back-compat
        # (equivalent to --yolo-trainable-set cls).
        trainable_set = getattr(args, "yolo_trainable_set", "full")
        if args.yolo_trainable_only_cls:
            trainable_set = "cls"

        inner_seq = yolo_model.model.model
        detect_idx = len(inner_seq) - 1  # Detect head sits at the tail of the sequential

        def _trainable_predicate(name: str, idx_from_name: int) -> bool:
            """Return True if this named parameter should be trained."""
            if trainable_set == "full":
                return True
            if trainable_set == "cls":
                # Only Detect.cv3.* (classification branch of the Detect head).
                return name.startswith(f"model.{detect_idx}.cv3.")
            if trainable_set == "head":
                # Both Detect.cv2 (box) and Detect.cv3 (cls). Backbone+neck frozen.
                return name.startswith(f"model.{detect_idx}.")
            if trainable_set == "head_neck":
                # Detect head + neck/FPN. Backbone (model.0..9 for YOLOv5s) frozen.
                # Heuristic: indices >= len(seq)//2 are usually neck+head for YOLOv5/v8.
                return idx_from_name >= len(inner_seq) // 2
            return True  # fallback

        for name, p in yolo_model.model.named_parameters():
            try:
                idx_from_name = int(name.split(".")[1])
            except (IndexError, ValueError):
                idx_from_name = -1
            p.requires_grad = _trainable_predicate(name, idx_from_name)

        trainable_params_list = [
            p for p in yolo_model.model.parameters() if p.requires_grad
        ]
        if is_main_process:
            n_trainable_tensors = len(trainable_params_list)
            print(f"  YOLO trainable_set='{trainable_set}': "
                  f"{n_trainable_tensors} trainable parameter tensors")

        trainable_params = sum(p.numel() for p in trainable_params_list if p.requires_grad)
        total_params = sum(p.numel() for p in yolo_model.model.parameters())
        if is_main_process:
            print(f"  Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")
            print("  Note: YOLO training uses track + count loss only (no DINOv2)")

        # Snapshot SFT model weights for proximal regularization
        sft_ref_params = None
        if args.sft_proximal_weight > 0:
            sft_ref_params = [p.detach().clone() for p in trainable_params_list]
            if is_main_process:
                n_params = sum(p.numel() for p in sft_ref_params)
                print(f"\n=== SFT Proximal Regularization ===")
                print(f"  Snapshotted {len(sft_ref_params)} tensors ({n_params:,} params)")
                print(f"  Proximal weight: {args.sft_proximal_weight}")
                print(f"  Warmup epochs: {args.sft_proximal_warmup_epochs}")

        # Multi-GPU warning for YOLO
        # NOTE: YOLO + DDP has compatibility issues with Ultralytics' API (.fuse(), buffer sync)
        # For reliable training, use single GPU for YOLO (multi-GPU works fine for SAM3)
        if world_size > 1:
            if is_main_process:
                print(f"\n" + "="*60)
                print(f"WARNING: Multi-GPU detected but YOLO training works best with single GPU")
                print(f"  Ultralytics' YOLO API has compatibility issues with custom DDP training.")
                print(f"  Recommendation: Use single GPU for YOLO, or use SAM3 for multi-GPU.")
                print(f"  Continuing with single-process training on GPU {local_rank}...")
                print(f"="*60 + "\n")

    elif args.model_type == "deformable_detr":
        # =============================================================
        # Deformable DETR model loading - no LoRA, no DINOv2
        # Same architecture as DDT / MIC / SIGMA / Adaptive Teacher
        # =============================================================
        project_root = Path(__file__).resolve().parent
        ddt_dir = project_root / "third_party" / "DDT"
        if not ddt_dir.exists():
            raise FileNotFoundError(
                f"DDT repo not found at {ddt_dir}. "
                "Run third_party/setup_third_party.sh first."
            )
        sys.path.insert(0, str(ddt_dir))
        # Clear cached modules to resolve namespace collision with TrajectoryOD's models/datasets packages
        for mod in list(sys.modules.keys()):
            if mod.startswith('models') or mod.startswith('datasets') or mod == 'build_modules':
                del sys.modules[mod]
        from build_modules import build_model as _build_deformable_detr
        from utils import resume_and_load as _ddetr_resume_and_load

        if is_main_process:
            print(f"\n=== Loading Deformable DETR model ===")
            print(f"  Backbone: {args.ddetr_backbone}")
            print(f"  Num classes: {args.ddetr_num_classes}")
            print(f"  Num queries: {args.ddetr_num_queries}")
            print(f"  Hidden dim: {args.ddetr_hidden_dim}")
            print(f"  Feature levels: {args.ddetr_num_feature_levels}")
            if args.ddetr_checkpoint:
                print(f"  Checkpoint: {args.ddetr_checkpoint}")
            else:
                print(f"  Checkpoint: None (ImageNet-pretrained backbone only)")

        ddetr_model_args = SimpleNamespace(
            backbone=args.ddetr_backbone,
            num_classes=args.ddetr_num_classes,
            num_queries=args.ddetr_num_queries,
            num_feature_levels=args.ddetr_num_feature_levels,
            hidden_dim=args.ddetr_hidden_dim,
            num_heads=8,
            num_encoder_layers=6,
            num_decoder_layers=6,
            feedforward_dim=1024,
            dropout=0.0,
            with_box_refine=False,
        )
        ddetr_model = _build_deformable_detr(ddetr_model_args, device)

        if args.ddetr_checkpoint:
            ddetr_model = _ddetr_resume_and_load(ddetr_model, args.ddetr_checkpoint, device)
            if is_main_process:
                print(f"  Loaded checkpoint weights")

        ddetr_model.to(device)

        ddetr_detector = DeformableDETRDetector(
            ddetr_model, device=device, num_classes=args.ddetr_num_classes,
            target_short_edge=args.ddetr_target_short_edge,
            max_long_edge=args.ddetr_max_long_edge,
        )
        detector = ddetr_detector
        trainable_model = ddetr_model

        # EMA pseudo-label teacher for --pseudo-label-source ema: a second
        # Deformable DETR built identically and initialized from the same weights
        # as the student, whose detections (not the student's) feed the tracker.
        # Epoch-1 labels therefore match the student arm's exactly; afterwards it
        # lags the student at --pseudo-label-ema-decay.
        if args.pseudo_label_source == "ema":
            if is_main_process:
                print(f"  Loading EMA pseudo-label teacher (Deformable DETR)")
            pl_teacher_ddetr = _build_deformable_detr(ddetr_model_args, device)
            pl_teacher_ddetr.load_state_dict(ddetr_model.state_dict(), strict=True)
            pl_teacher_ddetr.to(device)
            for p_ in pl_teacher_ddetr.parameters():
                p_.requires_grad = False
            pl_teacher_ddetr.eval()
            pl_teacher_detector = DeformableDETRDetector(
                pl_teacher_ddetr, device=device, num_classes=args.ddetr_num_classes,
                target_short_edge=args.ddetr_target_short_edge,
                max_long_edge=args.ddetr_max_long_edge,
            )
            pl_teacher_model = pl_teacher_ddetr
            pl_student_module = ddetr_model

        trainable_params_list = list(ddetr_model.parameters())
        for p in trainable_params_list:
            p.requires_grad = True

        trainable_params = sum(p.numel() for p in trainable_params_list if p.requires_grad)
        total_params = sum(p.numel() for p in ddetr_model.parameters())
        if is_main_process:
            print(f"  Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")
            print("  Note: Deformable DETR training uses track + count loss only (no DINOv2)")

        sft_ref_params = None
        if args.sft_proximal_weight > 0:
            sft_ref_params = [p.detach().clone() for p in trainable_params_list]
            if is_main_process:
                n_params = sum(p.numel() for p in sft_ref_params)
                print(f"\n=== SFT Proximal Regularization ===")
                print(f"  Snapshotted {len(sft_ref_params)} tensors ({n_params:,} params)")
                print(f"  Proximal weight: {args.sft_proximal_weight}")
                print(f"  Warmup epochs: {args.sft_proximal_warmup_epochs}")

    elif args.model_type == "sam3":
        # =============================================================
        # SAM3 model loading with LoRA + DINOv2
        # =============================================================
        if is_main_process:
            print("\n=== Loading SAM3 model ===")
        sam3_model = _lazy_build_sam3_video_model(checkpoint_path=None, load_from_HF=True, device=device)

        # Only disable activation checkpointing for LoRA training (required due to gradient issues)
        # For full backbone training (lora_rank=0), keep checkpointing enabled to save memory
        if args.lora_rank > 0:
            if is_main_process:
                print("  Disabling activation checkpointing (required for LoRA)")
            disable_all_activation_checkpointing(sam3_model)
        else:
            if is_main_process:
                print("  Keeping activation checkpointing enabled (full backbone mode)")

        # Freeze all parameters first
        for param in sam3_model.parameters():
            param.requires_grad = False

        # Analyze checkpoint first if loading and using from_checkpoint mode
        if args.lora_checkpoint:
            if is_main_process:
                print(f"\n=== Loading LoRA checkpoint: {args.lora_checkpoint} ===")
            checkpoint = torch.load(args.lora_checkpoint, map_location=device)
            raw_lora_state = checkpoint.get('lora_state_dict', checkpoint)

            # Detect checkpoint format: flat (name.lora_A) vs nested (name -> {lora_A, lora_B})
            sample_key = next(iter(raw_lora_state.keys())) if raw_lora_state else ""
            is_flat_format = sample_key.endswith('.lora_A') or sample_key.endswith('.lora_B')

            if is_flat_format:
                # Convert flat format to nested format
                checkpoint_lora_state = {}
                for key, tensor in raw_lora_state.items():
                    if key.endswith('.lora_A'):
                        base_name = key[:-7]
                        if base_name not in checkpoint_lora_state:
                            checkpoint_lora_state[base_name] = {}
                        checkpoint_lora_state[base_name]['lora_A'] = tensor
                    elif key.endswith('.lora_B'):
                        base_name = key[:-7]
                        if base_name not in checkpoint_lora_state:
                            checkpoint_lora_state[base_name] = {}
                        checkpoint_lora_state[base_name]['lora_B'] = tensor
                print(f"  Converted from flat format to {len(checkpoint_lora_state)} LoRA layers")
            else:
                checkpoint_lora_state = raw_lora_state
                print(f"  Found {len(checkpoint_lora_state)} LoRA layers in nested format")

            # Show sample checkpoint keys
            sample_ckpt_keys = list(checkpoint_lora_state.keys())[:3]
            print(f"  Sample checkpoint layers: {sample_ckpt_keys}")

        # Determine LoRA target based on argument or checkpoint analysis
        # If lora_rank=0, skip LoRA and train full backbone
        if args.lora_rank == 0:
            print(f"\n=== Training FULL BACKBONE (lora_rank=0, no LoRA) ===")
            lora_modules = {}
            target_patterns = []
            # Make vision backbone trainable
            for param in sam3_model.detector.backbone.vision_backbone.parameters():
                param.requires_grad = True
            trainable_vb = sum(p.numel() for p in sam3_model.detector.backbone.vision_backbone.parameters() if p.requires_grad)
            print(f"  Vision backbone trainable params: {trainable_vb:,}")
        else:
            print(f"\n=== Injecting LoRA (rank={args.lora_rank}, target={args.lora_target}) ===")

            # Include all patterns for comprehensive coverage:
            # - Standard attention: q_proj, k_proj, v_proj, out_proj
            # - Transformer MLP: linear1, linear2, fc1, fc2
            # - SAM MLPBlock: lin1, lin2 (different from linear1/linear2)
            # - Language backbone (CLIP): c_fc, c_proj
            # - General patterns: attn, mlp, self_attn, cross_attn
            target_patterns = [
                "out_proj", "q_proj", "k_proj", "v_proj",
                "self_attn", "cross_attn", "attn",
                "linear1", "linear2", "lin1", "lin2",
                "mlp", "fc1", "fc2", "c_fc", "c_proj",
            ]

            if args.lora_target == "from_checkpoint" and checkpoint_lora_state:
                # Inject LoRA into exact same layers as checkpoint
                print("  Mode: from_checkpoint - injecting into layers matching checkpoint")
                checkpoint_layer_names = set(checkpoint_lora_state.keys())

                # We need to inject into specific layers, not pattern-match
                # First, find all linear layers in the model
                lora_modules = {}
                for name, module in sam3_model.named_modules():
                    if isinstance(module, nn.Linear) and name in checkpoint_layer_names:
                        parts = name.rsplit(".", 1)
                        if len(parts) == 2:
                            parent_name, attr_name = parts
                            parent = dict(sam3_model.named_modules())[parent_name]
                        else:
                            parent = sam3_model
                            attr_name = name

                        lora_linear = LoRALinear(
                            module,
                            rank=args.lora_rank,
                            alpha=args.lora_alpha,
                            dropout=args.lora_dropout,
                        )
                        setattr(parent, attr_name, lora_linear)
                        lora_modules[name] = lora_linear

                print(f"  Injected LoRA into {len(lora_modules)} layers (matching checkpoint)")
                if len(lora_modules) < len(checkpoint_layer_names):
                    missing = checkpoint_layer_names - set(lora_modules.keys())
                    print(f"  WARNING: {len(missing)} checkpoint layers not found in model")
                    print(f"    Sample missing: {list(missing)[:3]}")
            else:
                # Select target module based on --lora-target
                if args.lora_target == "full":
                    target_module = sam3_model
                    # target_patterns.extend(["decoder", "transformer"])
                    print("  Mode: full - injecting into entire model")
                elif args.lora_target == "vision":
                    target_module = sam3_model.detector.backbone.vision_backbone
                    print("  Mode: vision - injecting into vision backbone only")
                elif args.lora_target == "language":
                    target_module = sam3_model.detector.backbone.language_backbone
                    print("  Mode: language - injecting into language backbone only")
                elif args.lora_target == "decoder":
                    target_module = sam3_model.detector.transformer
                    target_patterns.extend(["decoder", "transformer"])
                    print("  Mode: decoder - injecting into transformer decoder only")
                else:
                    target_module = sam3_model
                    target_patterns.extend(["decoder", "transformer"])

                lora_modules = inject_lora_into_model(
                    target_module,
                    rank=args.lora_rank,
                    alpha=args.lora_alpha,
                    dropout=args.lora_dropout,
                    target_modules=target_patterns,
                )
                print(f"  Injected LoRA into {len(lora_modules)} layers")

        # Load LoRA weights from checkpoint
        if checkpoint_lora_state:
            model_keys = set(lora_modules.keys())
            checkpoint_keys = set(checkpoint_lora_state.keys())

            loaded_count = 0
            for name, module in lora_modules.items():
                if name in checkpoint_lora_state:
                    module.lora_A.data.copy_(checkpoint_lora_state[name]['lora_A'].to(device))
                    module.lora_B.data.copy_(checkpoint_lora_state[name]['lora_B'].to(device))
                    loaded_count += 1

            if loaded_count == 0:
                if is_main_process:
                    print(f"\n  WARNING: No LoRA weights loaded! Layer names don't match.")
                    print(f"  Checkpoint layers: {list(checkpoint_keys)[:3]}")
                    print(f"  Model layers: {list(model_keys)[:3]}")
                    print(f"\n  Try using --lora-target from_checkpoint to auto-match layers.")
            else:
                if is_main_process:
                    print(f"  Loaded {loaded_count}/{len(checkpoint_keys)} LoRA layers from checkpoint")

        # Initialize lora_B with non-zero values for modules not in checkpoint
        # This is needed for delta-only DINO mode when checkpoint has no vision_backbone LoRA
        if args.init_lora_B_std > 0:
            init_count = 0
            for name, module in lora_modules.items():
                # Only init modules that weren't loaded from checkpoint (still at zero)
                if torch.norm(module.lora_B.data).item() < 1e-8:
                    module.init_lora_B_nonzero(std=args.init_lora_B_std)
                    init_count += 1
            if is_main_process:
                print(f"  Initialized {init_count} lora_B matrices with std={args.init_lora_B_std}")

        # Get LoRA params
        lora_params = get_lora_params(sam3_model)
        for p in lora_params:
            p.requires_grad = True
        # tracker.* LoRA (memory attention/encoder/mask-decoder) only trains
        # under --adapt-sam3-tracker; otherwise freeze it so the 84 modules
        # stay exactly at zero (the "use native tracker" arm) instead of
        # accumulating grads for params that are never in the optimizer.
        _adapt_trk = bool(getattr(args, "adapt_sam3_tracker", False))
        sam3_tracker_lora_params = []
        for _nm, _mod in sam3_model.named_modules():
            if _nm.startswith("tracker") and hasattr(_mod, "lora_A") and hasattr(_mod, "lora_B"):
                _mod.lora_A.requires_grad_(_adapt_trk)
                _mod.lora_B.requires_grad_(_adapt_trk)
                if _adapt_trk:
                    sam3_tracker_lora_params.extend([_mod.lora_A, _mod.lora_B])
        if _adapt_trk:
            # The memory-tracker forward runs WITH grad; activation
            # checkpointing on tracker submodules breaks LoRA grad flow
            # (same failure mode as vision-only LoRA).
            for _m in sam3_model.tracker.modules():
                for _attr in ("use_act_checkpoint", "act_ckpt", "grad_checkpointing", "use_act_ckpt"):
                    if hasattr(_m, _attr) and getattr(_m, _attr):
                        setattr(_m, _attr, False)
            if is_main_process:
                print(f"SAM3 tracker adaptation ON: {len(sam3_tracker_lora_params)//2} tracker.* LoRA modules trainable")

        trainable_params = sum(p.numel() for p in sam3_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in sam3_model.parameters())
        if is_main_process:
            print(f"Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")

        # Snapshot SFT LoRA weights for proximal regularization
        sft_ref_params = None
        if args.sft_proximal_weight > 0:
            sft_ref_params = [p.detach().clone() for p in lora_params]
            if is_main_process:
                n_params = sum(p.numel() for p in sft_ref_params)
                print(f"\n=== SFT Proximal Regularization ===")
                print(f"  Snapshotted {len(sft_ref_params)} LoRA tensors ({n_params:,} params)")
                print(f"  Proximal weight: {args.sft_proximal_weight}")
                print(f"  Warmup epochs: {args.sft_proximal_warmup_epochs}")

        # Create student model with DINOv2 heads
        if is_main_process:
            print(f"\n=== Creating DINOv2 model (out_dim={args.dino_out_dim}) ===")
        # Skip DINO head normalization when using delta-only mode to prevent collapse
        skip_norm = args.dino_lora_delta_only
        if skip_norm and is_main_process:
            print("  Skipping DINO head L2 normalization (delta-only mode)")
        student_model = SAM3DINOv2TracksModel(
            detector=sam3_model.detector,
            dino_out_dim=args.dino_out_dim,
            auto_detect=True,
            dino_head_skip_normalize=skip_norm,
        ).to(device)

        # =================================================================
        # Wrap student model in DDP for multi-GPU training
        # =================================================================
        # Store reference to unwrapped model for EMA and other uses
        student_model_unwrapped = student_model

        if world_size > 1:
            if is_main_process:
                print(f"\n=== Wrapping student model in DistributedDataParallel ===")
            student_model = DDP(
                student_model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False,  # Set to True if training fails
            )
            if is_main_process:
                print(f"  DDP initialized for rank {rank}/{world_size}")

        # Create EMA teacher with SEPARATE backbone (required for DINO to work)
        # NOTE: EMA teacher should NOT be wrapped in DDP, only updated on rank 0
        if is_main_process:
            print("\n=== Creating EMA teacher with separate backbone ===")
        lora_config = {
            'rank': args.lora_rank,
            'alpha': args.lora_alpha,
            'dropout': args.lora_dropout,
            'target': args.lora_target,
            'patterns': target_patterns if args.lora_rank > 0 else [],
        } if args.lora_rank > 0 else None
        ema_teacher = EMATeacher(
            student_model_unwrapped,  # Use unwrapped model for EMA
            decay=args.ema_decay,
            lora_modules=lora_modules,
            lora_config=lora_config,
            dino_head_skip_normalize=skip_norm,
        )

        # Create student augmentation for DINO loss
        # CRITICAL: Student must see different view than teacher for DINO loss to decrease
        if is_main_process:
            print(f"\n=== Creating student augmentation (strength={args.aug_strength}) ===")
        student_augmentation = DINOStudentAugmentation(
            strength=args.aug_strength,
            num_local_crops=args.num_local_crops,
            global_crop_scale=(args.global_crop_scale_min, args.global_crop_scale_max),
            local_crop_scale=(args.local_crop_scale_min, args.local_crop_scale_max),
            # SAM3 ViT backbone uses fixed rotary embedding shape; keep view resolution fixed.
            global_output_size=args.image_size,
            local_output_size=args.image_size,
            motion_aware_crop_prob=args.motion_aware_crop_prob,
            blur_prob_student=args.student_blur_prob,
            blur_prob_teacher=args.teacher_blur_prob,
            color_jitter_prob=args.student_color_jitter_prob,
            solarize_prob=0.0,
        )
        if is_main_process:
            if args.global_crop_size != args.image_size or args.local_crop_size != args.image_size:
                print(
                    f"  NOTE: Overriding crop output sizes ({args.global_crop_size}/{args.local_crop_size}) "
                    f"to fixed {args.image_size} for SAM3 backbone compatibility."
                )
            print(
                "  DINO views: "
                f"globals=2@{args.global_crop_size}px scale=({args.global_crop_scale_min:.2f},{args.global_crop_scale_max:.2f}), "
                f"locals={args.num_local_crops}@{args.local_crop_size}px scale=({args.local_crop_scale_min:.2f},{args.local_crop_scale_max:.2f}), "
                f"motion-aware-prob={args.motion_aware_crop_prob:.2f}"
            )

        # Create SAM3 detector for inference
        sam3_detector = SAM3Detector(sam3_model, device=device)
        detector = sam3_detector
        trainable_model = student_model
        trainable_params_list = [p for p in student_model.parameters() if p.requires_grad]
        # student_model wraps only sam3_model.detector; the memory tracker is a
        # sibling module, so its LoRA params must be added explicitly or they
        # silently never step.
        if sam3_tracker_lora_params:
            _existing_ids = {id(p) for p in trainable_params_list}
            trainable_params_list += [p for p in sam3_tracker_lora_params
                                      if id(p) not in _existing_ids]

        # The DINO mean-teacher, wrapped so it can be queried like a detector.
        # This is SAM3's EMA teacher for --pseudo-label-source ema, for
        # --self-train-source ema, and for trajectory proposals. Unlike the
        # yolo/ddetr path there is no separate --pseudo-label-ema-decay copy:
        # the teacher is already maintained at --ema-decay after every
        # optimizer step.
        teacher_sam3_detector = SAM3Detector(ema_teacher.teacher, device=device)

        if is_main_process:
            print("SAM3 detector created (student + EMA-teacher wrappers)")

    # End of model-specific setup
    # =====================================================================

    amp_dtype = torch.float16 if args.model_type == "deformable_detr" else torch.bfloat16
    use_grad_scaler = args.amp and amp_dtype == torch.float16
    # torch ≥ 2.4 exposes torch.amp.GradScaler("cuda", ...); older versions only
    # have torch.cuda.amp.GradScaler(...).
    if hasattr(torch.amp, "GradScaler"):
        grad_scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    else:
        grad_scaler = torch.cuda.amp.GradScaler(enabled=use_grad_scaler)

    if is_main_process:
        if args.amp:
            print(f"AMP enabled ({amp_dtype}) — GradScaler {'enabled' if use_grad_scaler else 'not needed'}")
        if args.dino_motion_threshold > 0 and args.model_type == "sam3":
            print(f"DINO motion skip threshold: {args.dino_motion_threshold}")

    # =================================================================
    # Optimizer and scheduler
    # =================================================================
    if args.model_type == "yolo":
        trainable_params_list = [
            p for p in yolo_model.model.parameters() if p.requires_grad
        ]
    elif args.model_type == "deformable_detr":
        trainable_params_list = list(ddetr_model.parameters())
    optimizer = AdamW(trainable_params_list, lr=args.lr, weight_decay=0.01)
    ts_total_epochs = max(args.epochs - args.warmup_epochs, 1)
    lr_warmup_epochs = min(max(args.lr_warmup_epochs, 0), ts_total_epochs)
    cosine_epochs = max(ts_total_epochs - lr_warmup_epochs, 1)
    scheduler = CosineAnnealingLR(optimizer, T_max=cosine_epochs)
    if is_main_process:
        print(
            f"\nLR schedule: base_lr={args.lr:.2e}, lr_warmup_epochs={lr_warmup_epochs}, "
            f"lr_warmup_start_factor={args.lr_warmup_start_factor:.3f}, cosine_epochs={cosine_epochs}"
        )

    # DINOv2 loss (SAM3 only)
    dino_loss_fn = None
    dino_debug_printed = False
    if args.model_type == "sam3":
        dino_loss_fn = DINOv2Loss(
            out_dim=args.dino_out_dim,
            teacher_temp=args.teacher_temp,
            student_temp=args.student_temp,
            center_momentum=args.center_momentum,
        ).to(device)

    def summarize_dino_logits(logits: torch.Tensor) -> Tuple[float, float, float]:
        probs = F.softmax(logits.detach(), dim=-1)
        entropy = (-(probs * torch.log(probs + 1e-12)).sum(dim=-1)).mean().item()
        max_prob = probs.max(dim=-1).values.mean().item()
        logits_std = logits.detach().std().item()
        return entropy, max_prob, logits_std

    # =================================================================
    # Training loop
    # =================================================================
    if is_main_process:
        print("\n=== Starting training ===")

    loss_history = defaultdict(list)
    gradient_history = defaultdict(list)
    eval_history = defaultdict(list)
    lora_weight_history = defaultdict(list)
    # Cache of tracker-derived pseudo-labels per clip when --freeze-pseudo-labels
    # is set. Populated on first epoch a clip is processed; reused thereafter.
    # Each entry: {'track_detections': dict, 'untracked_detections': dict, 'n_tracks': int}.
    # Cache keyed by (clip_name, window_frame_offset) so multi-window training
    # caches each window's pseudo-labels independently. In legacy single-window
    # mode the offset is auto/manual-derived and remains constant per clip, so
    # the cache effectively behaves identically to the old name-keyed version.
    frozen_pseudo_cache: Dict[Tuple[str, int], Dict] = {}
    # --count-target-source harvest: per-(clip, window) pinned self-count,
    # set on the first harvest and persisted in checkpoints like the cache above.
    count_target_cache: Dict[Tuple[str, int], int] = {}
    motion_count_cache: Dict[Tuple[str, int], float] = {}   # Lever C: per-window motion counts
    # TRACE-U: frozen SOURCE detector's per-window count, emitted offline (clip name -> c_w).
    source_cw_cache: Dict[str, int] = {}
    if args.count_target_source == "source_model":
        with open(args.count_source_cache) as _f:
            source_cw_cache = {k: int(v) for k, v in json.load(_f).items()}
        if is_main_process:
            _vals = list(source_cw_cache.values())
            print(f"[count-source] source_model anchor: loaded c_w for {len(_vals)} entries "
                  f"(mean {sum(_vals)/max(len(_vals),1):.2f}) from {args.count_source_cache}")
    tracker_gradient_history = defaultdict(list)  # SAM3 native-tracker gradient tracking
    tracker_learning_history = defaultdict(list)  # SAM3 native-tracker learning diagnostics
    probe_clip_dir = None            # held-aside clip for the epoch-boundary consistency probe
    probe_previous_track_ids = None  # previous epoch's probe track IDs
    prev_lora_vector = None
    best_loss = float('inf')
    start_epoch = 1

    # Resume support (model + optimizer + scheduler + epoch)
    if args.resume_checkpoint:
        resume_path = Path(args.resume_checkpoint)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

        checkpoint = torch.load(resume_path, map_location=device)

        # A checkpoint written under --save-ema-weights stores the EMA teacher as
        # "model_state_dict" (so predict.py evaluates the EMA detector) and the
        # student under "student_state_dict". Resume must restore the STUDENT —
        # that is what the saved optimizer moments belong to. Falling back to
        # model_state_dict here would silently restart training from the teacher.
        _resume_student = checkpoint.get("student_state_dict")
        if _resume_student is not None and is_main_process:
            print("  Checkpoint holds EMA weights as primary; resuming from 'student_state_dict'")

        if args.model_type == "yolo":
            model_state = _resume_student or checkpoint.get("model_state_dict")
            if model_state is None:
                raise ValueError(
                    f"Checkpoint {resume_path} does not contain 'model_state_dict' required for YOLO resume."
                )
            try:
                yolo_model.model.load_state_dict(model_state, strict=True)
            except RuntimeError as e:
                # Some checkpoints are saved from a fused YOLO graph (BN folded into conv).
                # If so, fuse current model before loading.
                if is_main_process:
                    print("  Strict YOLO resume load failed; trying fused-model compatibility path...")
                try:
                    yolo_model.model.fuse()
                    yolo_model.model.to(device)
                    yolo_model.model.load_state_dict(model_state, strict=True)
                    if is_main_process:
                        print("  Loaded YOLO checkpoint using fused-model compatibility.")
                except Exception as fuse_e:
                    raise RuntimeError(
                        "Failed to resume YOLO checkpoint. Tried strict load and fused-model fallback.\n"
                        f"Strict-load error: {e}\n"
                        f"Fused-fallback error: {fuse_e}"
                    ) from fuse_e
        elif args.model_type == "deformable_detr":
            model_state = _resume_student or checkpoint.get("model_state_dict")
            if model_state is None:
                raise ValueError(
                    f"Checkpoint {resume_path} does not contain 'model_state_dict' required for Deformable DETR resume."
                )
            ddetr_model.load_state_dict(model_state, strict=True)
            if is_main_process:
                print(f"  Resumed Deformable DETR model weights")
        else:
            lora_state = checkpoint.get("lora_state_dict")
            if lora_state is None:
                raise ValueError(
                    f"Checkpoint {resume_path} does not contain 'lora_state_dict' required for SAM3 resume."
                )
            loaded_count = 0
            for name, module in lora_modules.items():
                if name in lora_state:
                    module.lora_A.data.copy_(lora_state[name]["lora_A"].to(device))
                    module.lora_B.data.copy_(lora_state[name]["lora_B"].to(device))
                    loaded_count += 1
            if is_main_process:
                print(f"  Resumed LoRA layers: {loaded_count}/{len(lora_modules)}")

        if checkpoint.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            # Ensure optimizer states live on the active device.
            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(device)

        resumed_epoch = int(checkpoint.get("epoch", 0))
        start_epoch = resumed_epoch + 1
        best_loss = float(checkpoint.get("best_loss", checkpoint.get("loss", best_loss)))

        if checkpoint.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        else:
            # Backward compatibility for older checkpoints without scheduler state.
            completed_scheduler_steps = max(0, resumed_epoch - (args.warmup_epochs + lr_warmup_epochs))
            if completed_scheduler_steps > 0:
                saved_lrs = [pg["lr"] for pg in optimizer.param_groups]
                for _ in range(completed_scheduler_steps):
                    scheduler.step()
                for pg, lr in zip(optimizer.param_groups, saved_lrs):
                    pg["lr"] = lr

        # ---- Frozen pseudo-label cache (--freeze-pseudo-labels) ----
        if args.freeze_pseudo_labels:
            _rc = checkpoint.get("frozen_pseudo_cache")
            if _rc:
                frozen_pseudo_cache.update(_rc)
                if is_main_process:
                    print(f"  Restored frozen pseudo-label cache ({len(_rc)} windows)")
                if (args.count_guided_promote and args.count_guided_pseudolabels
                        and any('candidate_tracks' not in e for e in _rc.values())):
                    raise RuntimeError(
                        "--count-guided-promote: the resumed frozen pseudo-label cache carries no "
                        "promotion candidates (it was written by a run without "
                        "--count-guided-promote). Promotion would be silently inert for the rest of "
                        "this run, and it also changes epoch-1 supervision, so a frozen arm cannot "
                        "be converted into a promote arm by resuming. Start a fresh run.")
            elif start_epoch > args.freeze_pseudo_labels_from_epoch:
                print(
                    "  WARNING: resuming a --freeze-pseudo-labels run from a checkpoint "
                    "without a frozen_pseudo_cache — labels will be RE-HARVESTED from the "
                    "resumed (partially trained) weights and will differ from the "
                    "uninterrupted run's frozen labels."
                )

        # ---- Lever C: cached motion counts ----
        if args.count_target_source == "motion":
            _rmc = checkpoint.get("motion_count_cache")
            if _rmc:
                motion_count_cache.update(_rmc)
                if is_main_process:
                    print(f"  Restored motion-count cache ({len(_rmc)} windows)")
        # ---- Pinned self-count targets (--count-target-source harvest) ----
        if args.count_target_source == "harvest":
            _rcc = checkpoint.get("count_target_cache")
            if _rcc:
                count_target_cache.update(_rcc)
                if is_main_process:
                    print(f"  Restored pinned self-count targets ({len(_rcc)} windows)")
            elif start_epoch > 1:
                print("  WARNING: resuming a --count-target-source harvest run from a checkpoint "
                      "without count_target_cache — self-counts will be RE-PINNED from the "
                      "resumed weights' harvest and may differ from the uninterrupted run.")

        # ---- EMA pseudo-label teacher (--pseudo-label-source ema) ----
        if pl_teacher_model is not None:
            _t_sd = checkpoint.get("pl_teacher_state_dict")
            if _t_sd is None and checkpoint.get("weights_are_ema"):
                _t_sd = checkpoint.get("model_state_dict")
            if _t_sd is not None:
                pl_teacher_model.load_state_dict(_t_sd)
                if is_main_process:
                    print("  Restored EMA pseudo-label teacher state")
            else:
                # Old checkpoint without teacher state: the resumed student is
                # the closest approximation of the lost teacher (it trails the
                # student by EMA decay); re-initializing from SOURCE would
                # silently reset the teacher to epoch 0.
                with torch.no_grad():
                    _s = yolo_model.model if args.model_type == "yolo" else ddetr_model
                    _sp = dict(_s.named_parameters())
                    _sb = dict(_s.named_buffers())
                    for _name, _tp in pl_teacher_model.named_parameters():
                        if _name in _sp and _sp[_name].shape == _tp.shape:
                            _tp.copy_(_sp[_name])
                    for _name, _tb in pl_teacher_model.named_buffers():
                        if _name in _sb and _sb[_name].shape == _tb.shape:
                            _tb.copy_(_sb[_name])
                print(
                    "  WARNING: no EMA teacher state in checkpoint; initialized "
                    "pseudo-label teacher from the RESUMED student"
                )

        # ---- EMA self-train teacher (--self-train-source ema) ----
        if selftrain_teacher_model is not None and args.self_train_source == "ema":
            _st_sd = checkpoint.get("selftrain_teacher_state_dict")
            if _st_sd is not None:
                selftrain_teacher_model.load_state_dict(_st_sd)
                if is_main_process:
                    print("  Restored EMA self-train teacher state")
            else:
                with torch.no_grad():
                    _sp = dict(yolo_model.model.named_parameters())
                    _sb = dict(yolo_model.model.named_buffers())
                    for _name, _tp in selftrain_teacher_model.named_parameters():
                        if _name in _sp and _sp[_name].shape == _tp.shape:
                            _tp.copy_(_sp[_name])
                    for _name, _tb in selftrain_teacher_model.named_buffers():
                        if _name in _sb and _sb[_name].shape == _tb.shape:
                            _tb.copy_(_sb[_name])
                print(
                    "  WARNING: no self-train teacher state in checkpoint; initialized "
                    "from the RESUMED student"
                )

        if is_main_process:
            print(f"\n=== Resumed training from {resume_path} ===")
            print(f"  Last completed epoch: {resumed_epoch}")
            print(f"  Next epoch: {start_epoch}")
            print(f"  Restored best loss: {best_loss:.4f}")

    # Comprehensive diagnostic collector
    diag_collector = DiagnosticCollector()

    diagnostic_clips = clip_dirs[:min(args.num_diagnostic_clips, len(clip_dirs))]
    diagnostic_clip_names = [c.name for c in diagnostic_clips]
    if is_main_process:
        print(f"Tracking diagnostics for {len(diagnostic_clips)} clips: {diagnostic_clip_names}")

    # Probe clip for the SAM3 native-tracker epoch-boundary consistency check.
    if args.tracker_type == 'sam3' and clip_dirs:
        probe_clip_dir = clip_dirs[0]
        if is_main_process:
            print(f"Probe clip for tracker-consistency check: {probe_clip_dir.name}")

    # Per-clip statistics for diagnostics
    clip_stats = {c.name: defaultdict(list) for c in diagnostic_clips}

    # Define warmup (lenient) and strict tracker parameters
    warmup_tracker_params = {
        "iou_threshold": args.track_iou_threshold,  # Keep same
        "max_age": args.warmup_track_max_age,
        "min_hits": args.warmup_track_min_hits,
        "high_thresh": args.warmup_track_high_thresh,
        "low_thresh": args.warmup_track_low_thresh,
        "angle_gate_threshold": args.track_angle_gate,  # Keep same
    }
    strict_tracker_params = {
        "iou_threshold": args.track_iou_threshold,
        "max_age": args.track_max_age,
        "min_hits": args.track_min_hits,
        "high_thresh": args.track_high_thresh,
        "low_thresh": args.track_low_thresh,
        "angle_gate_threshold": args.track_angle_gate,
    }

    if is_main_process:
        # One grep-able line summarizing the PSEUDO-LABEL REFRESH POLICY, for
        # post-flight assertions. The two campaigns differ only here, and
        # both failure modes are silent: a hard-coded --freeze-pseudo-labels
        # that an appended --no-freeze-pseudo-labels was meant to undo, and a
        # --pseudo-label-source that fell back to 'student' because the backend
        # never built a teacher. Print the resolved values, not the intent.
        if args.freeze_pseudo_labels:
            _pl_freeze = f"FROZEN from epoch {args.freeze_pseudo_labels_from_epoch}"
        else:
            _pl_freeze = "REFRESHED every epoch"
        if args.pseudo_label_source == "ema":
            _pl_decay = (args.ema_decay if args.model_type == "sam3"
                         else (args.pseudo_label_ema_decay
                               if args.pseudo_label_ema_decay is not None else args.ema_decay))
            _pl_src = (f"EMA teacher (decay={_pl_decay}, "
                       f"{'DINO mean-teacher, --ema-decay' if args.model_type == 'sam3' else '--pseudo-label-ema-decay'})")
        else:
            _pl_src = "STUDENT"
        print(f"\nPseudo-label policy: harvest source={_pl_src}; labels {_pl_freeze}")
        # Second grep-able line: which supervision channels are live. The
        # 2x2 ablation arms differ ONLY here, and every failure mode is silent
        # (a hard-coded --count-guided-pseudolabels an appended --no-... was
        # meant to undo; a --track-weight 0 that still left a count term alive
        # through --count-loss-weight; self-training boxes that were meant to
        # be frozen but re-harvest each epoch). Print resolved values.
        _st_policy = "off"
        if args.self_train_weight > 0:
            _st_policy = (f"ON (weight={args.self_train_weight}, source={args.self_train_source}, "
                          f"conf>={args.self_train_conf_thresh}, labels "
                          f"{'FROZEN with the tracker labels' if (args.freeze_pseudo_labels and args.freeze_self_train_labels) else 'RE-HARVESTED every epoch'})")
        print(f"Supervision channels: track_weight={args.track_weight}; "
              f"count_loss_weight={args.count_loss_weight} (method={args.track_count_method}, "
              f"count_only_loss={args.count_only_loss}); "
              f"count_guided_pseudolabels={'ON' if args.count_guided_pseudolabels else 'OFF'}; "
              f"adaptive_bg_scale={args.adaptive_bg_scale}; self_train={_st_policy}")
        # Third grep-able line (count-supervision decider): where the
        # count TARGET comes from and which count-guided selection extensions
        # are live. Printed as its own line so the regexes above stay valid.
        if args.count_target_source == "const":
            _cs = f"const (K={args.count_target_const} for every window)"
        elif args.count_target_source == "harvest":
            _cs = "harvest (self-count = first-harvest n_tracks per window, pinned; no target labels)"
        elif args.count_target_source == "teacher_mass":
            _cs = "teacher_mass (EMA teacher confidence mass per window, recomputed each epoch; count-free)"
        elif args.count_target_source == "motion":
            _cs = (f"motion (frame-difference blob count, k={args.motion_count_thresh_k}, "
                   f"min_area={args.motion_count_min_area}, agg={args.motion_count_agg}; detector-independent, no labels)")
        elif args.count_target_source == "source_model":
            # Was missing: source_model arms fell through to the "gt" banner
            # (cosmetic only — resolution uses source_cw_cache; see the
            # "[count-source] source_model anchor" line printed above).
            _cs = (f"source_model (frozen source detector's own harvest count per window, "
                   f"pinned from {args.count_source_cache}; no target labels)")
        else:
            _cs = f"gt (gt.txt, type={args.count_target_type})"
        print(f"Count target source: {_cs}; "
              f"count_guided_promote={'ON' if (args.count_guided_promote and args.count_guided_pseudolabels) else 'OFF'}"
              f"{f' (min_len={args.count_guided_promote_min_length})' if (args.count_guided_promote and args.count_guided_pseudolabels) else ''}; "
              f"count_calibrated_gates={'ON' if args.count_calibrated_gates else 'OFF'}"
              f"{f' (ladder={args.count_gates_ladder})' if args.count_calibrated_gates else ''}")

        if warmup_tracker_params == strict_tracker_params:
            frozen_why = ("--freeze-tracker-params" if args.freeze_tracker_params
                          else "warmup-track-* == track-*")
            print(f"\nTracker parameters: FROZEN for all epochs ({frozen_why})")
            print(f"  min_hits={strict_tracker_params['min_hits']}, "
                  f"max_age={strict_tracker_params['max_age']}, "
                  f"high_thresh={strict_tracker_params['high_thresh']:.2f}, "
                  f"low_thresh={strict_tracker_params['low_thresh']:.2f}, "
                  f"iou={strict_tracker_params['iou_threshold']:.3f}, "
                  f"angle_gate={strict_tracker_params['angle_gate_threshold']:.1f}")
            print(f"  tracker_type={getattr(args, 'tracker_type', 'kalman')} "
                  f"(no trainable parameters in any backend)")
        else:
            print(f"\nTracker parameter schedule:")
            print(f"  Warmup (epochs 1-{args.warmup_epochs}): min_hits={warmup_tracker_params['min_hits']}, "
                  f"max_age={warmup_tracker_params['max_age']}, high_thresh={warmup_tracker_params['high_thresh']:.2f}")
            print(f"  Transition (epochs {args.warmup_epochs+1}-{args.warmup_epochs+args.tracker_transition_epochs}): "
                  f"interpolate to strict")
            print(f"  Strict (epochs >{args.warmup_epochs+args.tracker_transition_epochs}): "
                  f"min_hits={strict_tracker_params['min_hits']}, max_age={strict_tracker_params['max_age']}, "
                  f"high_thresh={strict_tracker_params['high_thresh']:.2f}")

    # ---- CleanAdapt pseudo-label filter (optional) ----
    cleanadapt_filter = None
    if getattr(args, "cleanadapt_enable", False):
        # schedule_iters must count what _global_iter actually counts: one
        # record() per optimizer step on THIS rank. epochs*len(clip_dirs)
        # over-counts under --all-windows/DDP/grad-accum/warmup, stretching
        # the keep-ratio ramp. (Identical value in all shipped cleanadapt
        # configs: single process, accum 1, warmup 0, one window per clip.)
        n_units = len(clip_windows[rank::world_size]) if world_size > 1 else len(clip_windows)
        total_iters = max(1, (args.epochs - args.warmup_epochs)
                          * math.ceil(n_units / max(1, args.grad_accum_steps)))
        cleanadapt_filter = CleanAdaptFilter(
            keep_ratio=args.cleanadapt_keep_ratio,
            history_len=args.cleanadapt_history_len,
            warmup_iters=args.cleanadapt_warmup_iters,
            schedule=args.cleanadapt_schedule,
            schedule_iters=total_iters,
        )
        if is_main_process:
            print(f"\n=== CleanAdapt filter enabled ===")
            print(f"  keep_ratio={args.cleanadapt_keep_ratio}, "
                  f"mode={args.cleanadapt_mode}, "
                  f"schedule={args.cleanadapt_schedule}, "
                  f"warmup_iters={args.cleanadapt_warmup_iters}, "
                  f"history_len={args.cleanadapt_history_len}")

    for epoch in range(start_epoch, args.epochs + 1):
        is_warmup = epoch <= args.warmup_epochs
        dino_supported = args.model_type == "sam3" and dino_loss_fn is not None and args.dino_weight > 0
        dino_active = dino_supported and (not is_warmup) and (epoch > args.warmup_epochs + args.dino_warmup_epochs)
        if not dino_supported:
            dino_status = "DINO-N/A"
        elif is_warmup:
            dino_status = "DINO-OFF"
        elif dino_active:
            dino_status = "DINO-ON"
        else:
            dino_status = f"DINO-WARMUP({args.dino_warmup_epochs - (epoch - args.warmup_epochs)} left)"

        if is_warmup:
            phase_str = "WARMUP"
        elif args.model_type == "sam3":
            phase_str = f"TEACHER-STUDENT [{dino_status}]"
        else:
            phase_str = "TRAIN"
        in_lr_warmup = False
        dino_debug_printed = False  # Reset each epoch to print stats once per epoch
        ema_debug_done = False  # Print EMA debug info once per epoch

        # Teacher temperature warmup: start high (more uniform targets) and
        # anneal to the final sharp temperature over the first N DINO epochs.
        # This prevents the initial near-zero (teacher_out - center) from producing
        # uniform softmax with zero gradients — the main cause of DINO loss stalling.
        if dino_active and dino_loss_fn is not None and args.teacher_temp_warmup_epochs > 0:
            dino_epoch = epoch - args.warmup_epochs - args.dino_warmup_epochs  # 1-indexed
            if dino_epoch <= args.teacher_temp_warmup_epochs:
                warmup_frac = (dino_epoch - 1) / max(args.teacher_temp_warmup_epochs - 1, 1)
                current_teacher_temp = (
                    args.teacher_temp_warmup_from
                    + (args.teacher_temp - args.teacher_temp_warmup_from) * warmup_frac
                )
            else:
                current_teacher_temp = args.teacher_temp
            dino_loss_fn.set_teacher_temp(current_teacher_temp)
        if not is_warmup:
            ts_epoch_idx = epoch - args.warmup_epochs  # 1-indexed within teacher-student phase
            if lr_warmup_epochs > 0 and ts_epoch_idx <= lr_warmup_epochs:
                in_lr_warmup = True
                warmup_progress = (ts_epoch_idx - 1) / max(lr_warmup_epochs - 1, 1)
                lr_scale = args.lr_warmup_start_factor + (1.0 - args.lr_warmup_start_factor) * warmup_progress
                current_lr = args.lr * lr_scale
                for param_group in optimizer.param_groups:
                    param_group["lr"] = current_lr
            elif lr_warmup_epochs > 0 and ts_epoch_idx == lr_warmup_epochs + 1:
                # Reset to base LR once before cosine scheduler starts stepping.
                for param_group in optimizer.param_groups:
                    param_group["lr"] = args.lr

        # Get interpolated tracker parameters for this epoch
        current_tracker_params = get_tracker_params_for_epoch(
            epoch=epoch,
            warmup_epochs=args.warmup_epochs,
            transition_epochs=args.tracker_transition_epochs,
            warmup_params=warmup_tracker_params,
            strict_params=strict_tracker_params,
        )

        if is_main_process:
            print(f"\n{'='*60}")
            print(f"Epoch {epoch}/{args.epochs} - {phase_str}")
            print(f"  Tracker: min_hits={current_tracker_params['min_hits']}, "
                  f"max_age={current_tracker_params['max_age']}, "
                  f"high_thresh={current_tracker_params['high_thresh']:.3f}")
            if not is_warmup:
                lr_phase = "LR-WARMUP" if in_lr_warmup else "COSINE"
                print(f"  LR: {optimizer.param_groups[0]['lr']:.2e} ({lr_phase})")
                if dino_active and dino_loss_fn is not None:
                    print(f"  Teacher temp: {dino_loss_fn.teacher_temp:.4f}")
            print(f"{'='*60}")

        # Phase setup
        if args.model_type == "yolo":
            # YOLO: always train mode, no warmup freeze
            if is_warmup:
                yolo_model.model.eval()
            else:
                yolo_model.model.train()
        elif args.model_type == "deformable_detr":
            if is_warmup:
                ddetr_model.eval()
            else:
                ddetr_model.train()
        else:
            # SAM3: freeze LoRA params during warmup
            if is_warmup:
                for p in lora_params:
                    p.requires_grad = False
                student_model.eval()
            else:
                for p in lora_params:
                    p.requires_grad = True
                student_model.train()

        epoch_losses = defaultdict(float)
        epoch_tracks = 0
        epoch_gt = 0
        epoch_tracked_dets = 0
        epoch_untracked_dets = 0
        epoch_covered_gt = 0
        epoch_total_gt = 0
        clip_count = 0
        epoch_grad_norms = []
        epoch_grad_abs_means = []
        epoch_grad_abs_maxes = []
        epoch_clip_gt_stats = {}  # clip_name -> (covered_gt, total_gt)
        # Track loss component breakdown for debugging
        epoch_track_loss_components = defaultdict(float)  # ce, bbox, giou, background, untracked
        epoch_track_loss_counts = 0  # Number of frames with track loss
        epoch_all_confidences = []  # All matched confidences for histogram
        # Count loss component breakdown for debugging
        epoch_count_loss_components = defaultdict(float)  # soft_loss, count_penalty, direction_loss, overcounting, undercounting
        epoch_count_loss_counts = 0  # Number of clips with count loss
        # FN recovery loss components
        epoch_fn_recovery_components = defaultdict(float)  # deficit, n_borderline, recovery_loss
        epoch_fn_recovery_counts = 0  # Frames with FN recovery loss applied
        # Query-level count loss components
        epoch_query_count_components = defaultdict(float)  # soft_count, count_error
        # Trajectory proposal stats (SAM3 only)
        epoch_traj_proposal_count = 0
        epoch_traj_matched_count = 0
        epoch_traj_loss_sum = 0.0
        # SAM3 native-tracker diagnostics (only populated with --tracker-type sam3)
        epoch_tracker_count_grad_norms = []
        epoch_tracker_soft_counts = []
        epoch_tracker_target_counts = []
        epoch_tracker_conf_means = []
        epoch_tracker_conf_stds = []
        epoch_tracker_n_tracks = []
        epoch_tracker_n_total_tracks = []
        epoch_tracker_has_grad = []
        epoch_track_lengths = []
        epoch_fragmentation_rates = []
        epoch_n_long_tracks = []
        epoch_off_diag_similarities = []
        epoch_per_layer_grads = defaultdict(list)
        # Pseudo-label quality records for --log-pl-quality
        # Tracker-free count-only / self-training stats
        epoch_count_only_stats = defaultdict(float)  # soft_count, target, abs_err, n_frames
        epoch_selftrain_stats = defaultdict(float)   # n_pseudo, ce, n_frames
        # Drop loss stats for debugging
        epoch_bg_dropped = 0  # Total background samples dropped
        epoch_bg_kept = 0  # Total background samples kept
        # Adaptive background loss stats
        epoch_effective_bg_weights = []  # Track effective BG weights per frame
        epoch_count_errors = []  # Track count errors per frame

        # DropLoss probability for this epoch
        if not is_warmup and args.drop_loss_epochs > 0:
            ts_epoch = epoch - args.warmup_epochs
            if ts_epoch <= args.drop_loss_epochs:
                progress = (ts_epoch - 1) / max(args.drop_loss_epochs - 1, 1)
                current_drop_loss_prob = args.drop_loss_prob * (1 - progress)
            else:
                current_drop_loss_prob = 0.0
        else:
            current_drop_loss_prob = 0.0

        # Count loss weight warmup (ramp from start_factor to 1.0 over warmup epochs)
        if not is_warmup and args.count_loss_warmup_epochs > 0:
            ts_epoch = epoch - args.warmup_epochs
            if ts_epoch <= args.count_loss_warmup_epochs:
                warmup_progress = (ts_epoch - 1) / max(args.count_loss_warmup_epochs - 1, 1)
                count_loss_scale = (
                    args.count_loss_warmup_start_factor
                    + (1.0 - args.count_loss_warmup_start_factor) * warmup_progress
                )
                current_count_loss_weight = args.count_loss_weight * count_loss_scale
                if is_main_process:
                    print(f"  Count loss weight: {current_count_loss_weight:.3f} "
                          f"(warmup {ts_epoch}/{args.count_loss_warmup_epochs}, "
                          f"scale={count_loss_scale:.2f})")
            else:
                current_count_loss_weight = args.count_loss_weight
        else:
            current_count_loss_weight = args.count_loss_weight

        # Distribute training units (clip, win_offset, win_idx) across GPUs.
        # With --all-windows ON this list is K× longer than clip_dirs.
        if world_size > 1:
            my_clip_windows = clip_windows[rank::world_size]
        else:
            my_clip_windows = clip_windows

        # Only show progress bar on main process
        if is_main_process:
            pbar = tqdm(my_clip_windows, desc=f"Epoch {epoch}")
        else:
            pbar = my_clip_windows

        if not is_warmup:
            optimizer.zero_grad(set_to_none=True)
            accum_steps = 0

        for clip_idx, (clip_dir, win_offset, win_idx) in enumerate(pbar):
            try:
                # Pre-computed window offset (auto/manual single-window in legacy
                # mode; tiled non-overlapping in --all-windows mode).
                clip_frame_offset = win_offset

                # Load frames (with optional offset to skip empty early frames)
                frames, actual_offset, original_size = load_clip_frames(
                    clip_dir, args.image_size, args.max_frames,
                    frame_offset=clip_frame_offset,
                )
                T = frames.shape[0]
                motion_masks = compute_motion_masks(frames.to(device)).cpu()
                frames = frames.cpu()

                # GT count scoped to the loaded frame window.
                gt_path = annotations_root / args.domain / clip_dir.name / "gt.txt"
                if args.count_target_type == "unique":
                    target_count = get_fish_count_from_mot(
                        gt_path, max_frames=args.max_frames, frame_offset=actual_offset,
                    )
                else:
                    target_count = get_directed_count_from_mot(
                        gt_path, max_frames=args.max_frames, frame_offset=actual_offset,
                        image_width=get_image_width_for_clip(clip_dir),
                        mode=args.count_target_type, line_norm=0.5,
                    )
                # True GT count, kept for the [count-source] diagnostic only.
                gt_count_true = target_count
                # --count-target-source const: one scalar for every window,
                # substituted BEFORE the noise block so the two axes compose.
                # ('harvest' is resolved after the harvest below, where n_tracks
                # exists; it applies the same noise there.)
                if args.count_target_source == "const":
                    target_count = int(args.count_target_const)
                    if epoch == 1 and is_main_process:
                        print(f"[count-source] {clip_dir.name} win{win_idx}: gt={gt_count_true} "
                              f"-> target={target_count} (source=const)")
                elif args.count_target_source == "motion":
                    _mkey = (clip_dir.name, win_offset)
                    if _mkey not in motion_count_cache:
                        _mc, _mpf = compute_motion_count(
                            frames, k=args.motion_count_thresh_k,
                            min_area=args.motion_count_min_area, agg=args.motion_count_agg)
                        motion_count_cache[_mkey] = _mc
                        if epoch == 1 and is_main_process and clip_idx < 5:
                            print(f"[count-source] {clip_dir.name} win{win_idx}: gt={gt_count_true} "
                                  f"-> target={_mc:.1f} (source=motion, per-frame blobs "
                                  f"min/med/max={min(_mpf)}/{int(np.median(_mpf))}/{max(_mpf)})")
                    # integer cardinality: rounds so the top-K budget is well-defined
                    target_count = int(round(motion_count_cache[_mkey]))
                elif args.count_target_source == "source_model":
                    # TRACE-U: fixed, source-derived per-window count. Not inflatable
                    # by the student. Cache keys: "<clip>|<win_offset>" (per window,
                    # required under --all-windows) with a fallback to the bare clip
                    # name (the original one-window-per-clip P0 cache).
                    _wkey = f"{clip_dir.name}|{win_offset}"
                    if _wkey in source_cw_cache:
                        target_count = int(source_cw_cache[_wkey]); _ksrc = "window"
                    elif clip_dir.name in source_cw_cache:
                        target_count = int(source_cw_cache[clip_dir.name]); _ksrc = "clip"
                    else:
                        raise KeyError(
                            f"--count-target-source source_model: neither {_wkey!r} nor "
                            f"{clip_dir.name!r} in --count-source-cache {args.count_source_cache}")
                    if epoch == 1 and is_main_process:
                        print(f"[count-source] {clip_dir.name} win{win_idx} off{win_offset}: gt={gt_count_true} "
                              f"-> target={target_count} (source=source_model, frozen source c_w, {_ksrc} key)")
                # (Under --count-target-source harvest the GT value is discarded
                # after the harvest, so it is neither noised nor logged here; the
                # harvest block applies the same noise to the pinned self-count.)
                if (args.count_target_source != "harvest"
                        and (args.count_noise_sigma > 0 or args.count_noise_mode in ("bucket", "zero"))):
                    clean_count = target_count
                    target_count = apply_count_noise(
                        target_count, clip_dir.name,
                        noise_sigma=args.count_noise_sigma,
                        noise_mode=args.count_noise_mode,
                        noise_seed=args.count_noise_seed,
                        bucket_width=args.count_bucket_width,
                        noise_frac=args.count_noise_frac,
                    )
                    if epoch == 1:
                        print(f"[count-noise] {clip_dir.name} win{win_idx}: "
                              f"{clean_count} -> {target_count} (mode={args.count_noise_mode}, "
                              f"sigma={args.count_noise_sigma}, seed={args.count_noise_seed})")

                # =================================================
                # Detection inference
                # =================================================
                # Enable debug for first clip of first epoch
                debug_detection = (epoch == 1 and clip_idx == 0)
                inf_amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if args.amp else nullcontext()
                # Detection floor. Nominal = the tracker's low gate (the pool
                # contains nothing below it). With --count-calibrated-gates the
                # detector runs once at min(ladder) x low so sub-nominal rungs
                # are reachable; the student's own `detections` are re-filtered
                # at the nominal low below so the top-K query budget is unchanged.
                _det_floor = current_tracker_params['low_thresh']
                if args.count_calibrated_gates and count_gates_ladder is not None:
                    _det_floor = current_tracker_params['low_thresh'] * min(count_gates_ladder)
                with torch.no_grad(), inf_amp_ctx:
                    if args.model_type == "sam3":
                        ema_teacher.teacher.eval()
                        detections = detector.inference(
                            frames,
                            text_prompt=args.text_prompt,
                            conf_threshold=_det_floor,
                            debug=debug_detection,
                        )
                    elif args.model_type == "deformable_detr":
                        detections = detector.inference(
                            frames,
                            conf_threshold=_det_floor,
                            debug=debug_detection,
                        )
                    else:
                        # YOLO inference
                        detections = detector.inference(
                            frames,
                            conf_threshold=_det_floor,
                        )

                # Detections that become tracker input (and therefore
                # pseudo-labels). Default = the student's own detections, i.e.
                # labels are re-derived from the current detector every epoch.
                # With --pseudo-label-source ema an EMA teacher harvests them
                # instead. `detections` itself stays student-derived so the
                # top-K query budget below is unchanged across arms.
                pl_detections = detections
                if args.model_type == "sam3" and args.pseudo_label_source == "ema":
                    # SAM3 reuses the DINO mean-teacher rather than a separate
                    # EMA copy. text_prompt MUST be forwarded: SAM3Detector
                    # defaults to "sonarfish" and a prompt mismatch returns
                    # ZERO detections, which looks exactly like a collapsed
                    # checkpoint.
                    with torch.no_grad(), inf_amp_ctx:
                        pl_detections = teacher_sam3_detector.inference(
                            frames,
                            text_prompt=args.text_prompt,
                            conf_threshold=_det_floor,
                        )
                elif pl_teacher_detector is not None:
                    with torch.no_grad(), inf_amp_ctx:
                        pl_detections = pl_teacher_detector.inference(
                            frames,
                            conf_threshold=_det_floor,
                        )
                if _det_floor < current_tracker_params['low_thresh']:
                    # Restore the nominal student pool (top-K budget, diagnostics,
                    # pl-quality) — only the harvest pool keeps the lower floor.
                    _nom_low_t = current_tracker_params['low_thresh']
                    detections = [
                        (b[sc >= _nom_low_t], sc[sc >= _nom_low_t]) if sc.numel() > 0 else (b, sc)
                        for (b, sc) in detections
                    ]

                # =================================================
                # Count-only / self-training prep (tracker-free).
                # Per-frame GT box counts (for count-only 'frame' mode) and
                # per-frame self-training pseudo-labels with NO trajectory
                # association. 'student' self-labeling reuses the detections
                # just harvested above (the same pool TRACE feeds its tracker);
                # 'frozen' runs a frozen source detector. Boxes are cxcywh
                # normalized (detector.inference format), ready for
                # compute_track_aware_loss.
                # =================================================
                gt_frame_box_counts = None
                if args.count_only_loss == "frame":
                    gt_frame_box_counts = get_per_frame_box_counts_from_mot(
                        gt_path, num_frames=T, frame_offset=actual_offset,
                    )

                selftrain_pseudo_boxes = None
                # Frozen self-training boxes (--freeze-self-train-labels): the
                # per-(clip, window) cache key and freeze gate are the SAME ones
                # the tracker-derived labels use below (computed again there,
                # identically), so both label kinds freeze at the same epoch.
                _st_pseudo_key = (clip_dir.name, win_offset)
                _st_freeze_active = (args.freeze_pseudo_labels
                                     and args.freeze_self_train_labels
                                     and epoch >= args.freeze_pseudo_labels_from_epoch)
                _st_cached = (frozen_pseudo_cache.get(_st_pseudo_key, {}).get('selftrain_pseudo_boxes')
                              if _st_freeze_active else None)
                if _st_cached is not None and args.self_train_weight > 0 and not is_warmup:
                    selftrain_pseudo_boxes = [b.to(device) for b in _st_cached]
                elif args.self_train_weight > 0 and not is_warmup:
                    if (args.model_type == "sam3" and args.self_train_source == "ema"
                            and teacher_sam3_detector is not None):
                        # SAM3's self-training teacher is the DINO mean-teacher.
                        # text_prompt MUST be forwarded (see the pseudo-label
                        # harvest above) or this silently yields zero boxes.
                        with torch.no_grad(), inf_amp_ctx:
                            st_dets = teacher_sam3_detector.inference(
                                frames,
                                text_prompt=args.text_prompt,
                                conf_threshold=args.self_train_conf_thresh,
                            )
                    elif args.self_train_source in ("frozen", "ema") and selftrain_teacher_detector is not None:
                        with torch.no_grad(), inf_amp_ctx:
                            st_dets = selftrain_teacher_detector.inference(
                                frames, conf_threshold=args.self_train_conf_thresh,
                            )
                    else:
                        st_dets = detections  # student self-labeling
                    selftrain_pseudo_boxes = []
                    for fi in range(T):
                        boxes_cxcywh, scores = st_dets[fi]
                        if scores.numel() > 0:
                            keep = scores >= args.self_train_conf_thresh
                            selftrain_pseudo_boxes.append(boxes_cxcywh[keep].to(device))
                        else:
                            selftrain_pseudo_boxes.append(torch.empty(0, 4, device=device))

                # =================================================
                # Build tracks (using current epoch's tracker params)
                # =================================================
                tracker_type = getattr(args, 'tracker_type', 'kalman')

                # Parse SLDS/Kalman mixture options if needed
                slds_modes = None
                kalman_mix_filters = None
                if hasattr(args, 'tracker_slds_modes') and args.tracker_slds_modes:
                    slds_modes = [m.strip() for m in args.tracker_slds_modes.split(',')]
                if hasattr(args, 'tracker_kalman_mix_filters') and args.tracker_kalman_mix_filters:
                    kalman_mix_filters = [f.strip() for f in args.tracker_kalman_mix_filters.split(',')]
                slds_initial_mode = getattr(args, 'tracker_slds_initial_mode', 'cruise')

                if tracker_type == 'sam3':
                    # SAM3's native memory tracker (--model-type sam3 enforced at
                    # parse time). Same update interface as TrackManager; no angle
                    # gate, no SLDS/mixture modes.
                    tracker = SAM3NativeTrackerAdapter(
                        sam3_model=sam3_model,
                        iou_threshold=current_tracker_params['iou_threshold'],
                        max_age=current_tracker_params['max_age'],
                        min_hits=current_tracker_params['min_hits'],
                        frame_width=args.image_size,
                        frame_height=args.image_size,
                        high_thresh=current_tracker_params['high_thresh'],
                        low_thresh=current_tracker_params['low_thresh'],
                    )
                else:
                    tracker = TrackManager(
                        iou_threshold=current_tracker_params['iou_threshold'],
                        max_age=current_tracker_params['max_age'],
                        min_hits=current_tracker_params['min_hits'],
                        frame_width=args.image_size,
                        frame_height=args.image_size,
                        high_thresh=current_tracker_params['high_thresh'],
                        low_thresh=current_tracker_params['low_thresh'],
                        angle_gate_threshold=current_tracker_params['angle_gate_threshold'],
                        tracker_type=tracker_type,
                        slds_modes=slds_modes,
                        slds_initial_mode=slds_initial_mode,
                        kalman_mix_filters=kalman_mix_filters,
                        record_gap_rehits=args.harvest_record_gap_rehits,
                    )

                # If pseudo-labels are frozen and we've seen this clip before,
                # reuse the cached tracker outputs. This stabilizes the CE
                # supervision signal across epochs (otherwise track_detections
                # drift each epoch as model output changes, and CE chases a
                # moving target). The `tracker` instance above remains empty;
                # downstream code that touches `tracker` directly (diagnostic
                # plots) will produce empty results on cache hits, which is OK.
                # Cache key includes the window offset so multi-window training
                # caches each window's pseudo-labels independently.
                pseudo_key = (clip_dir.name, win_offset)
                freeze_active = (args.freeze_pseudo_labels
                                 and epoch >= args.freeze_pseudo_labels_from_epoch)
                cached = frozen_pseudo_cache.get(pseudo_key) if freeze_active else None
                # Promotion candidates (--count-guided-promote) and the
                # chosen harvest gates (--count-calibrated-gates) live next to
                # the labels: captured on the harvest epoch, cached with them.
                candidate_tracks: Dict[int, List[Tuple[int, np.ndarray, float]]] = {}
                harvest_gates = (current_tracker_params['high_thresh'],
                                 current_tracker_params['low_thresh'])
                if cached is not None:
                    track_detections = cached['track_detections']
                    untracked_detections = cached['untracked_detections']
                    n_tracks = cached['n_tracks']
                    candidate_tracks = cached.get('candidate_tracks', {})
                    harvest_gates = cached.get('harvest_gates', harvest_gates)
                else:
                    # One numpy pool per frame from the (teacher or student)
                    # detections; the tracker is pure CPU on top of it, so it
                    # can be re-run at other gates without touching the detector.
                    _pool = []
                    for frame_idx in range(T):
                        boxes_cxcywh, scores_t = pl_detections[frame_idx]
                        if boxes_cxcywh.numel() > 0:
                            boxes_xyxy = box_cxcywh_to_xyxy(boxes_cxcywh).cpu().numpy()
                            boxes_xyxy[:, [0, 2]] *= args.image_size
                            boxes_xyxy[:, [1, 3]] *= args.image_size
                            scores = scores_t.cpu().numpy()
                            widths = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
                            heights = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
                            valid = (widths > 1) & (heights > 1) & np.isfinite(boxes_xyxy).all(axis=1)
                            _pool.append((boxes_xyxy[valid], scores[valid]))
                        else:
                            _pool.append((np.empty((0, 4)), np.empty((0,))))

                    def _build_tracker(_high, _low):
                        if tracker_type == 'sam3':
                            return SAM3NativeTrackerAdapter(
                                sam3_model=sam3_model,
                                iou_threshold=current_tracker_params['iou_threshold'],
                                max_age=current_tracker_params['max_age'],
                                min_hits=current_tracker_params['min_hits'],
                                frame_width=args.image_size,
                                frame_height=args.image_size,
                                high_thresh=_high,
                                low_thresh=_low,
                            )
                        return TrackManager(
                            iou_threshold=current_tracker_params['iou_threshold'],
                            max_age=current_tracker_params['max_age'],
                            min_hits=current_tracker_params['min_hits'],
                            frame_width=args.image_size,
                            frame_height=args.image_size,
                            high_thresh=_high,
                            low_thresh=_low,
                            angle_gate_threshold=current_tracker_params['angle_gate_threshold'],
                            tracker_type=tracker_type,
                            slds_modes=slds_modes,
                            slds_initial_mode=slds_initial_mode,
                            kalman_mix_filters=kalman_mix_filters,
                            record_gap_rehits=args.harvest_record_gap_rehits,
                        )

                    def _harvest(_high, _low, _want_candidates):
                        """Exactly the historical harvest at gates (_high, _low):
                        feed the pool (floored at _low, matching a detector run at
                        conf_threshold=_low), finalize, stitch, take valid tracks +
                        untracked dets, apply the min-length/min-conf quality
                        filter. Returns (tracker, track_detections,
                        untracked_detections, n_tracks, candidate_tracks)."""
                        _tm = _build_tracker(_high, _low)
                        for _fi in range(T):
                            _b, _s = _pool[_fi]
                            if _s.shape[0] > 0:
                                _k = _s >= _low
                                _tm.update(_b[_k], _s[_k], _fi)
                            else:
                                _tm.update(np.empty((0, 4)), np.empty((0,)), _fi)
                        _tm.finalize()
                        _stitch = None
                        if args.tracklet_stitching and hasattr(_tm, "stitch_tracklets"):
                            _stitch = _tm.stitch_tracklets(
                                max_gap=args.stitch_max_gap,
                                dist_ratio=args.stitch_dist_ratio,
                                min_component_hits=args.stitch_min_component_hits,
                            )
                        _td = _tm.get_track_consistent_detections()
                        _ud = _tm.get_untracked_detections()
                        _cands: Dict[int, List[Tuple[int, np.ndarray, float]]] = {}
                        _n_before = len(_td)
                        if (args.pseudo_min_track_length > 1
                                or args.pseudo_min_track_conf > 0.0):
                            _filtered: Dict[int, List[Tuple[int, np.ndarray, float]]] = {}
                            for _tid, _dets in _td.items():
                                if len(_dets) < args.pseudo_min_track_length:
                                    if _want_candidates:
                                        _cands[_tid] = _dets
                                    continue
                                _avg = float(np.mean([_sc for _, _, _sc in _dets])) if _dets else 0.0
                                if _avg < args.pseudo_min_track_conf:
                                    if _want_candidates:
                                        _cands[_tid] = _dets
                                    continue
                                _filtered[_tid] = _dets
                            _td = _filtered
                        if _want_candidates:
                            # Sub-min_hits tracklets (never valid tracks). Their
                            # dets are also in _ud; promotion removes them there.
                            try:
                                if tracker_type == 'sam3':
                                    for _tid, _dets in getattr(_tm, "_all_detections", {}).items():
                                        if _tid not in _td and _tid not in _cands and _dets:
                                            _cands[_tid] = list(_dets)
                                else:
                                    for _t in list(getattr(_tm, "tracks", [])) + list(getattr(_tm, "dead_tracks", [])):
                                        _tid = getattr(_t, "track_id", None)
                                        if _tid is None or _tid in _td or _tid in _cands:
                                            continue
                                        _fids = list(getattr(_t, "frame_ids", []))
                                        _bxs = list(getattr(_t, "boxes", []))
                                        _scs = list(getattr(_t, "scores", []))
                                        _m = min(len(_fids), len(_bxs), len(_scs))
                                        if _m > 0:
                                            _cands[_tid] = [(int(_fids[_i]), np.asarray(_bxs[_i], dtype=np.float32), float(_scs[_i]))
                                                            for _i in range(_m)]
                            except Exception as _exc:  # never let diagnostics break the harvest
                                if clip_idx == 0 and is_main_process:
                                    print(f"    [count-promote] candidate capture skipped: {_exc}")
                        return _tm, _td, _ud, len(_td), _cands, _stitch, _n_before

                    _want_c = bool(args.count_guided_promote and args.count_guided_pseudolabels)
                    _nom_high = current_tracker_params['high_thresh']
                    _nom_low = current_tracker_params['low_thresh']
                    if args.count_calibrated_gates and target_count > 0:
                        # Directional walk over the ladder: n_tracks is
                        # (approximately) non-increasing in the gate, so start at
                        # nominal, step toward the target, stop once it is crossed.
                        # Drop structurally dead rungs (a probability gate above
                        # 1.0 can never admit a detection); nominal always stays.
                        _ladder = [_f for _f in count_gates_ladder
                                   if _nom_high * _f <= 1.0 or abs(_f - 1.0) < 1e-9]
                        _i0 = min(range(len(_ladder)), key=lambda _j: abs(_ladder[_j] - 1.0))
                        _results = {}

                        def _run_rung(_j):
                            if _j not in _results:
                                _f = _ladder[_j]
                                _results[_j] = _harvest(_nom_high * _f, _nom_low * _f, _want_c)
                            return _results[_j]

                        _n0 = _run_rung(_i0)[3]
                        if _n0 != target_count:
                            _step = 1 if _n0 > target_count else -1   # up = stricter = fewer tracks
                            _j = _i0
                            while 0 <= _j + _step < len(_ladder):
                                _j += _step
                                _n = _run_rung(_j)[3]
                                if (_step == 1 and _n <= target_count) or (_step == -1 and _n >= target_count):
                                    break
                        # Pick: min |n - N|; ties -> surplus (n >= N) first, then
                        # smaller n, then the rung closest to nominal. Never pick
                        # an EMPTY rung while a non-empty one exists (a zero-track
                        # harvest is label starvation, not a closer count).
                        _pool_keys = [_k for _k in _results if _results[_k][3] > 0] or list(_results.keys())
                        _best = min(_pool_keys,
                                    key=lambda _k: (abs(_results[_k][3] - target_count),
                                                    0 if _results[_k][3] >= target_count else 1,
                                                    _results[_k][3],
                                                    abs(math.log(_ladder[_k]))))
                        tracker, track_detections, untracked_detections, n_tracks, candidate_tracks, stitch_stats, n_before = _results[_best]
                        harvest_gates = (_nom_high * _ladder[_best], _nom_low * _ladder[_best])
                        if is_main_process and (epoch == 1 or clip_idx == 0):
                            _tried = ", ".join(f"x{_ladder[_k]:g}:{_results[_k][3]}" for _k in sorted(_results))
                            print(f"    [count-gates] {clip_dir.name} win{win_idx}: target={target_count} "
                                  f"-> factor x{_ladder[_best]:g} (high={harvest_gates[0]:.4g}, "
                                  f"low={harvest_gates[1]:.4g}), n_tracks={n_tracks}; tried {_tried}")
                    else:
                        tracker, track_detections, untracked_detections, n_tracks, candidate_tracks, stitch_stats, n_before = \
                            _harvest(_nom_high, _nom_low, _want_c)
                        if args.count_calibrated_gates and is_main_process and (epoch == 1 or clip_idx == 0):
                            print(f"    [count-gates] {clip_dir.name} win{win_idx}: target={target_count} "
                                  f"<= 0, nominal gates kept, n_tracks={n_tracks}")

                    if (stitch_stats is not None and stitch_stats["n_merges"] > 0
                            and clip_idx < 3 and is_main_process):
                        print(f"  [stitch] {clip_dir.name}: {stitch_stats['n_tracklets_before']} tracklets "
                              f"-> {stitch_stats['n_tracks_after']} tracks ({stitch_stats['n_merges']} merges)")
                    if clip_idx == 0 and is_main_process and n_before != len(track_detections):
                        print(f"    [Pseudo-Filter] {clip_dir.name}: kept "
                              f"{len(track_detections)}/{n_before} tracks "
                              f"(min_len={args.pseudo_min_track_length}, "
                              f"min_conf={args.pseudo_min_track_conf:.2f})")
                    if _want_c and clip_idx == 0 and is_main_process:
                        print(f"    [count-promote] {clip_dir.name}: {len(candidate_tracks)} promotion "
                              f"candidates captured (sub-tier tracks)")

                    if freeze_active:
                        frozen_pseudo_cache[pseudo_key] = {
                            'track_detections': track_detections,
                            'untracked_detections': untracked_detections,
                            'n_tracks': n_tracks,
                            'candidate_tracks': candidate_tracks,
                            'harvest_gates': harvest_gates,
                        }
                        if clip_idx == 0 and is_main_process:
                            print(f"    [Freeze-Pseudo] Cached pseudo-labels for "
                                  f"{clip_dir.name} ({n_tracks} tracks); will reuse on later epochs")

                # --count-target-source harvest: the SELF-count. Pin the first
                # harvest's track count for this window and reuse it on every
                # later epoch (so under the EMA policy it anchors the top-K and
                # the loss against label drift). --count-noise-* composes on top.
                if args.count_target_source == "harvest":
                    if pseudo_key not in count_target_cache:
                        count_target_cache[pseudo_key] = int(n_tracks)
                    target_count = count_target_cache[pseudo_key]
                    if args.count_noise_sigma > 0 or args.count_noise_mode in ("bucket", "zero"):
                        _clean_pin = target_count
                        target_count = apply_count_noise(
                            target_count, clip_dir.name,
                            noise_sigma=args.count_noise_sigma,
                            noise_mode=args.count_noise_mode,
                            noise_seed=args.count_noise_seed,
                            bucket_width=args.count_bucket_width,
                            noise_frac=args.count_noise_frac,
                        )
                        if epoch == 1 and is_main_process:
                            # Same field layout as the GT-side line (the sbatch
                            # post-flight parses fields 4 and 6).
                            print(f"[count-noise] {clip_dir.name} win{win_idx}: "
                                  f"{_clean_pin} -> {target_count} (mode={args.count_noise_mode}, "
                                  f"sigma={args.count_noise_sigma}, seed={args.count_noise_seed})")
                    if epoch == 1 and is_main_process:
                        print(f"[count-source] {clip_dir.name} win{win_idx}: gt={gt_count_true} "
                              f"-> target={target_count} (source=harvest, pinned n_tracks="
                              f"{count_target_cache[pseudo_key]}, this-epoch n_tracks={n_tracks})")

                # --count-target-source teacher_mass: the EMA label teacher's own
                # confidence mass on this window, recomputed every epoch (no pin,
                # nothing persisted). A count-free trust-region: the student's
                # soft-count is pulled toward the slowly-drifting teacher's mass,
                # vetoing both collapse and flood without any count anywhere.
                elif args.count_target_source == "teacher_mass":
                    _tm_mass, _tm_frames = 0.0, 0
                    for _tm_boxes, _tm_scores in pl_detections:
                        if _tm_scores is not None and _tm_scores.numel() > 0:
                            _tm_mass += float(_tm_scores.detach().sum())
                        _tm_frames += 1
                    target_count = _tm_mass / max(_tm_frames, 1)
                    if epoch == 1 and is_main_process and clip_idx < 3:
                        print(f"[count-source] {clip_dir.name} win{win_idx}: gt={gt_count_true} "
                              f"-> target={target_count:.2f} (source=teacher_mass, "
                              f"{_tm_frames} frames)")

                # Lever D: count-consistency clip weighting (label-level use of the
                # count): windows whose harvest cardinality disagrees with the count
                # target get down-weighted — every loss backward below is scaled.
                clip_consistency_w = 1.0
                if args.count_consistency_tau > 0:
                    clip_consistency_w = 1.0 / (1.0 + abs(float(n_tracks) - float(target_count))
                                                / float(args.count_consistency_tau))
                    epoch_losses['consistency_w'] += clip_consistency_w

                # --freeze-self-train-labels: persist the tracker-free boxes in
                # the same cache entry (CPU tensors so the checkpoint's copy of
                # frozen_pseudo_cache stays device-free). Written only on the
                # harvest epoch; on cache hits the prep block above already
                # restored them and this is a no-op.
                if (_st_freeze_active and selftrain_pseudo_boxes is not None
                        and 'selftrain_pseudo_boxes' not in frozen_pseudo_cache.setdefault(pseudo_key, {})):
                    frozen_pseudo_cache[pseudo_key]['selftrain_pseudo_boxes'] = [
                        b.detach().cpu() for b in selftrain_pseudo_boxes
                    ]
                    if clip_idx == 0 and is_main_process:
                        _n_st = sum(int(b.shape[0]) for b in selftrain_pseudo_boxes)
                        print(f"    [Freeze-SelfTrain] Cached {_n_st} self-training boxes over "
                              f"{len(selftrain_pseudo_boxes)} frames for {clip_dir.name}; "
                              f"will reuse on later epochs")

                # =================================================
                # Teacher trajectory proposals (if enabled)
                # =================================================
                # Always defined: the per-frame loss site below reads both
                # unconditionally, for every model type.
                trajectory_proposals = {}
                traj_proposal_active = (
                    args.trajectory_proposal_weight > 0
                    and args.model_type == "sam3"
                    and teacher_sam3_detector is not None
                    and epoch > args.trajectory_warmup_epochs
                    and n_tracks < target_count  # count-gating: only when undercounting
                )
                if traj_proposal_active:
                    with torch.no_grad(), inf_amp_ctx:
                        ema_teacher.teacher.eval()
                        teacher_detections = teacher_sam3_detector.inference(
                            frames,
                            text_prompt=args.text_prompt,
                            conf_threshold=current_tracker_params['low_thresh'],
                        )

                    teacher_tracker = TrackManager(
                        iou_threshold=current_tracker_params['iou_threshold'],
                        max_age=current_tracker_params['max_age'],
                        min_hits=current_tracker_params['min_hits'],
                        frame_width=args.image_size,
                        frame_height=args.image_size,
                        high_thresh=current_tracker_params['high_thresh'],
                        low_thresh=current_tracker_params['low_thresh'],
                        angle_gate_threshold=current_tracker_params['angle_gate_threshold'],
                        tracker_type=tracker_type,
                        record_gap_rehits=args.harvest_record_gap_rehits,
                    )

                    for frame_idx in range(T):
                        t_boxes_cxcywh, t_scores_t = teacher_detections[frame_idx]
                        if t_boxes_cxcywh.numel() > 0:
                            t_boxes_xyxy = box_cxcywh_to_xyxy(t_boxes_cxcywh).cpu().numpy()
                            t_boxes_xyxy[:, [0, 2]] *= args.image_size
                            t_boxes_xyxy[:, [1, 3]] *= args.image_size
                            t_scores = t_scores_t.cpu().numpy()
                            teacher_tracker.update(t_boxes_xyxy, t_scores, frame_idx)
                        else:
                            teacher_tracker.update(np.empty((0, 4)), np.empty((0,)), frame_idx)

                    teacher_tracker.finalize()
                    trajectory_proposals = teacher_tracker.get_trajectory_proposals(
                        min_track_hits=args.trajectory_min_track_hits,
                        max_extrapolation_gap=args.trajectory_max_extrap_gap,
                        interp_confidence=args.trajectory_interp_target,
                        extrap_confidence=args.trajectory_extrap_target,
                        extrap_decay=args.trajectory_extrap_decay,
                    )

                    if clip_idx == 0 and is_main_process:
                        n_teacher_tracks = len(teacher_tracker.get_track_consistent_detections())
                        n_proposals = sum(len(v) for v in trajectory_proposals.values())
                        print(f"    [Trajectory Proposals] Teacher tracks: {n_teacher_tracks}, "
                              f"proposals: {n_proposals} across {len(trajectory_proposals)} frames")

                # Option 1: Count-Guided Pseudo-Label Selection
                # Only use top-K tracks for supervision where K = target_count
                # This aligns pseudo-labels with the GT count signal
                supervised_track_detections = track_detections
                if args.use_gt_supervision:
                    # Replace tracker-derived supervision with ground-truth boxes.
                    # gt.txt frame indices are 0-indexed in the original clip;
                    # local frame_idx = original_idx - actual_offset.
                    # GT boxes are in original-image pixels, so scale to image_size.
                    gt_for_window = load_mot_annotations(gt_path)
                    if original_size is not None and original_size[0] > 0 and original_size[1] > 0:
                        orig_w, orig_h = original_size
                        scale_x = args.image_size / float(orig_w)
                        scale_y = args.image_size / float(orig_h)
                    else:
                        scale_x = scale_y = 1.0
                    gt_supervised: Dict[int, List[Tuple[int, np.ndarray, float]]] = defaultdict(list)
                    for orig_frame_idx, gt_list in gt_for_window.items():
                        adj_frame = orig_frame_idx - actual_offset
                        if adj_frame < 0:
                            continue
                        if args.max_frames is not None and adj_frame >= args.max_frames:
                            continue
                        for box_xyxy, track_id in gt_list:
                            scaled = box_xyxy.copy().astype(np.float32)
                            scaled[0] *= scale_x
                            scaled[1] *= scale_y
                            scaled[2] *= scale_x
                            scaled[3] *= scale_y
                            gt_supervised[int(track_id)].append((int(adj_frame), scaled, 1.0))
                    supervised_track_detections = dict(gt_supervised)
                    if clip_idx == 0:
                        n_gt_tracks = len(supervised_track_detections)
                        n_gt_dets = sum(len(v) for v in supervised_track_detections.values())
                        print(f"    [GT-Supervision] {n_gt_tracks} GT tracks, "
                              f"{n_gt_dets} GT detections used as supervision")
                elif args.count_guided_pseudolabels and target_count > 0 and n_tracks > target_count:
                    # Sort tracks by average confidence (most confident first)
                    track_avg_confs = []
                    for track_id, dets in track_detections.items():
                        avg_conf = np.mean([score for _, _, score in dets])
                        track_avg_confs.append((track_id, avg_conf))
                    track_avg_confs.sort(key=lambda x: x[1], reverse=True)
                    # Keep only top-K tracks
                    top_k_track_ids = set(tid for tid, _ in track_avg_confs[:target_count])
                    supervised_track_detections = {
                        tid: dets for tid, dets in track_detections.items()
                        if tid in top_k_track_ids
                    }
                    if clip_idx == 0:
                        print(f"    [Count-Guided] Using {len(supervised_track_detections)}/{n_tracks} "
                              f"tracks for supervision (target={target_count})")
                elif (args.count_guided_pseudolabels and args.count_guided_promote
                        and target_count > 0 and n_tracks < target_count and candidate_tracks):
                    # Symmetric count-guided selection: the count says objects are
                    # missing, so promote the best sub-tier candidates up to the
                    # deficit. Rank = mean confidence (as the top-K does), then length.
                    _deficit = int(target_count - n_tracks)
                    _ranked = sorted(
                        ((tid, dets) for tid, dets in candidate_tracks.items()
                         if len(dets) >= args.count_guided_promote_min_length),
                        key=lambda kv: (float(np.mean([sc for _, _, sc in kv[1]])), len(kv[1])),
                        reverse=True,
                    )
                    _promoted = dict(_ranked[:_deficit])
                    if _promoted:
                        supervised_track_detections = {**track_detections, **_promoted}
                        # Promoted boxes must not also be untracked-penalty targets.
                        _prom_by_frame: Dict[int, List[np.ndarray]] = defaultdict(list)
                        for _dets in _promoted.values():
                            for _fi, _bx, _ in _dets:
                                _prom_by_frame[int(_fi)].append(np.asarray(_bx))
                        _ud_filtered = {}
                        for _fi, _lst in untracked_detections.items():
                            _pb = _prom_by_frame.get(int(_fi))
                            if not _pb:
                                _ud_filtered[_fi] = _lst
                                continue
                            _ud_filtered[_fi] = [
                                (_bx, _sc) for (_bx, _sc) in _lst
                                if not any(np.allclose(np.asarray(_bx), _q, atol=1e-3) for _q in _pb)
                            ]
                        untracked_detections = _ud_filtered
                    if (epoch == 1 or clip_idx == 0) and is_main_process:
                        print(f"    [count-promote] {clip_dir.name} win{win_idx}: n_tracks={n_tracks} < "
                              f"target={target_count}; promoted {len(_promoted)}/{_deficit} from "
                              f"{len(candidate_tracks)} candidates "
                              f"(lens={[len(d) for d in _promoted.values()]})")

                # Interior-hole ignore (TRACE-U P2): per-frame interpolated boxes
                # for interior gaps of the SUPERVISED tracks (no detection that
                # frame, gap <= max_gap). Recomputed per window from the frozen
                # harvest; feeds the loss's background-ignore mask only.
                interior_ignore_by_frame: Dict[int, List[np.ndarray]] = defaultdict(list)
                if args.interior_hole_ignore:
                    for _tid, _dets in supervised_track_detections.items():
                        _bf = {int(_fi): np.asarray(_bx, dtype=np.float64)
                               for (_fi, _bx, _sc) in _dets}
                        _fids = sorted(_bf.keys())
                        for _a, _b in zip(_fids[:-1], _fids[1:]):
                            _gap = _b - _a
                            if _gap <= 1 or _gap > args.interior_hole_max_gap:
                                continue
                            _box_a, _box_b = _bf[_a], _bf[_b]
                            for _f in range(_a + 1, _b):
                                _alpha = (_f - _a) / _gap
                                interior_ignore_by_frame[_f].append(
                                    _box_a * (1 - _alpha) + _box_b * _alpha)
                    if (epoch == 1 or clip_idx == 0) and is_main_process:
                        _nh = sum(len(v) for v in interior_ignore_by_frame.values())
                        print(f"    [interior-hole-ignore] {clip_dir.name} win{win_idx}: "
                              f"{_nh} interpolated boxes over {len(interior_ignore_by_frame)} gap frames")

                # Debug output for first clip of each epoch
                if clip_idx == 0:
                    total_dets = sum(len(d[0]) for d in detections)
                    avg_score = 0.0
                    n_scores = 0
                    for boxes, scores in detections:
                        if scores.numel() > 0:
                            avg_score += scores.sum().item()
                            n_scores += scores.numel()
                    if n_scores > 0:
                        avg_score /= n_scores
                    print(f"\n  [Debug] Clip {clip_dir.name}:")
                    print(f"    Frames: {T}, Total detections: {total_dets}, Avg score: {avg_score:.3f}")
                    print(f"    Tracks formed: {n_tracks}, GT count: {target_count}")
                    if n_tracks == 0 and total_dets > 0:
                        print(f"    (No tracks despite {total_dets} detections - may need lower min_hits)")

                epoch_tracks += n_tracks
                epoch_gt += target_count

                # Count tracked vs untracked detections
                clip_tracked_dets = sum(len(dets) for dets in track_detections.values())
                clip_untracked_dets = sum(len(dets) for dets in untracked_detections.values())
                epoch_tracked_dets += clip_tracked_dets
                epoch_untracked_dets += clip_untracked_dets

                # Compute GT coverage (how many GT tracks have matching predictions)
                gt_annotations = load_mot_annotations(gt_path)
                covered_gt, total_gt = compute_gt_coverage(
                    gt_annotations=gt_annotations,
                    track_detections=track_detections,
                    iou_threshold=0.3,
                    frame_offset=actual_offset,
                    max_frames=args.max_frames,
                    original_size=original_size,
                    image_size=args.image_size,
                )
                epoch_covered_gt += covered_gt
                epoch_total_gt += total_gt
                epoch_clip_gt_stats[clip_dir.name] = (covered_gt, total_gt)

                # Collect diagnostic data (for diagnostic clips only to save time)
                if clip_dir.name in diagnostic_clip_names:
                    # Collect per-frame detection data for FP/TP/FN analysis
                    # Scale GT boxes to image_size coordinates
                    orig_w, orig_h = original_size
                    scale_x = args.image_size / orig_w
                    scale_y = args.image_size / orig_h

                    for frame_idx in range(T):
                        # Get predictions for this frame
                        boxes_cxcywh, scores_t = detections[frame_idx]
                        if boxes_cxcywh.numel() > 0:
                            pred_boxes_xyxy = box_cxcywh_to_xyxy(boxes_cxcywh).cpu().numpy()
                            pred_boxes_xyxy[:, [0, 2]] *= args.image_size
                            pred_boxes_xyxy[:, [1, 3]] *= args.image_size
                            pred_scores = scores_t.cpu().numpy()
                        else:
                            pred_boxes_xyxy = np.empty((0, 4))
                            pred_scores = np.empty((0,))

                        # Get GT boxes for this frame (adjusted for frame_offset)
                        gt_frame_idx = frame_idx + actual_offset
                        gt_boxes_and_ids = gt_annotations.get(gt_frame_idx, [])
                        if gt_boxes_and_ids:
                            gt_boxes_xyxy = np.array([
                                [box[0] * scale_x, box[1] * scale_y,
                                 box[2] * scale_x, box[3] * scale_y]
                                for box, _ in gt_boxes_and_ids
                            ])
                        else:
                            gt_boxes_xyxy = np.empty((0, 4))

                        # Add to diagnostic collector
                        diag_collector.add_frame_detections(
                            pred_boxes=pred_boxes_xyxy,
                            pred_scores=pred_scores,
                            gt_boxes=gt_boxes_xyxy,
                            image_size=args.image_size,
                            frame_idx=frame_idx,
                            clip_name=clip_dir.name,
                            epoch=epoch,
                            iou_threshold=0.3,
                        )

                    # Collect track fragmentation data
                    pred_track_lengths = [len(dets) for dets in track_detections.values()]
                    # Compute GT track lengths within the frame window
                    gt_track_frames = defaultdict(set)
                    for frame_idx, boxes_and_ids in gt_annotations.items():
                        adj_frame = frame_idx - actual_offset
                        if 0 <= adj_frame < (args.max_frames or T):
                            for _, track_id in boxes_and_ids:
                                gt_track_frames[track_id].add(adj_frame)
                    gt_track_lengths = [len(frames) for frames in gt_track_frames.values()]

                    diag_collector.add_track_info(
                        pred_track_lengths=pred_track_lengths,
                        gt_track_lengths=gt_track_lengths,
                        n_pred_tracks=n_tracks,
                        n_gt_tracks=target_count,
                        epoch=epoch,
                        clip_name=clip_dir.name,
                    )

                # =================================================
                # Training (Teacher-Student phase only)
                # =================================================
                if not is_warmup:
                    torch.cuda.empty_cache()

                    clip_dino_loss_scalar = 0.0
                    clip_track_loss_scalar = 0.0
                    clip_count_only_loss_scalar = 0.0
                    clip_selftrain_loss_scalar = 0.0
                    clip_track_confidences = {}
                    clip_had_grad = False
                    pending_dino_debug = None
                    # Per-clip loss component tracking for diagnostics
                    clip_loss_components = defaultdict(float)
                    clip_loss_frame_count = 0

                    batch_size = min(args.batch_size, T)
                    # DINO loss only for SAM3 model type
                    dino_enabled = args.model_type == "sam3" and args.dino_weight > 0 and dino_active
                    amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if args.amp else nullcontext()
                    dino_skipped_batches = 0

                    # Accumulator for clip-level track loss (for stable gradients)
                    clip_track_loss_tensor = None
                    # Parallel accumulator for aux losses (own weights; must not
                    # be scaled by track_weight in the clip-level backward)
                    clip_aux_loss_tensor = None

                    for batch_start in range(0, T, batch_size):
                        batch_end = min(batch_start + batch_size, T)
                        batch_frames = frames[batch_start:batch_end].to(device)
                        B = batch_frames.shape[0]

                        # ===========================================
                        # DINOv2 Loss — backward immediately per batch
                        # so the multi-view graphs don't accumulate.
                        # ===========================================
                        if dino_enabled:
                            batch_motion_masks = motion_masks[batch_start:batch_end].to(device)

                            # Skip DINO on batches with negligible motion
                            if args.dino_motion_threshold > 0:
                                motion_energy = batch_motion_masks.sum() / batch_motion_masks.numel()
                                if motion_energy < args.dino_motion_threshold:
                                    dino_skipped_batches += 1
                                    # fall through to track loss below
                                    batch_motion_masks = None  # signal skip

                            if batch_motion_masks is not None:
                                with torch.no_grad():
                                    student_views, teacher_views, student_mask_views, teacher_mask_views = (
                                        student_augmentation.generate_views(
                                            batch_frames, batch_motion_masks
                                        )
                                    )

                                student_dino_outputs = []
                                for view_idx, student_view in enumerate(student_views):
                                    if args.lora_target == "vision":
                                        student_view = student_view.requires_grad_(True)
                                    s_mask = student_mask_views[view_idx] if view_idx < len(student_mask_views) else None
                                    with amp_ctx:
                                        student_dino_outputs.append(
                                            student_model_unwrapped.forward_dino(
                                                student_view,
                                                motion_mask=s_mask,
                                                lora_delta_only=args.dino_lora_delta_only,
                                                delta_scale=args.dino_delta_scale,
                                            )
                                        )

                                with torch.no_grad(), amp_ctx:
                                    teacher_dino_outputs = [
                                        ema_teacher.teacher.forward_dino(
                                            teacher_view,
                                            motion_mask=teacher_mask_views[t_idx] if t_idx < len(teacher_mask_views) else None,
                                            lora_delta_only=args.dino_lora_delta_only,
                                            delta_scale=args.dino_delta_scale,
                                        )
                                        for t_idx, teacher_view in enumerate(teacher_views)
                                    ]

                                if args.debug_dino_batch_stats and not dino_debug_printed and pending_dino_debug is None:
                                    teacher_ref = teacher_dino_outputs[0]
                                    student_ref = student_dino_outputs[0]
                                    K = int(student_ref.shape[-1])
                                    t_entropy, t_max_prob, t_std = summarize_dino_logits(teacher_ref)
                                    s_entropy, s_max_prob, s_std = summarize_dino_logits(student_ref)

                                    output_l2_dist = torch.norm(student_ref - teacher_ref).item()
                                    output_cos_sim = F.cosine_similarity(
                                        student_ref.view(1, -1), teacher_ref.view(1, -1)
                                    ).item()

                                    input_l2_dist = torch.norm(student_views[0] - teacher_views[0]).item()

                                    same_backbone = (
                                        student_model_unwrapped.vision_backbone is ema_teacher.teacher.vision_backbone
                                    )

                                    # Compute LoRA delta magnitude diagnostics when using delta-only mode
                                    delta_debug = None
                                    if args.dino_lora_delta_only:
                                        with torch.no_grad():
                                            # --- Student delta ---
                                            s_view = student_views[0]
                                            s_mask = student_mask_views[0] if student_mask_views else None
                                            # Get full features (with LoRA)
                                            full_feat = student_model_unwrapped._extract_pooled_features(s_view, s_mask)
                                            # Get frozen features (without LoRA)
                                            with lora_bypass_context():
                                                frozen_feat = student_model_unwrapped._extract_pooled_features(s_view, s_mask)
                                            raw_delta = full_feat - frozen_feat
                                            # Scaled delta (what actually goes to DINO head)
                                            scaled_delta = raw_delta * args.dino_delta_scale

                                            # --- Teacher delta (same input view for comparison) ---
                                            t_view = teacher_views[0]
                                            t_mask = teacher_mask_views[0] if teacher_mask_views else None
                                            # Get full features (with LoRA)
                                            t_full_feat = ema_teacher.teacher._extract_pooled_features(t_view, t_mask)
                                            # Get frozen features (without LoRA)
                                            with lora_bypass_context():
                                                t_frozen_feat = ema_teacher.teacher._extract_pooled_features(t_view, t_mask)
                                            t_raw_delta = t_full_feat - t_frozen_feat
                                            t_scaled_delta = t_raw_delta * args.dino_delta_scale

                                            delta_debug = {
                                                "raw_delta_l2": torch.norm(raw_delta).item(),
                                                "raw_delta_mean": raw_delta.abs().mean().item(),
                                                "raw_delta_max": raw_delta.abs().max().item(),
                                                "full_feat_l2": torch.norm(full_feat).item(),
                                                "frozen_feat_l2": torch.norm(frozen_feat).item(),
                                                "delta_scale": args.dino_delta_scale,
                                                "scaled_delta_l2": torch.norm(scaled_delta).item(),
                                                # Teacher delta info
                                                "t_raw_delta_l2": torch.norm(t_raw_delta).item(),
                                                "t_full_feat_l2": torch.norm(t_full_feat).item(),
                                                "t_frozen_feat_l2": torch.norm(t_frozen_feat).item(),
                                                "t_scaled_delta_l2": torch.norm(t_scaled_delta).item(),
                                            }

                                    pending_dino_debug = {
                                        "K": K,
                                        "teacher": (t_entropy, t_max_prob, t_std),
                                        "student": (s_entropy, s_max_prob, s_std),
                                        "output_l2_dist": output_l2_dist,
                                        "output_cos_sim": output_cos_sim,
                                        "input_l2_dist": input_l2_dist,
                                        "same_backbone": same_backbone,
                                        "delta_debug": delta_debug,
                                    }

                                batch_dino_loss = dino_loss_fn.forward_multiview(
                                    student_outputs=student_dino_outputs,
                                    teacher_outputs=teacher_dino_outputs,
                                )
                                dino_scaled = args.dino_weight * batch_dino_loss * B / T
                                if dino_scaled.requires_grad:
                                    grad_scaler.scale(dino_scaled / args.grad_accum_steps).backward()
                                    clip_had_grad = True
                                clip_dino_loss_scalar += batch_dino_loss.item() * B

                                del student_dino_outputs, teacher_dino_outputs, student_views, teacher_views
                                del student_mask_views, teacher_mask_views

                        # ===========================================
                        # Track-Aware Loss (DIFFERENTIABLE)
                        # Accumulate loss across all batches, then backward
                        # once at the end of the clip for more stable gradients.
                        # ===========================================
                        if args.track_weight > 0:
                            with amp_ctx:
                                if args.model_type == "yolo":
                                    # YOLO forward - returns logits [B, N, 1] and boxes
                                    # [B, N, 4] already in NORMALIZED CXCYWH (the Detect
                                    # head's decode is xywh; forward_train only permutes
                                    # and normalizes). Applying box_xyxy_to_cxcywh here
                                    # again would produce negative widths/heights and
                                    # corrupt matching/bbox/giou supervision.
                                    pred_logits, pred_boxes = yolo_detector.forward_train(batch_frames)
                                    # Ensure logits are [B, N, 1] - handle various YOLO output formats
                                    while pred_logits.dim() > 3:
                                        pred_logits = pred_logits.squeeze(-1)
                                    if pred_logits.dim() == 2:
                                        pred_logits = pred_logits.unsqueeze(-1)
                                elif args.model_type == "deformable_detr":
                                    # Deformable DETR forward - returns logits [B, Q, 1] and boxes [B, Q, 4] cxcywh normalized
                                    pred_logits, pred_boxes = ddetr_detector.forward_train(batch_frames)
                                else:
                                    # SAM3 forward - returns logits [B, N, 1] and boxes [B, N, 4] in cxcywh normalized
                                    pred_logits, pred_boxes = student_model_unwrapped.forward_detection(
                                        batch_frames, args.text_prompt
                                    )

                            batch_track_loss = torch.tensor(0.0, device=DEVICE, requires_grad=True)
                            # Aux losses (per-frame count, trajectory proposal,
                            # FN recovery, query count) carry their OWN weights;
                            # accumulating them into batch_track_loss would
                            # multiply them by track_weight a second time below.
                            # Numerically identical at track_weight=1.0 (all
                            # paper arms) — honest at any other weight.
                            batch_aux_loss = torch.tensor(0.0, device=DEVICE)
                            for i in range(B):
                                frame_idx = batch_start + i

                                frame_track_boxes = []
                                frame_track_ids = []
                                # Use supervised_track_detections (filtered by count) instead of all tracks
                                for track_id, track_dets in supervised_track_detections.items():
                                    for fid, box, score in track_dets:
                                        if fid == frame_idx:
                                            box_cxcywh = box_xyxy_to_cxcywh(
                                                torch.tensor(box, device=DEVICE).unsqueeze(0)
                                            ).squeeze(0)
                                            box_cxcywh[[0, 2]] /= args.image_size
                                            box_cxcywh[[1, 3]] /= args.image_size
                                            frame_track_boxes.append(box_cxcywh)
                                            frame_track_ids.append(track_id)

                                if frame_track_boxes:
                                    pseudo_boxes = torch.stack(frame_track_boxes).to(device)
                                else:
                                    pseudo_boxes = torch.empty(0, 4, device=device)

                                frame_untracked = untracked_detections.get(frame_idx, [])
                                if frame_untracked:
                                    untracked_boxes = []
                                    for box, score in frame_untracked:
                                        box_cxcywh = box_xyxy_to_cxcywh(
                                            torch.tensor(box, device=device).unsqueeze(0)
                                        ).squeeze(0)
                                        box_cxcywh[[0, 2]] /= args.image_size
                                        box_cxcywh[[1, 3]] /= args.image_size
                                        untracked_boxes.append(box_cxcywh)
                                    untracked_boxes_t = torch.stack(untracked_boxes).to(device)
                                else:
                                    untracked_boxes_t = None

                                # Top-K filter: only use roughly as many
                                # differentiable queries as the inference pass
                                # found above the confidence threshold, so
                                # background queries don't dominate the loss.
                                frame_logits_all = pred_logits[i]   # [num_queries, 1]
                                frame_boxes_all = pred_boxes[i]     # [num_queries, 4]
                                frame_probs_all = frame_logits_all.sigmoid().squeeze(-1)

                                # Debug: print shapes on first frame of first clip
                                if frame_idx == 0 and clip_idx == 0:
                                    print(f"    [YOLO Debug] pred_logits.shape={pred_logits.shape}, pred_boxes.shape={pred_boxes.shape}")
                                    print(f"    [YOLO Debug] frame_logits_all.shape={frame_logits_all.shape}, frame_probs_all.shape={frame_probs_all.shape}")

                                # Ensure 1D tensor for topk
                                if frame_probs_all.dim() == 0:
                                    frame_probs_all = frame_probs_all.unsqueeze(0)
                                frame_probs_all = frame_probs_all.flatten()

                                det_boxes_inf, det_scores_inf = detections[frame_idx]
                                n_filtered = max(int(det_scores_inf.numel()), 1)
                                n_preds = frame_probs_all.numel()
                                if n_preds == 0:
                                    # No predictions from model - skip this frame
                                    continue
                                topk_k = min(
                                    max(n_filtered, 10),
                                    args.max_track_queries,
                                    n_preds,
                                )
                                topk_k = max(1, min(topk_k, n_preds))  # Ensure 1 <= k <= n_preds
                                topk_indices = frame_probs_all.topk(topk_k).indices

                                frame_logits = frame_logits_all[topk_indices]
                                frame_boxes = frame_boxes_all[topk_indices]

                                # Compute count error for adaptive background loss
                                # Use actual n_tracks (not filtered) to detect overcounting
                                frame_count_error = max(0, n_tracks - target_count)

                                # Interior-hole ignore boxes for this frame (xyxy px -> norm cxcywh)
                                frame_ignore_t = None
                                if args.interior_hole_ignore:
                                    _ig_list = interior_ignore_by_frame.get(frame_idx, [])
                                    if _ig_list:
                                        _ig = box_xyxy_to_cxcywh(
                                            torch.tensor(np.stack(_ig_list), device=DEVICE, dtype=torch.float32))
                                        _ig[:, [0, 2]] /= args.image_size
                                        _ig[:, [1, 3]] /= args.image_size
                                        frame_ignore_t = _ig

                                loss, loss_dict, matched_confs, matched_pred_mask = compute_track_aware_loss(
                                    frame_logits,
                                    frame_boxes,
                                    pseudo_boxes,
                                    DEVICE,
                                    ignore_boxes=frame_ignore_t,
                                    ignore_iou=args.interior_hole_ignore_iou,
                                    untracked_boxes=untracked_boxes_t,
                                    untracked_penalty_weight=args.untracked_penalty_weight,
                                    background_loss_weight=args.background_loss_weight,
                                    loss_weights={
                                        "loss_ce": args.track_ce_weight,
                                        "loss_bbox": args.track_bbox_weight,
                                        "loss_giou": args.track_giou_weight,
                                    },
                                    drop_loss_prob=current_drop_loss_prob,
                                    count_error=frame_count_error,
                                    adaptive_bg_scale=args.adaptive_bg_scale,
                                    disable_magnitude_rescaling=args.no_bg_untracked_rescaling,
                                    return_matched_mask=True,
                                )

                                # --- Trajectory proposal loss ---
                                if traj_proposal_active and frame_idx in trajectory_proposals:
                                    frame_proposals = trajectory_proposals[frame_idx]
                                    if frame_proposals:
                                        prop_boxes_list = []
                                        prop_confs_list = []
                                        for prop_box_xyxy, prop_conf, _ in frame_proposals:
                                            # Convert xyxy pixel -> normalized cxcywh
                                            x1, y1, x2, y2 = prop_box_xyxy
                                            cx = (x1 + x2) / 2.0 / args.image_size
                                            cy = (y1 + y2) / 2.0 / args.image_size
                                            w = (x2 - x1) / args.image_size
                                            h = (y2 - y1) / args.image_size
                                            prop_boxes_list.append([cx, cy, w, h])
                                            prop_confs_list.append(prop_conf)

                                        prop_boxes_t = torch.tensor(
                                            prop_boxes_list, device=DEVICE, dtype=torch.float32
                                        )
                                        prop_confs_t = torch.tensor(
                                            prop_confs_list, device=DEVICE, dtype=torch.float32
                                        )

                                        traj_loss, traj_components = compute_trajectory_proposal_loss(
                                            frame_logits,
                                            frame_boxes,
                                            prop_boxes_t,
                                            prop_confs_t,
                                            matched_pred_mask,
                                            DEVICE,
                                            loss_weights={
                                                "loss_ce": args.track_ce_weight,
                                                "loss_bbox": args.track_bbox_weight,
                                                "loss_giou": args.track_giou_weight,
                                            },
                                        )

                                        traj_weight = args.trajectory_proposal_weight
                                        batch_aux_loss = batch_aux_loss + traj_loss * traj_weight

                                        epoch_traj_proposal_count += traj_components['n_proposals']
                                        epoch_traj_matched_count += traj_components['n_matched']
                                        epoch_traj_loss_sum += (traj_loss * traj_weight).item()

                                # --- CleanAdapt filtering ---
                                if cleanadapt_filter is not None:
                                    ca_clip = clip_dir.name
                                    ca_loss_val = loss.detach().item()
                                    cleanadapt_filter.record(ca_clip, frame_idx, ca_loss_val)
                                    if args.cleanadapt_mode == "hard":
                                        if not cleanadapt_filter.should_keep(ca_clip, frame_idx):
                                            loss = loss * 0.0
                                    else:
                                        ca_w = cleanadapt_filter.get_frame_weights(
                                            ca_clip, [frame_idx]
                                        )[0]
                                        loss = loss * ca_w

                                batch_track_loss = batch_track_loss + loss

                                # Track loss component breakdown for debugging
                                epoch_track_loss_components['ce'] += loss_dict['ce'].item()
                                epoch_track_loss_components['bbox'] += loss_dict['bbox'].item()
                                epoch_track_loss_components['giou'] += loss_dict['giou'].item()
                                epoch_track_loss_components['background'] += loss_dict['background'].item()
                                epoch_track_loss_components['untracked'] += loss_dict['untracked'].item()
                                epoch_track_loss_counts += 1
                                # Drop loss stats
                                epoch_bg_dropped += loss_dict['bg_dropped']
                                epoch_bg_kept += loss_dict['bg_kept']
                                # Adaptive background stats
                                epoch_effective_bg_weights.append(loss_dict['effective_bg_weight'])
                                epoch_count_errors.append(loss_dict['count_error'])
                                # Per-clip loss components for diagnostics
                                clip_loss_components['ce'] += loss_dict['ce'].item()
                                clip_loss_components['background'] += loss_dict['background'].item()
                                clip_loss_frame_count += 1
                                # Track confidences for histogram
                                for _, conf in matched_confs:
                                    epoch_all_confidences.append(conf.item())

                                # Per-frame count loss (differentiable).
                                # Soft count over the SAME top-K queries that
                                # the track loss operates on, so count and track
                                # losses are aligned (not fighting each other).
                                if args.count_loss_weight > 0:
                                    soft_count = None
                                    if args.track_count_method == 'per_frame_track':
                                        # Sum of confidences of detections matched
                                        # to a trajectory in this frame. Gradient
                                        # reaches every box in every frame a track
                                        # visits, not just the per-track argmax.
                                        # Frames with zero matches contribute NO
                                        # count loss — the alternative (summing all
                                        # top-K) creates a one-way ratchet toward
                                        # mode collapse, since target_count (~clip
                                        # count) << sum-of-100-queries-sigmoid and
                                        # the gradient just drives every query down.
                                        if matched_confs:
                                            frame_track_confs = torch.stack(
                                                [conf for _, conf in matched_confs]
                                            )
                                            soft_count = frame_track_confs.sum()
                                    elif (args.track_count_method == 'soft_sum'
                                          or args.count_method_legacy_gradient):
                                        # Generic top-K soft count. The named
                                        # methods (straight_through/temporal_iou/
                                        # cluster) are metric-only in this
                                        # trainer: the SAM3 submission lineage
                                        # gave them NO per-frame count gradient.
                                        # --count-method-legacy-gradient restores
                                        # the YOLO-lineage behavior (generic
                                        # gradient under any method name) for
                                        # reproducing those historical rows.
                                        topk_probs = frame_logits.sigmoid().squeeze(-1)
                                        soft_count = topk_probs.sum()
                                    if soft_count is not None:
                                        if args.count_hinge_floor > 0:
                                            # one-sided anti-collapse anchor:
                                            # no count target consumed
                                            count_loss_frame = F.relu(
                                                args.count_hinge_floor - soft_count
                                            )
                                        else:
                                            target_per_frame = torch.tensor(
                                                float(target_count), device=DEVICE
                                            )
                                            count_loss_frame = F.smooth_l1_loss(
                                                soft_count, target_per_frame
                                            )
                                        batch_aux_loss = (
                                            batch_aux_loss
                                            + current_count_loss_weight * count_loss_frame
                                        )

                                # ===========================================
                                # False Negative Recovery Loss
                                # When undercounting, encourage borderline queries
                                # (ranked just below top-K) to increase confidence.
                                # This provides gradient signal to recover missed
                                # detections that were filtered out.
                                # ===========================================
                                if args.fn_recovery_weight > 0:
                                    # --fn-recovery-trigger: 'window' (default) compares
                                    # target_count against the window's harvest cardinality;
                                    # 'frame' against the pseudo-label boxes actually present in
                                    # this frame, so interior recall holes can fire the trigger.
                                    fn_n_present = (
                                        int(pseudo_boxes.shape[0])
                                        if args.fn_recovery_trigger == "frame" else n_tracks
                                    )
                                    fn_loss, fn_components = compute_fn_recovery_loss(
                                        all_logits=frame_logits_all,
                                        n_tracks=fn_n_present,
                                        target_count=target_count,
                                        topk_used=topk_k,
                                        recovery_margin=args.fn_recovery_margin,
                                        temperature=args.fn_recovery_temperature,
                                    )
                                    batch_aux_loss = (
                                        batch_aux_loss
                                        + args.fn_recovery_weight * fn_loss
                                    )
                                    # Track FN recovery stats
                                    if fn_components['deficit'] > 0:
                                        epoch_fn_recovery_components['deficit'] += fn_components['deficit']
                                        epoch_fn_recovery_components['n_borderline'] += fn_components['n_borderline']
                                        epoch_fn_recovery_components['recovery_loss'] += fn_components['recovery_loss']
                                        epoch_fn_recovery_components['borderline_mean_conf'] += fn_components['borderline_mean_conf']
                                        epoch_fn_recovery_counts += 1

                                # ===========================================
                                # Query-Level Count Loss
                                # Compute count loss over ALL queries (not just
                                # filtered top-K). This allows gradients to flow
                                # to queries below the confidence threshold.
                                # ===========================================
                                if args.query_count_loss_weight > 0:
                                    query_count_loss, query_count_comps = compute_query_level_count_loss(
                                        all_logits=frame_logits_all,
                                        target_count=target_count,
                                        soft_topk=args.query_count_soft_topk,
                                    )
                                    batch_aux_loss = (
                                        batch_aux_loss
                                        + args.query_count_loss_weight * query_count_loss
                                    )
                                    # Track query count stats
                                    epoch_query_count_components['soft_count'] += query_count_comps['soft_count']
                                    epoch_query_count_components['count_error'] += query_count_comps['count_error']
                                    epoch_query_count_components['all_queries_mean_prob'] += query_count_comps['all_queries_mean_prob']

                                # matched_confs rows are (row_idx, conf) where
                                # row_idx indexes THIS FRAME's pseudo_boxes
                                # stack — NOT a tracker ID. Map through
                                # frame_track_ids (built row-aligned above) so
                                # confidences from different tracks don't merge
                                # under one key while real tracks get dropped.
                                for row_idx, conf in matched_confs:
                                    tid = frame_track_ids[row_idx]
                                    clip_track_confidences.setdefault(tid, []).append(conf.detach())

                            clip_track_loss_scalar += batch_track_loss.item() + batch_aux_loss.item()

                            if args.model_type in ("yolo", "deformable_detr"):
                                batch_track_scaled = clip_consistency_w * (
                                    args.track_weight * batch_track_loss + batch_aux_loss) / T
                                if batch_track_scaled.requires_grad:
                                    grad_scaler.scale(batch_track_scaled / args.grad_accum_steps).backward()
                                    clip_had_grad = True
                                del batch_track_loss, batch_aux_loss, batch_track_scaled
                            else:
                                if clip_track_loss_tensor is None:
                                    clip_track_loss_tensor = batch_track_loss
                                else:
                                    clip_track_loss_tensor = clip_track_loss_tensor + batch_track_loss
                                if clip_aux_loss_tensor is None:
                                    clip_aux_loss_tensor = batch_aux_loss
                                else:
                                    clip_aux_loss_tensor = clip_aux_loss_tensor + batch_aux_loss

                            del pred_logits, pred_boxes

                        # ===========================================
                        # Tracker-free detection + count losses.
                        # Share ONE student forward pass between the vanilla
                        # self-training detection loss (Hungarian-matched CE+
                        # bbox+GIoU to per-frame pseudo-boxes, NO tracker) and
                        # the count-only loss (per-frame soft count regressed
                        # to the window/frame target). Both are independent of
                        # --track-weight, so they drive gradients on their own.
                        # ===========================================
                        st_active = args.self_train_weight > 0 and selftrain_pseudo_boxes is not None
                        co_active = args.count_only_loss != "none" and current_count_loss_weight > 0
                        if st_active or co_active:
                            with amp_ctx:
                                if args.model_type == "yolo":
                                    tf_logits, tf_boxes = yolo_detector.forward_train(batch_frames)
                                    while tf_logits.dim() > 3:
                                        tf_logits = tf_logits.squeeze(-1)
                                    if tf_logits.dim() == 2:
                                        tf_logits = tf_logits.unsqueeze(-1)
                                elif args.model_type == "deformable_detr":
                                    tf_logits, tf_boxes = ddetr_detector.forward_train(batch_frames)
                                else:
                                    tf_logits, tf_boxes = student_model_unwrapped.forward_detection(
                                        batch_frames, args.text_prompt
                                    )

                            batch_selftrain_loss = torch.tensor(0.0, device=device)
                            batch_count_only_loss = torch.tensor(0.0, device=device)
                            for i in range(B):
                                frame_idx = batch_start + i

                                if st_active:
                                    pseudo_boxes_st = selftrain_pseudo_boxes[frame_idx]
                                    st_loss, st_dict, _ = compute_track_aware_loss(
                                        pred_logits=tf_logits[i],
                                        pred_boxes=tf_boxes[i],
                                        track_boxes=pseudo_boxes_st,
                                        device=device,
                                        untracked_boxes=None,
                                        untracked_penalty_weight=0.0,
                                        background_loss_weight=args.background_loss_weight,
                                        loss_weights={
                                            "loss_ce": args.track_ce_weight,
                                            "loss_bbox": args.track_bbox_weight,
                                            "loss_giou": args.track_giou_weight,
                                        },
                                        drop_loss_prob=0.0,
                                    )
                                    batch_selftrain_loss = batch_selftrain_loss + st_loss
                                    epoch_selftrain_stats['n_pseudo'] += pseudo_boxes_st.shape[0]
                                    epoch_selftrain_stats['ce'] += st_dict['ce'].item()
                                    epoch_selftrain_stats['n_frames'] += 1

                                if co_active:
                                    if args.count_only_loss == "frame":
                                        frame_target = (
                                            gt_frame_box_counts[frame_idx]
                                            if frame_idx < len(gt_frame_box_counts)
                                            else 0
                                        )
                                    else:  # 'window'
                                        frame_target = target_count

                                    if args.count_only_threshold > 0:
                                        # Threshold-matched form: count only the
                                        # queries/anchors that clear the eval
                                        # operating point, removing the
                                        # sum-of-sigmoids degeneracy where
                                        # confidence spreads across many
                                        # sub-threshold predictions.
                                        co_loss, co_comps = compute_threshold_count_loss(
                                            all_logits=tf_logits[i],
                                            target_count=frame_target,
                                            prob_threshold=args.count_only_threshold,
                                            temperature=args.count_only_temperature,
                                        )
                                        epoch_count_only_stats['hard_count'] += co_comps['hard_count_above_thr']
                                    else:
                                        co_loss, co_comps = compute_query_level_count_loss(
                                            all_logits=tf_logits[i],
                                            target_count=frame_target,
                                            soft_topk=args.count_only_topk,
                                        )
                                    batch_count_only_loss = batch_count_only_loss + co_loss
                                    epoch_count_only_stats['soft_count'] += co_comps['soft_count']
                                    epoch_count_only_stats['target'] += float(frame_target)
                                    epoch_count_only_stats['abs_err'] += co_comps['count_error']
                                    epoch_count_only_stats['n_frames'] += 1

                            scaled_tf_loss = (
                                args.self_train_weight * batch_selftrain_loss
                                + current_count_loss_weight * batch_count_only_loss
                            ) / T
                            if scaled_tf_loss.requires_grad:
                                grad_scaler.scale(scaled_tf_loss / args.grad_accum_steps).backward()
                                clip_had_grad = True
                            clip_selftrain_loss_scalar += batch_selftrain_loss.item()
                            clip_count_only_loss_scalar += batch_count_only_loss.item()
                            del tf_logits, tf_boxes, batch_selftrain_loss, batch_count_only_loss, scaled_tf_loss

                    # --- end of per-batch loop ---

                    # ===========================================
                    # Clip-level backward for track loss
                    # This provides more stable gradients than per-batch backward
                    # ===========================================
                    if args.track_weight > 0 and (
                        clip_track_loss_tensor is not None or clip_aux_loss_tensor is not None
                    ):
                        clip_track_scaled = torch.tensor(0.0, device=DEVICE)
                        if clip_track_loss_tensor is not None:
                            clip_track_scaled = args.track_weight * clip_track_loss_tensor / T
                        if clip_aux_loss_tensor is not None:
                            clip_track_scaled = clip_track_scaled + clip_aux_loss_tensor / T
                        clip_track_scaled = clip_consistency_w * clip_track_scaled
                        if clip_track_scaled.requires_grad:
                            grad_scaler.scale(clip_track_scaled / args.grad_accum_steps).backward()
                            clip_had_grad = True
                        del clip_track_loss_tensor
                        clip_aux_loss_tensor = None

                    # SAM3 memory-tracker adaptation: propagate frozen-label
                    # tracks with the REAL tracker (track_step) and supervise
                    # the propagated masks with the same track's boxes. Only
                    # tracker.* LoRA is in this graph (backbone feats detached
                    # inside the loss), so it composes with the detection loss.
                    if (args.model_type == "sam3"
                            and getattr(args, "adapt_sam3_tracker", False)
                            and args.sam3_tracker_consistency_weight > 0
                            and track_detections):
                        _ranked = sorted(track_detections.items(),
                                         key=lambda kv: (-len(kv[1]),
                                                         -float(np.mean([e[2] for e in kv[1]]))))
                        _mt_losses = []
                        for _tid, _entries in _ranked[: max(1, args.sam3_tracker_tracks_per_clip)]:
                            if len(_entries) < 2:
                                continue
                            _fb = [torch.zeros(0, 4, device=device) for _ in range(T)]
                            _fs = [torch.zeros(0, device=device) for _ in range(T)]
                            for _fid, _box, _score in _entries:
                                if 0 <= int(_fid) < T:
                                    _fb[int(_fid)] = torch.as_tensor(
                                        _box, dtype=torch.float32, device=device).view(1, 4)
                                    # weight 1.0: the frozen track's existence is the
                                    # supervision; raw harvest scores are on the
                                    # detector's own scale (CFC22 ~0.01) and would
                                    # crush the loss by dataset-dependent factors.
                                    _fs[int(_fid)] = torch.ones(1, device=device)
                            _mt_loss, _mt_info = compute_sam3_memory_tracker_consistency_loss(
                                sam3_model, frames, _fb, _fs,
                                text_prompt=args.text_prompt,
                                image_size=args.image_size,
                                max_track_frames=int(args.sam3_tracker_max_frames),
                                min_seed_score=0.0,
                                match_iou_thresh=0.0,
                            )
                            if _mt_loss is not None and _mt_loss.requires_grad:
                                _mt_losses.append(_mt_loss)
                        if _mt_losses:
                            _mt_total = (args.sam3_tracker_consistency_weight
                                         * torch.stack(_mt_losses).mean())
                            grad_scaler.scale(_mt_total / args.grad_accum_steps).backward()
                            clip_had_grad = True
                            epoch_losses['sam3_tracker_consistency'] += float(_mt_total.detach())

                    # SFT proximal regularization (separate backward, no shared graph)
                    clip_proximal_loss_scalar = 0.0
                    effective_prox_weight = 0.0
                    if args.sft_proximal_weight > 0 and sft_ref_params is not None:
                        ts_epoch = epoch - args.warmup_epochs
                        if args.sft_proximal_warmup_epochs > 0 and ts_epoch < args.sft_proximal_warmup_epochs:
                            prox_scale = max(ts_epoch, 0) / args.sft_proximal_warmup_epochs
                        else:
                            prox_scale = 1.0
                        effective_prox_weight = args.sft_proximal_weight * prox_scale
                        if effective_prox_weight > 0:
                            if args.model_type == "sam3":
                                current_params = get_lora_params(sam3_model)
                            elif args.model_type == "deformable_detr":
                                current_params = list(ddetr_model.parameters())
                            else:
                                # Match the snapshot in sft_ref_params, which only
                                # captures the trainable subset (matters when
                                # --yolo-trainable-set != 'full').
                                current_params = [
                                    p for p in yolo_model.model.parameters()
                                    if p.requires_grad
                                ]
                            prox_loss = compute_sft_proximal_loss(current_params, sft_ref_params)
                            clip_proximal_loss_scalar = prox_loss.item()
                            scaled_prox = effective_prox_weight * prox_loss
                            grad_scaler.scale(scaled_prox / args.grad_accum_steps).backward()
                            clip_had_grad = True
                            epoch_losses['proximal'] += clip_proximal_loss_scalar

                    if dino_skipped_batches > 0:
                        total_batches = (T + batch_size - 1) // batch_size
                        print(f"    DINO skipped {dino_skipped_batches}/{total_batches} batches (low motion)")

                    # Count loss metric (logging only — the actual gradient
                    # signal is applied per-frame inside the batch loop above).
                    loss_count_scalar = 0.0
                    count_components = {}  # Initialize to avoid scope issues
                    if args.count_loss_weight > 0:
                        track_count_method = getattr(args, 'track_count_method', 'soft_sum')

                        if track_count_method == 'temporal_iou':
                            loss_count, count_components = compute_temporal_iou_track_count(
                                frame_detections=detections,
                                target_count=target_count,
                                iou_threshold=getattr(args, 'track_count_iou_threshold', 0.3),
                                temperature=getattr(args, 'track_count_temperature', 5.0),
                                min_track_length=getattr(args, 'track_count_min_length', 3),
                            )
                            # Map to standard component names for logging
                            count_components['soft_loss'] = count_components.get('soft_track_count', 0.0)
                            count_components['count_penalty'] = 0.0
                            count_components['direction_loss'] = 0.0
                            count_components['overcounting'] = 0.0
                            count_components['undercounting'] = 0.0
                            count_components['n_tracks'] = n_tracks

                        elif track_count_method == 'cluster':
                            loss_count, count_components = compute_cluster_track_count(
                                frame_detections=detections,
                                target_count=target_count,
                                similarity_threshold=args.track_count_cluster_similarity,
                                temperature=getattr(args, 'track_count_temperature', 5.0),
                            )
                            count_components['soft_loss'] = count_components.get('soft_cluster_count', 0.0)
                            count_components['count_penalty'] = 0.0
                            count_components['direction_loss'] = 0.0
                            count_components['overcounting'] = 0.0
                            count_components['undercounting'] = 0.0
                            count_components['n_tracks'] = n_tracks

                        elif track_count_method == 'straight_through':
                            loss_count, count_components = compute_straight_through_track_count(
                                track_confidences=clip_track_confidences,
                                n_tracks=n_tracks,
                                target_count=target_count,
                                device=DEVICE,
                                confidence_threshold=getattr(args, 'ste_confidence_threshold', 0.5),
                                temperature=getattr(args, 'track_count_temperature', 10.0),
                            )
                            count_components['soft_loss'] = count_components.get('soft_count', 0.0)
                            count_components['count_penalty'] = 0.0
                            count_components['direction_loss'] = 0.0
                            count_components['overcounting'] = 0.0
                            count_components['undercounting'] = 0.0

                        else:  # soft_sum (default) or per_frame_track
                            # Both apply gradient via the per-frame block in the batch
                            # loop above. This call produces clip-level scalars/components
                            # for logging only (clip_track_confidences are detached).
                            loss_count, count_components = compute_clip_count_loss(
                                track_confidences=clip_track_confidences,
                                target_count=target_count,
                                n_tracks=n_tracks,
                                device=DEVICE,
                                count_penalty_weight=args.count_penalty_weight,
                                overcounting_penalty_weight=args.overcounting_penalty_weight,
                                undercounting_penalty_weight=args.undercounting_penalty_weight,
                            )

                        loss_count_scalar = loss_count.item()
                        epoch_losses['count'] += loss_count_scalar
                        # Track count loss components
                        epoch_count_loss_components['soft_loss'] += count_components.get('soft_loss', 0.0)
                        epoch_count_loss_components['count_penalty'] += count_components.get('count_penalty', 0.0)
                        epoch_count_loss_components['direction_loss'] += count_components.get('direction_loss', 0.0)
                        epoch_count_loss_components['overcounting'] += count_components.get('overcounting', 0.0)
                        epoch_count_loss_components['undercounting'] += count_components.get('undercounting', 0.0)
                        epoch_count_loss_counts += 1

                        # SAM3 native-tracker diagnostics
                        if getattr(args, 'tracker_type', 'kalman') == 'sam3' and not is_warmup:
                            # Track soft count and target for this clip
                            epoch_tracker_soft_counts.append(count_components.get('soft_count', 0.0))
                            epoch_tracker_target_counts.append(target_count)
                            epoch_tracker_n_tracks.append(n_tracks)
                            # Total track count (including invalid) from SAM3 tracker
                            if hasattr(tracker, 'get_total_track_count'):
                                epoch_tracker_n_total_tracks.append(tracker.get_total_track_count())

                            # Track confidence statistics from tracked detections
                            if clip_track_confidences:
                                all_confs = []
                                for track_id, confs in clip_track_confidences.items():
                                    for c in confs:
                                        if isinstance(c, torch.Tensor):
                                            all_confs.append(c.item())
                                        else:
                                            all_confs.append(float(c))
                                if all_confs:
                                    epoch_tracker_conf_means.append(np.mean(all_confs))
                                    epoch_tracker_conf_stds.append(np.std(all_confs))

                            # Check if count loss has gradients (requires_grad check)
                            has_grad = loss_count.requires_grad if hasattr(loss_count, 'requires_grad') else False
                            epoch_tracker_has_grad.append(has_grad)

                            # Compute gradient norm from count loss if it has grad
                            if has_grad and loss_count.grad_fn is not None:
                                # Track the gradient that would flow from count loss
                                # We can't call backward on loss_count alone, but we can check if gradients exist
                                epoch_tracker_count_grad_norms.append(loss_count_scalar)  # Use magnitude as proxy

                            # === SAM3 Tracker Learning Diagnostics (no GT needed) ===
                            # Track quality metrics
                            track_quality = compute_track_quality_metrics(tracker)
                            epoch_track_lengths.append(track_quality['avg_track_length'])
                            epoch_fragmentation_rates.append(track_quality['fragmentation_rate'])
                            epoch_n_long_tracks.append(track_quality['n_long_tracks'])

                            # Embedding discriminability
                            emb_disc = compute_embedding_discriminability(tracker)
                            epoch_off_diag_similarities.append(emb_disc['off_diag_similarity'])

                    if clip_had_grad:
                        accum_steps += 1
                        grad_stats = compute_gradient_stats(lora_params)
                        epoch_grad_norms.append(grad_stats["norm"])
                        epoch_grad_abs_means.append(grad_stats["abs_mean"])
                        epoch_grad_abs_maxes.append(grad_stats["abs_max"])

                        # Per-layer LoRA gradient tracking. Dereferences
                        # student_model, which is None for yolo/deformable_detr,
                        # so the model_type term is load-bearing.
                        if args.model_type == "sam3" and getattr(args, 'tracker_type', 'kalman') == 'sam3':
                            per_layer_stats = compute_per_layer_lora_grad_stats(student_model)
                            for layer_name, grad_norm in per_layer_stats.items():
                                epoch_per_layer_grads[layer_name].append(grad_norm)

                    # Optimizer step (with true gradient accumulation).
                    # Gate on clip_had_grad, not accum_steps > 0: a clip that
                    # produced no backward must not re-fire the step (spurious
                    # scaler.step on stale/empty grads plus phantom EMA and
                    # cleanadapt updates every gradient-less clip thereafter).
                    optimizer_step_happened = False
                    if clip_had_grad and accum_steps % args.grad_accum_steps == 0:
                        grad_scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params_list, 1.0)
                        # One-shot liveness check: with --adapt-sam3-tracker the
                        # tracker.* LoRA must actually receive gradient here; a
                        # dead tracker path mimics a successful run.
                        if (getattr(args, "adapt_sam3_tracker", False)
                                and not globals().get("_sam3_trk_grad_reported", False)
                                and args.model_type == "sam3"):
                            _n_live = _n_tot = 0
                            for _nm, _mod in sam3_model.named_modules():
                                if _nm.startswith("tracker") and hasattr(_mod, "lora_A"):
                                    _n_tot += 1
                                    _ga, _gb = _mod.lora_A.grad, _mod.lora_B.grad
                                    if ((_ga is not None and _ga.abs().sum() > 0)
                                            or (_gb is not None and _gb.abs().sum() > 0)):
                                        _n_live += 1
                            print(f"    [SAM3 tracker grad-check] {_n_live}/{_n_tot} tracker.* "
                                  f"LoRA modules with gradient"
                                  + (" => tracker LoRA DEAD" if _n_live == 0 else ""))
                            globals()["_sam3_trk_grad_reported"] = True
                        grad_scaler.step(optimizer)
                        grad_scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        optimizer_step_happened = True
                        if cleanadapt_filter is not None:
                            cleanadapt_filter.step()
                        # EMA mean-teacher update for --self-train-source ema:
                        # move the teacher toward the just-updated student.
                        if selftrain_teacher_model is not None:
                            with torch.no_grad():
                                d = getattr(args, "ema_decay", 0.996)
                                s_params = dict(yolo_model.model.named_parameters())
                                for name, tp in selftrain_teacher_model.named_parameters():
                                    sp = s_params.get(name)
                                    if sp is not None and sp.shape == tp.shape:
                                        tp.mul_(d).add_(sp.detach(), alpha=1.0 - d)
                                s_bufs = dict(yolo_model.model.named_buffers())
                                for name, tb in selftrain_teacher_model.named_buffers():
                                    sb = s_bufs.get(name)
                                    if sb is not None and sb.shape == tb.shape and tb.is_floating_point():
                                        tb.copy_(sb)
                        # Same update for the EMA pseudo-label teacher
                        # (--pseudo-label-source ema).
                        if pl_teacher_model is not None:
                            with torch.no_grad():
                                d = args.pseudo_label_ema_decay
                                if d is None:
                                    d = getattr(args, "ema_decay", 0.996)
                                s_params = dict(pl_student_module.named_parameters())
                                n_matched = n_total = 0
                                for name, tp in pl_teacher_model.named_parameters():
                                    n_total += 1
                                    sp = s_params.get(name)
                                    if sp is not None and sp.shape == tp.shape:
                                        tp.mul_(d).add_(sp.detach(), alpha=1.0 - d)
                                        n_matched += 1
                                if not pl_ema_update_logged and is_main_process:
                                    pl_ema_update_logged = True
                                    print(f"    [PL-EMA] teacher update: {n_matched}/{n_total} "
                                          f"param tensors matched by name, decay={d}")
                                s_bufs = dict(pl_student_module.named_buffers())
                                for name, tb in pl_teacher_model.named_buffers():
                                    sb = s_bufs.get(name)
                                    if sb is not None and sb.shape == tb.shape and tb.is_floating_point():
                                        tb.copy_(sb)

                    if args.debug_dino_batch_stats and not dino_debug_printed and pending_dino_debug is not None:
                        print("    DINO batch diagnostics:")
                        print(f"      K: {pending_dino_debug['K']}")
                        t_entropy, t_max_prob, t_std = pending_dino_debug["teacher"]
                        s_entropy, s_max_prob, s_std = pending_dino_debug["student"]
                        grad_norm = epoch_grad_norms[-1] if epoch_grad_norms else 0.0
                        print(
                            f"      teacher: (entropy={t_entropy:.4f}, max_prob={t_max_prob:.6f}, logits_std={t_std:.6f})"
                        )
                        print(
                            f"      student: (entropy={s_entropy:.4f}, max_prob={s_max_prob:.6f}, logits_std={s_std:.6f})"
                        )
                        print(f"      output L2 dist (s vs t): {pending_dino_debug['output_l2_dist']:.6f}")
                        print(f"      output cosine sim: {pending_dino_debug['output_cos_sim']:.6f}")
                        print(f"      input L2 dist (aug vs clean): {pending_dino_debug['input_l2_dist']:.6f}")
                        print(f"      same backbone object: {pending_dino_debug['same_backbone']} (should be False!)")
                        print(
                            f"      student grad norm: {float(grad_norm):.6f}, optimizer_step: {optimizer_step_happened}"
                        )
                        # Print LoRA delta diagnostics if using delta-only mode
                        if pending_dino_debug.get("delta_debug") is not None:
                            dd = pending_dino_debug["delta_debug"]
                            print(f"      --- LoRA Delta Diagnostics (STUDENT) ---")
                            print(f"      full_feat L2: {dd['full_feat_l2']:.4f}, frozen_feat L2: {dd['frozen_feat_l2']:.4f}")
                            print(f"      raw_delta: L2={dd['raw_delta_l2']:.6f}, mean={dd['raw_delta_mean']:.6f}, max={dd['raw_delta_max']:.6f}")
                            print(f"      delta_scale: {dd['delta_scale']}, scaled_delta L2: {dd['scaled_delta_l2']:.4f}")
                            ratio = dd['raw_delta_l2'] / dd['full_feat_l2'] if dd['full_feat_l2'] > 0 else 0
                            print(f"      delta/full ratio: {ratio:.6f} (LoRA contribution as fraction of full features)")
                            # Teacher delta diagnostics
                            if 't_raw_delta_l2' in dd:
                                print(f"      --- LoRA Delta Diagnostics (TEACHER) ---")
                                print(f"      full_feat L2: {dd['t_full_feat_l2']:.4f}, frozen_feat L2: {dd['t_frozen_feat_l2']:.4f}")
                                print(f"      raw_delta L2: {dd['t_raw_delta_l2']:.6f}, scaled_delta L2: {dd['t_scaled_delta_l2']:.4f}")
                                t_ratio = dd['t_raw_delta_l2'] / dd['t_full_feat_l2'] if dd['t_full_feat_l2'] > 0 else 0
                                print(f"      delta/full ratio: {t_ratio:.6f}")
                                # Compare student vs teacher deltas
                                if dd['raw_delta_l2'] > 0:
                                    s_vs_t_ratio = dd['t_raw_delta_l2'] / dd['raw_delta_l2']
                                    print(f"      teacher/student delta ratio: {s_vs_t_ratio:.4f} (should be ~1.0 if LoRA properly copied)")
                        dino_debug_printed = True

                    # Update EMA teacher after every optimizer step in TS phase (SAM3 only)
                    # Only update on rank 0 to keep teacher synchronized
                    if args.model_type == "sam3" and optimizer_step_happened and is_main_process:
                        debug_ema = args.dino_lora_delta_only and not ema_debug_done
                        # Use unwrapped model for EMA update
                        model_for_ema = student_model.module if world_size > 1 else student_model
                        ema_teacher.update(model_for_ema, debug_first_call=debug_ema)
                        if debug_ema:
                            ema_debug_done = True

                    # Compute total loss scalar for logging
                    clip_dino_contrib = args.dino_weight * clip_dino_loss_scalar / T if dino_enabled else 0
                    clip_track_contrib = args.track_weight * clip_track_loss_scalar / T if args.track_weight > 0 else 0
                    clip_prox_contrib = effective_prox_weight * clip_proximal_loss_scalar if args.sft_proximal_weight > 0 else 0
                    clip_count_only_contrib = current_count_loss_weight * clip_count_only_loss_scalar / T if args.count_only_loss != "none" else 0
                    clip_selftrain_contrib = args.self_train_weight * clip_selftrain_loss_scalar / T if args.self_train_weight > 0 else 0
                    total_loss_scalar = clip_dino_contrib + clip_track_contrib + current_count_loss_weight * loss_count_scalar + clip_prox_contrib + clip_count_only_contrib + clip_selftrain_contrib

                    epoch_losses['total'] += total_loss_scalar
                    epoch_losses['dino'] += clip_dino_loss_scalar / T if dino_enabled else 0
                    epoch_losses['track'] += clip_track_loss_scalar / T if args.track_weight > 0 else 0
                    epoch_losses['count_only'] += clip_count_only_loss_scalar / T if args.count_only_loss != "none" else 0
                    epoch_losses['selftrain'] += clip_selftrain_loss_scalar / T if args.self_train_weight > 0 else 0

                clip_count += 1

                # Track per-clip statistics for diagnostics
                if clip_dir.name in clip_stats:
                    # Count total detections
                    total_dets = sum(len(d[0]) for d in detections)
                    avg_dets_per_frame = total_dets / max(T, 1)

                    # Calculate average confidence
                    all_scores = []
                    for boxes, scores in detections:
                        if scores.numel() > 0:
                            all_scores.extend(scores.cpu().tolist())
                    avg_conf = sum(all_scores) / len(all_scores) if all_scores else 0.0

                    # Store statistics
                    clip_stats[clip_dir.name]['n_detections'].append(avg_dets_per_frame)
                    clip_stats[clip_dir.name]['n_tracks'].append(n_tracks)
                    clip_stats[clip_dir.name]['avg_confidence'].append(avg_conf)
                    if not is_warmup:
                        clip_stats[clip_dir.name]['loss'].append(total_loss_scalar)
                    else:
                        clip_stats[clip_dir.name]['loss'].append(0.0)

                # Update progress bar (only on main process)
                if is_main_process and hasattr(pbar, 'set_postfix'):
                    pbar.set_postfix({
                        'loss': f"{epoch_losses['total']/max(clip_count, 1):.4f}",
                        'tracks': f"{epoch_tracks/max(clip_count, 1):.1f}",
                        'gt': f"{epoch_gt/max(clip_count, 1):.1f}",
                    })

                # Save diagnostics (only on rank 0)
                if is_main_process and clip_dir in diagnostic_clips and epoch % args.diagnostic_epoch_interval == 0:
                    dets_dict = {i: (boxes.cpu(), scores.cpu())
                                 for i, (boxes, scores) in enumerate(detections)}

                    # Save track angles plot
                    try:
                        # Build loss info for diagnostic display
                        diag_loss_info = None
                        if not is_warmup and clip_loss_frame_count > 0:
                            diag_loss_info = {
                                'track_loss': clip_track_loss_scalar / T if T > 0 else 0,
                                'count_loss': loss_count_scalar,
                                'ce': clip_loss_components['ce'] / clip_loss_frame_count,
                                'background': clip_loss_components['background'] / clip_loss_frame_count,
                                'soft_count': count_components.get('soft_count', 0) if args.count_loss_weight > 0 else 0,
                                'target_count': target_count,
                            }

                        # Get supervised track IDs for visualization
                        supervised_ids = set(supervised_track_detections.keys()) if args.count_guided_pseudolabels else None

                        save_track_angles_plot(
                            clip_name=clip_dir.name,
                            epoch=epoch,
                            tracker=tracker,
                            output_dir=output_dir,
                            annotations_root=annotations_root,
                            domain=args.domain,
                            image_size=args.image_size,
                            clip_path=clip_dir,
                            max_frames=args.max_frames,
                            frame_offset=actual_offset,
                            loss_info=diag_loss_info,
                            supervised_track_ids=supervised_ids,
                        )
                    except Exception as e:
                        print(f"    [Warning] Could not save track angles plot: {e}")

            except Exception as e:
                print(f"Error processing {clip_dir.name}: {e}")
                traceback.print_exc()
                continue
            finally:
                # Free GPU memory between clips. Without this a clip that throws
                # after the SAM3 clip-level graph has been accumulated into
                # clip_track_loss_tensor leaks that graph into the next clip and
                # OOMs several clips later with a misleading traceback.
                try:
                    del frames
                except NameError:
                    pass
                try:
                    del detections
                except NameError:
                    pass
                try:
                    del pl_detections
                except NameError:
                    pass
                try:
                    del motion_masks
                except NameError:
                    pass
                try:
                    del tracker
                except NameError:
                    pass
                try:
                    del clip_track_loss_tensor
                except NameError:
                    pass
                try:
                    del clip_aux_loss_tensor
                except NameError:
                    pass
                try:
                    del batch_frames
                except NameError:
                    pass
                try:
                    del selftrain_pseudo_boxes
                except NameError:
                    pass
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Flush leftover gradients for this epoch
        if not is_warmup and accum_steps > 0 and accum_steps % args.grad_accum_steps != 0:
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params_list, 1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if cleanadapt_filter is not None:
                cleanadapt_filter.step()
            # Only update EMA on rank 0 (SAM3 only)
            if args.model_type == "sam3" and is_main_process:
                model_for_ema = student_model.module if world_size > 1 else student_model
                ema_teacher.update(model_for_ema)

        # Update scheduler after warmup
        if not is_warmup:
            ts_epoch_idx = epoch - args.warmup_epochs
            # Step cosine scheduler only after linear LR warmup phase completes.
            if ts_epoch_idx > lr_warmup_epochs:
                scheduler.step()

        # =================================================================
        # Aggregate metrics across all ranks
        # =================================================================
        if world_size > 1:
            # Synchronize all processes before aggregating
            dist.barrier()

            # Aggregate scalar metrics
            metrics_to_reduce = {
                'total_loss': epoch_losses['total'],
                'dino_loss': epoch_losses['dino'],
                'track_loss': epoch_losses['track'],
                'count_loss': epoch_losses['count'],
                'proximal_loss': epoch_losses['proximal'],
                'sam3_tracker_consistency_loss': epoch_losses['sam3_tracker_consistency'],
                'epoch_tracks': epoch_tracks,
                'epoch_gt': epoch_gt,
                'epoch_tracked_dets': epoch_tracked_dets,
                'epoch_untracked_dets': epoch_untracked_dets,
                'epoch_covered_gt': epoch_covered_gt,
                'epoch_total_gt': epoch_total_gt,
                'clip_count': clip_count,
                'epoch_track_loss_counts': epoch_track_loss_counts,
                'epoch_count_loss_counts': epoch_count_loss_counts,
            }

            # Add loss components using FIXED key sets across ranks. These are
            # defaultdicts, so iterating .items() reduces a different number of
            # tensors on ranks whose clips happened not to populate a key —
            # mismatched all_reduce counts hang NCCL rather than erroring.
            track_component_keys = ("ce", "bbox", "giou", "background", "untracked")
            count_component_keys = (
                "soft_loss",
                "count_penalty",
                "direction_loss",
                "overcounting",
                "undercounting",
            )
            for key in track_component_keys:
                metrics_to_reduce[f'track_{key}'] = epoch_track_loss_components.get(key, 0.0)
            for key in count_component_keys:
                metrics_to_reduce[f'count_{key}'] = epoch_count_loss_components.get(key, 0.0)

            # Reduce all metrics
            reduced = reduce_metrics(metrics_to_reduce, world_size, device)

            # Update local variables with reduced values
            epoch_losses['total'] = reduced['total_loss']
            epoch_losses['dino'] = reduced['dino_loss']
            epoch_losses['track'] = reduced['track_loss']
            epoch_losses['count'] = reduced['count_loss']
            epoch_losses['proximal'] = reduced['proximal_loss']
            epoch_losses['sam3_tracker_consistency'] = reduced['sam3_tracker_consistency_loss']
            epoch_tracks = reduced['epoch_tracks']
            epoch_gt = reduced['epoch_gt']
            epoch_tracked_dets = reduced['epoch_tracked_dets']
            epoch_untracked_dets = reduced['epoch_untracked_dets']
            epoch_covered_gt = reduced['epoch_covered_gt']
            epoch_total_gt = reduced['epoch_total_gt']
            clip_count = reduced['clip_count']
            epoch_track_loss_counts = reduced['epoch_track_loss_counts']
            epoch_count_loss_counts = reduced['epoch_count_loss_counts']

            # Write back using the same fixed key sets
            for key in track_component_keys:
                epoch_track_loss_components[key] = reduced[f'track_{key}']
            for key in count_component_keys:
                epoch_count_loss_components[key] = reduced[f'count_{key}']

        # Log epoch results
        avg_loss = epoch_losses['total'] / max(clip_count, 1)
        avg_tracks = epoch_tracks / max(clip_count, 1)
        avg_gt = epoch_gt / max(clip_count, 1)
        avg_tracked_dets = epoch_tracked_dets / max(clip_count, 1)
        avg_untracked_dets = epoch_untracked_dets / max(clip_count, 1)
        # GT coverage: percentage of GT tracks with no matching predictions
        gt_miss_pct = (1 - epoch_covered_gt / max(epoch_total_gt, 1)) * 100

        avg_dino = epoch_losses['dino'] / max(clip_count, 1)
        avg_track = epoch_losses['track'] / max(clip_count, 1)
        avg_count = epoch_losses['count'] / max(clip_count, 1)
        avg_proximal = epoch_losses['proximal'] / max(clip_count, 1)
        # Weighted contributions (what actually drives gradients)
        w_dino = args.dino_weight * avg_dino if dino_active else 0
        w_track = args.track_weight * avg_track
        w_count = current_count_loss_weight * avg_count
        w_proximal = args.sft_proximal_weight * avg_proximal if args.sft_proximal_weight > 0 else 0

        # Only print on main process
        if is_main_process:
            print(f"\nEpoch {epoch} Summary:")
            print(f"  Total Loss: {avg_loss:.4f}")
            print(f"  DINO  : raw={avg_dino:.4f}  weighted={w_dino:.4f}")
            print(f"  Track : raw={avg_track:.4f}  weighted={w_track:.4f}")
            print(f"  Count : raw={avg_count:.4f}  weighted={w_count:.4f}")
            if args.self_train_weight > 0 and epoch_selftrain_stats['n_frames'] > 0:
                st_nf = epoch_selftrain_stats['n_frames']
                st_raw = epoch_losses['selftrain'] / max(clip_count, 1)
                print(f"  Self-Train ({args.self_train_source}, no tracker): raw={st_raw:.4f}  "
                      f"weighted={args.self_train_weight * st_raw:.4f} | "
                      f"pseudo-labels/frame={epoch_selftrain_stats['n_pseudo'] / st_nf:.2f} | "
                      f"CE={epoch_selftrain_stats['ce'] / st_nf:.4f}")
            if args.count_only_loss != "none" and epoch_count_only_stats['n_frames'] > 0:
                co_nf = epoch_count_only_stats['n_frames']
                co_raw = epoch_losses['count_only'] / max(clip_count, 1)
                # With --count-only-threshold the loss counts queries AT the eval
                # operating point, so the supra-threshold count is the number that
                # matters — soft_count alone cannot distinguish "queries crossed the
                # threshold" from "a sub-threshold tail still sums to the target".
                if args.count_only_threshold > 0:
                    mode_tag = f"{args.count_only_loss}, thr-matched@{args.count_only_threshold:.2f}"
                    extra = f" | avg #>thr={epoch_count_only_stats['hard_count'] / co_nf:.2f}"
                else:
                    mode_tag = args.count_only_loss
                    extra = ""
                print(f"  Count-Only ({mode_tag}): raw={co_raw:.4f}  "
                      f"weighted={current_count_loss_weight * co_raw:.4f} | "
                      f"avg soft_count={epoch_count_only_stats['soft_count'] / co_nf:.2f} | "
                      f"avg target={epoch_count_only_stats['target'] / co_nf:.2f} | "
                      f"avg |err|={epoch_count_only_stats['abs_err'] / co_nf:.2f}{extra}")
            if args.sft_proximal_weight > 0:
                print(f"  SFT Proximal: raw={avg_proximal:.6f}  weighted={w_proximal:.6f}")
            print(f"  Avg Tracks: {avg_tracks:.1f}, Avg GT: {avg_gt:.1f}")
            print(f"  Avg Detections: {avg_tracked_dets:.1f} tracked, {avg_untracked_dets:.1f} untracked")
            print(f"  GT Miss Rate: {gt_miss_pct:.1f}% ({int(epoch_total_gt - epoch_covered_gt)}/{int(epoch_total_gt)} GT tracks unmatched)")

            # Print track loss component breakdown for debugging
            if epoch_track_loss_counts > 0:
                n_frames = epoch_track_loss_counts
                ce_avg = epoch_track_loss_components['ce'] / n_frames
                bg_avg = epoch_track_loss_components['background'] / n_frames
                conf_avg = np.mean(epoch_all_confidences) if epoch_all_confidences else 0
                high_conf_pct = (sum(1 for c in epoch_all_confidences if c > 0.5) / len(epoch_all_confidences) * 100) if epoch_all_confidences else 0
                print(f"  Track Loss Components: CE={ce_avg:.4f} Background={bg_avg:.4f} (CE/BG ratio: {ce_avg/max(bg_avg,1e-6):.2f}x)")
                print(f"  Matched Confidence: avg={conf_avg:.3f}, high(>0.5)={high_conf_pct:.1f}%")

            # Print count loss component breakdown for debugging
            if epoch_count_loss_counts > 0:
                n_clips = epoch_count_loss_counts
                soft_avg = epoch_count_loss_components['soft_loss'] / n_clips
                penalty_avg = epoch_count_loss_components['count_penalty'] / n_clips
                over_avg = epoch_count_loss_components['overcounting'] / n_clips
                under_avg = epoch_count_loss_components['undercounting'] / n_clips
                print(f"  Count Loss Components: Soft={soft_avg:.4f} Penalty={penalty_avg:.4f} Over={over_avg:.4f} Under={under_avg:.4f}")

            # Print FN recovery component breakdown
            if epoch_fn_recovery_counts > 0 and args.fn_recovery_weight > 0:
                n_fn = epoch_fn_recovery_counts
                deficit_avg = epoch_fn_recovery_components['deficit'] / n_fn
                n_border_avg = epoch_fn_recovery_components['n_borderline'] / n_fn
                recovery_avg = epoch_fn_recovery_components['recovery_loss'] / n_fn
                border_conf_avg = epoch_fn_recovery_components['borderline_mean_conf'] / n_fn
                fn_fire_rate = 100.0 * n_fn / max(epoch_track_loss_counts, 1)
                print(f"  FN Recovery [{args.fn_recovery_trigger}]: {n_fn} frames undercounting "
                      f"({fn_fire_rate:.1f}% of {epoch_track_loss_counts} supervised frames) | "
                      f"deficit={deficit_avg:.1f} | "
                      f"borderline_queries={n_border_avg:.1f} | borderline_conf={border_conf_avg:.3f} | "
                      f"loss={recovery_avg:.4f}")

            # Print query-level count loss stats
            if args.query_count_loss_weight > 0 and epoch_track_loss_counts > 0:
                n_frames = epoch_track_loss_counts
                query_soft_avg = epoch_query_count_components['soft_count'] / n_frames
                query_err_avg = epoch_query_count_components['count_error'] / n_frames
                query_prob_avg = epoch_query_count_components['all_queries_mean_prob'] / n_frames
                print(f"  Query-Level Count: soft_count={query_soft_avg:.2f} | err={query_err_avg:.2f} | "
                      f"mean_prob={query_prob_avg:.4f}")

            # Print trajectory proposal stats
            if args.trajectory_proposal_weight > 0 and epoch_traj_proposal_count > 0:
                match_rate = epoch_traj_matched_count / max(epoch_traj_proposal_count, 1) * 100
                print(f"  Trajectory Proposals: {epoch_traj_proposal_count} proposals, "
                      f"{epoch_traj_matched_count} matched ({match_rate:.1f}%), "
                      f"loss={epoch_traj_loss_sum:.4f}")
            elif args.trajectory_proposal_weight > 0:
                if epoch <= args.trajectory_warmup_epochs:
                    print(f"  Trajectory Proposals: warming up (epoch {epoch}/{args.trajectory_warmup_epochs})")
                else:
                    print(f"  Trajectory Proposals: 0 proposals (count-gating: n_tracks >= target_count)")

            # Print CleanAdapt filtering stats
            if cleanadapt_filter is not None:
                ca_stats = cleanadapt_filter.stats
                print(f"  CleanAdapt: keep_ratio={ca_stats['keep_ratio']:.3f} | "
                      f"threshold={ca_stats['threshold']:.4f} | "
                      f"n_tracked={ca_stats['n_tracked']}")
                if 'loss_mean' in ca_stats:
                    print(f"    loss_mean={ca_stats['loss_mean']:.4f} | "
                          f"loss_median={ca_stats['loss_median']:.4f} | "
                          f"p10={ca_stats['loss_p10']:.4f} | p90={ca_stats['loss_p90']:.4f}")

        # Update history (raw and weighted)
        loss_history['total'].append(avg_loss)
        loss_history['dino'].append(avg_dino)
        loss_history['track'].append(avg_track)
        loss_history['count'].append(avg_count)
        loss_history['dino_w'].append(w_dino)
        loss_history['track_w'].append(w_track)
        loss_history['count_w'].append(w_count)
        loss_history['n_tracks'].append(avg_tracks)
        loss_history['n_gt'].append(avg_gt)
        loss_history['n_tracked_dets'].append(avg_tracked_dets)
        loss_history['n_untracked_dets'].append(avg_untracked_dets)
        loss_history['gt_miss_pct'].append(gt_miss_pct)

        # Track loss component breakdown (averaged per frame)
        n_frames = max(epoch_track_loss_counts, 1)
        loss_history['track_ce'].append(epoch_track_loss_components['ce'] / n_frames)
        loss_history['track_bbox'].append(epoch_track_loss_components['bbox'] / n_frames)
        loss_history['track_giou'].append(epoch_track_loss_components['giou'] / n_frames)
        loss_history['track_background'].append(epoch_track_loss_components['background'] / n_frames)
        loss_history['track_untracked'].append(epoch_track_loss_components['untracked'] / n_frames)
        # Confidence statistics
        if epoch_all_confidences:
            loss_history['avg_matched_conf'].append(np.mean(epoch_all_confidences))
            loss_history['conf_std'].append(np.std(epoch_all_confidences))
            loss_history['high_conf_ratio'].append(
                sum(1 for c in epoch_all_confidences if c > 0.5) / len(epoch_all_confidences)
            )
            # Compute confidence histogram for uncertainty visualization
            hist_counts, hist_bins = np.histogram(epoch_all_confidences, bins=10, range=(0, 1))
            loss_history['conf_histogram'].append((epoch, hist_bins, hist_counts))
            # Add to diagnostic collector for score histogram
            diag_collector.add_epoch_scores(epoch_all_confidences, epoch)
        else:
            loss_history['avg_matched_conf'].append(0.0)
            loss_history['conf_std'].append(0.0)
            loss_history['high_conf_ratio'].append(0.0)

        # Drop loss stats
        loss_history['drop_loss_prob'].append(current_drop_loss_prob)
        total_bg_samples = epoch_bg_dropped + epoch_bg_kept
        loss_history['bg_drop_rate'].append(epoch_bg_dropped / max(total_bg_samples, 1))
        loss_history['bg_kept_count'].append(epoch_bg_kept)
        loss_history['bg_dropped_count'].append(epoch_bg_dropped)

        # Adaptive background loss stats
        if epoch_effective_bg_weights:
            loss_history['avg_effective_bg_weight'].append(np.mean(epoch_effective_bg_weights))
            loss_history['avg_count_error'].append(np.mean(epoch_count_errors))
            loss_history['max_count_error'].append(max(epoch_count_errors))
        else:
            loss_history['avg_effective_bg_weight'].append(args.background_loss_weight)
            loss_history['avg_count_error'].append(0.0)
            loss_history['max_count_error'].append(0)

        # Count loss component breakdown (averaged per clip)
        n_clips_count = max(epoch_count_loss_counts, 1)
        loss_history['count_soft'].append(epoch_count_loss_components['soft_loss'] / n_clips_count)
        loss_history['count_penalty'].append(epoch_count_loss_components['count_penalty'] / n_clips_count)
        loss_history['count_direction'].append(epoch_count_loss_components['direction_loss'] / n_clips_count)
        loss_history['count_overcounting'].append(epoch_count_loss_components['overcounting'] / n_clips_count)
        loss_history['count_undercounting'].append(epoch_count_loss_components['undercounting'] / n_clips_count)

        gradient_history['norm'].append(float(np.mean(epoch_grad_norms)) if epoch_grad_norms else 0.0)
        gradient_history['abs_mean'].append(float(np.mean(epoch_grad_abs_means)) if epoch_grad_abs_means else 0.0)
        gradient_history['abs_max'].append(float(np.mean(epoch_grad_abs_maxes)) if epoch_grad_abs_maxes else 0.0)

        # SAM3 native-tracker history aggregation
        if getattr(args, 'tracker_type', 'kalman') == 'sam3':
            # Aggregate epoch-level SAM3 tracker statistics
            tracker_gradient_history['count_grad_norm'].append(
                float(np.mean(epoch_tracker_count_grad_norms)) if epoch_tracker_count_grad_norms else 0.0
            )
            tracker_gradient_history['avg_soft_count'].append(
                float(np.mean(epoch_tracker_soft_counts)) if epoch_tracker_soft_counts else 0.0
            )
            tracker_gradient_history['avg_target_count'].append(
                float(np.mean(epoch_tracker_target_counts)) if epoch_tracker_target_counts else 0.0
            )
            tracker_gradient_history['avg_track_conf_mean'].append(
                float(np.mean(epoch_tracker_conf_means)) if epoch_tracker_conf_means else 0.0
            )
            tracker_gradient_history['avg_track_conf_std'].append(
                float(np.mean(epoch_tracker_conf_stds)) if epoch_tracker_conf_stds else 0.0
            )
            tracker_gradient_history['avg_n_tracks'].append(
                float(np.mean(epoch_tracker_n_tracks)) if epoch_tracker_n_tracks else 0.0
            )
            tracker_gradient_history['avg_n_total_tracks'].append(
                float(np.mean(epoch_tracker_n_total_tracks)) if epoch_tracker_n_total_tracks else 0.0
            )
            # Convert has_grad booleans to binary list for has_tracker_grad
            tracker_gradient_history['has_tracker_grad'].append(
                np.mean(epoch_tracker_has_grad) > 0.5 if epoch_tracker_has_grad else False
            )

            # === SAM3 Tracker Learning Diagnostics Aggregation ===
            # Track quality metrics
            tracker_learning_history['avg_track_length'].append(
                float(np.mean(epoch_track_lengths)) if epoch_track_lengths else 0.0
            )
            tracker_learning_history['max_track_length'].append(
                float(np.max(epoch_track_lengths)) if epoch_track_lengths else 0.0
            )
            tracker_learning_history['fragmentation_rate'].append(
                float(np.mean(epoch_fragmentation_rates)) if epoch_fragmentation_rates else 1.0
            )
            tracker_learning_history['n_long_tracks'].append(
                float(np.mean(epoch_n_long_tracks)) if epoch_n_long_tracks else 0.0
            )
            tracker_learning_history['n_total_tracks'].append(
                float(np.mean(epoch_tracker_n_total_tracks)) if epoch_tracker_n_total_tracks else 0.0
            )

            # Embedding discriminability
            tracker_learning_history['off_diag_similarity'].append(
                float(np.mean(epoch_off_diag_similarities)) if epoch_off_diag_similarities else 0.0
            )

            # Per-layer LoRA gradients (aggregate mean per layer for this epoch)
            epoch_layer_means = {}
            for layer_name, grad_list in epoch_per_layer_grads.items():
                epoch_layer_means[layer_name] = float(np.mean(grad_list)) if grad_list else 0.0
            tracker_learning_history['per_layer_grads'].append(epoch_layer_means)

            # === Probe-clip consistency check ===
            # Re-track one held-aside clip from scratch at each epoch boundary and
            # compare the resulting track COUNT to the previous epoch. A frozen
            # tracker means any movement here is the detector's doing, which is
            # exactly the signal this diagnostic exists to isolate.
            if probe_clip_dir is not None and is_main_process:
                try:
                    with torch.no_grad():
                        probe_frame_paths = (sorted(probe_clip_dir.glob("*.jpg"))
                                             + sorted(probe_clip_dir.glob("*.png")))
                        probe_frame_paths = probe_frame_paths[:min(50, len(probe_frame_paths))]
                        if probe_frame_paths:
                            probe_tracker = SAM3NativeTrackerAdapter(
                                sam3_model=sam3_model,
                                iou_threshold=current_tracker_params['iou_threshold'],
                                max_age=current_tracker_params['max_age'],
                                min_hits=int(current_tracker_params['min_hits']),
                                frame_width=args.image_size,
                                frame_height=args.image_size,
                                high_thresh=current_tracker_params['high_thresh'],
                                low_thresh=current_tracker_params['low_thresh'],
                            )
                            probe_tracker.reset()
                            for probe_frame_idx, frame_path in enumerate(probe_frame_paths):
                                frame = Image.open(frame_path).convert("RGB")
                                frame_resized = frame.resize(
                                    (args.image_size, args.image_size), Image.BILINEAR)
                                frame_array = np.array(frame_resized).astype(np.float32) / 255.0
                                frame_array = (frame_array - 0.5) / 0.5
                                frame_tensor = torch.from_numpy(frame_array).permute(2, 0, 1).unsqueeze(0).to(device)
                                with torch.amp.autocast('cuda', enabled=args.amp):
                                    # text_prompt MUST be forwarded: SAM3Detector
                                    # defaults to "sonarfish" and a mismatch yields
                                    # zero detections on every other domain.
                                    probe_results = sam3_detector.inference(
                                        frame_tensor,
                                        text_prompt=args.text_prompt,
                                        conf_threshold=current_tracker_params['low_thresh'],
                                    )
                                if probe_results:
                                    p_boxes, p_scores = probe_results[0]
                                    boxes_np = (box_cxcywh_to_xyxy(p_boxes).cpu().numpy() * args.image_size
                                                if p_boxes.numel() > 0 else np.zeros((0, 4)))
                                    scores_np = (p_scores.cpu().numpy() if p_scores.numel() > 0
                                                 else np.zeros(0))
                                else:
                                    boxes_np, scores_np = np.zeros((0, 4)), np.zeros(0)
                                probe_tracker.update(boxes_np, scores_np, probe_frame_idx)

                            current_probe_track_ids = {t.track_id for t in probe_tracker.get_valid_tracks()}
                            if probe_previous_track_ids:
                                prev_count = len(probe_previous_track_ids)
                                curr_count = len(current_probe_track_ids)
                                consistency = 1.0 - abs(prev_count - curr_count) / max(prev_count + curr_count, 1)
                            else:
                                consistency = 1.0  # first epoch, nothing to compare against
                            probe_previous_track_ids = current_probe_track_ids

                            # GT layout here is annotations_root/domain/<clip>/gt.txt.
                            # (B looked for annotations_root/domain/train/<clip>.txt,
                            # which never exists in this repo, so its probe target was
                            # silently always 0.)
                            probe_gt_path = annotations_root / args.domain / probe_clip_dir.name / "gt.txt"
                            probe_target_count = (
                                get_fish_count_from_mot(probe_gt_path) if probe_gt_path.exists() else 0
                            )

                            tracker_learning_history['probe_track_consistency'].append(consistency)
                            tracker_learning_history['probe_n_tracks'].append(len(current_probe_track_ids))
                            tracker_learning_history['probe_target_count'].append(probe_target_count)
                            print(f"  Probe clip: {len(current_probe_track_ids)} tracks, "
                                  f"target={probe_target_count}, consistency={consistency:.2f}")
                except Exception as e:
                    print(f"  Warning: probe clip check failed: {e}")
                    tracker_learning_history['probe_track_consistency'].append(0.0)
                    tracker_learning_history['probe_n_tracks'].append(0)
                    tracker_learning_history['probe_target_count'].append(0)

        # Track LoRA weight dynamics per epoch (SAM3 only)
        if args.model_type == "sam3" and lora_params:
            with torch.no_grad():
                lora_vector = torch.cat([p.detach().flatten().float().cpu() for p in lora_params])
                lora_weight_history['l2_norm'].append(float(torch.norm(lora_vector, p=2).item()))
                lora_weight_history['abs_mean'].append(float(lora_vector.abs().mean().item()))
                lora_weight_history['std'].append(float(lora_vector.std().item()))
                if prev_lora_vector is None:
                    lora_weight_history['delta_l2'].append(0.0)
                else:
                    delta = lora_vector - prev_lora_vector
                    lora_weight_history['delta_l2'].append(float(torch.norm(delta, p=2).item()))
                prev_lora_vector = lora_vector.clone()

        # Save checkpoints (only on rank 0)
        if is_main_process and (epoch % args.save_every == 0 or epoch == args.epochs):
            if args.model_type in ("yolo", "deformable_detr"):
                # --save-ema-weights makes the mean-teacher the checkpoint's
                # PRIMARY weights, so predict.py and every downstream consumer
                # (which read "model_state_dict") evaluate the EMA-updated
                # detector. The student is still written, under
                # "student_state_dict", so --resume-checkpoint can restore the
                # thing the optimizer state actually belongs to. Writing only
                # the teacher would leave the student in no file at all and
                # make every resume silently restart from the teacher.
                student_sd = (yolo_model.model.state_dict() if args.model_type == "yolo"
                              else ddetr_model.state_dict())
                if args.save_ema_weights and pl_teacher_model is not None:
                    model_sd = pl_teacher_model.state_dict()
                    extra_sd = {"student_state_dict": student_sd, "weights_are_ema": True}
                else:
                    model_sd = student_sd
                    extra_sd = {}
                checkpoint = {
                    "epoch": epoch,
                    "model_state_dict": model_sd,
                    **extra_sd,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_loss": best_loss,
                    "loss": avg_loss,
                    "args": vars(args),
                    # Persist the frozen pseudo-labels so --resume-checkpoint
                    # continues with the SAME labels instead of silently
                    # re-harvesting from the partially trained weights.
                    # (DDP caveat: rank 0 saves only its own clip shard.)
                    "frozen_pseudo_cache": (
                        dict(frozen_pseudo_cache) if args.freeze_pseudo_labels else None
                    ),
                    "motion_count_cache": (
                        dict(motion_count_cache) if args.count_target_source == "motion" else None
                    ),
                    "count_target_cache": (
                        dict(count_target_cache) if args.count_target_source == "harvest" else None
                    ),
                    # Teacher states so EMA runs can resume exactly. When
                    # --save-ema-weights, the teacher already IS
                    # model_state_dict (weights_are_ema) — don't duplicate it.
                    "pl_teacher_state_dict": (
                        pl_teacher_model.state_dict()
                        if (pl_teacher_model is not None and not args.save_ema_weights)
                        else None
                    ),
                    "selftrain_teacher_state_dict": (
                        selftrain_teacher_model.state_dict()
                        if (selftrain_teacher_model is not None
                            and args.self_train_source == "ema")
                        else None
                    ),
                }
                checkpoint_path = output_dir / f"checkpoint_epoch_{epoch:03d}.pt"
                torch.save(checkpoint, checkpoint_path)
                print(f"  Saved checkpoint to {checkpoint_path}")
            else:
                # Save LoRA weights (SAM3)
                lora_state_dict = {}
                for name, module in lora_modules.items():
                    lora_state_dict[name] = module.get_lora_state_dict()

                checkpoint = {
                    "epoch": epoch,
                    "lora_state_dict": lora_state_dict,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_loss": best_loss,
                    "loss": avg_loss,
                    "args": vars(args),
                    "frozen_pseudo_cache": (
                        dict(frozen_pseudo_cache) if args.freeze_pseudo_labels else None
                    ),
                    "motion_count_cache": (
                        dict(motion_count_cache) if args.count_target_source == "motion" else None
                    ),
                    "count_target_cache": (
                        dict(count_target_cache) if args.count_target_source == "harvest" else None
                    ),
                }

                torch.save(checkpoint, output_dir / f"checkpoint_epoch_{epoch:03d}.pt")
                print(f"  Saved checkpoint to {output_dir / f'checkpoint_epoch_{epoch:03d}.pt'}")

        # best_loss must update on EVERY rank (avg_loss is already all-reduced
        # and identical everywhere): updating it under the is_main_process gate
        # desynchronizes the divergence-abort test across ranks, and a
        # rank-mismatched break inside a DDP collective hangs the job.
        is_best = avg_loss < best_loss and not is_warmup
        if is_best:
            best_loss = avg_loss

        # Save best model (only on rank 0)
        if is_main_process and is_best:

            if args.model_type in ("yolo", "deformable_detr"):
                # --save-ema-weights makes the mean-teacher the checkpoint's
                # PRIMARY weights, so predict.py and every downstream consumer
                # (which read "model_state_dict") evaluate the EMA-updated
                # detector. The student is still written, under
                # "student_state_dict", so --resume-checkpoint can restore the
                # thing the optimizer state actually belongs to. Writing only
                # the teacher would leave the student in no file at all and
                # make every resume silently restart from the teacher.
                student_sd = (yolo_model.model.state_dict() if args.model_type == "yolo"
                              else ddetr_model.state_dict())
                if args.save_ema_weights and pl_teacher_model is not None:
                    model_sd = pl_teacher_model.state_dict()
                    extra_sd = {"student_state_dict": student_sd, "weights_are_ema": True}
                else:
                    model_sd = student_sd
                    extra_sd = {}
                best_name = "best_yolo.pt" if args.model_type == "yolo" else "best_ddetr.pt"
                checkpoint = {
                    "epoch": epoch,
                    "model_state_dict": model_sd,
                    **extra_sd,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_loss": best_loss,
                    "args": vars(args),
                }
                torch.save(checkpoint, output_dir / best_name)
            else:
                # Save LoRA weights (SAM3)
                lora_state_dict = {}
                for name, module in lora_modules.items():
                    lora_state_dict[name] = module.get_lora_state_dict()

                checkpoint = {
                    "epoch": epoch,
                    "lora_state_dict": lora_state_dict,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_loss": best_loss,
                    "args": vars(args),
                }

                torch.save(checkpoint, output_dir / "best_lora.pt")
            
            # Save config as separate JSON for easy reading
            config_path = output_dir / "best_lora_config.json"
            config_to_save = {
                "epoch": epoch,
                "best_loss": best_loss,
                "args": vars(args),
            }
            with open(config_path, 'w') as f:
                json.dump(config_to_save, f, indent=2, default=str)
            
            print(f"  Saved best model (loss: {best_loss:.4f}) + config")

        # Save diagnostic plots (only on rank 0)
        if is_main_process:
            plot_loss_history(loss_history, output_dir / "loss_history.png", args.warmup_epochs)
            plot_gradient_history(gradient_history, output_dir / "gradient_history.png", args.warmup_epochs)
            if args.model_type == "sam3" and lora_weight_history:
                plot_lora_weight_history(lora_weight_history, output_dir / "lora_weight_history.png", args.warmup_epochs)
            plot_track_loss_breakdown(loss_history, output_dir / "track_loss_breakdown.png")

            # SAM3 native-tracker diagnostics (only populated under --tracker-type sam3)
            if getattr(args, 'tracker_type', 'kalman') == 'sam3':
                if tracker_gradient_history.get('count_grad_norm'):
                    plot_sam3_tracker_gradients(
                        tracker_gradient_history,
                        output_dir / "sam3_tracker_gradients.png",
                        args.warmup_epochs,
                    )
                if tracker_learning_history.get('avg_track_length'):
                    plot_sam3_tracker_learning_diagnostics(
                        tracker_learning_history,
                        output_dir / "sam3_tracker_learning.png",
                        args.warmup_epochs,
                    )
            # Drop loss effects visualization
            if args.drop_loss_prob > 0:
                plot_drop_loss_effects(loss_history, output_dir / "drop_loss_effects.png", args.drop_loss_epochs)

            # Tracker uncertainty visualization
            plot_tracker_uncertainty(
                loss_history,
                output_dir / "tracker_uncertainty.png",
                warmup_epochs=args.warmup_epochs,
            )

            # Per-clip uncertainty visualization. Uses the name-keyed
            # aggregate so single-window and multi-window runs both work
            # (downstream plot expects {clip_name: count}, not tuple keys).
            if clip_stats:
                plot_per_clip_uncertainty(
                    clip_stats,
                    clip_fish_counts_by_name,
                    output_dir / "per_clip_uncertainty.png",
                    epoch=epoch,
                )

            # Save per-clip GT coverage plot
            if epoch_clip_gt_stats:
                plot_per_clip_gt_coverage(
                    epoch_clip_gt_stats,
                    output_dir / "gt_coverage_per_clip.png",
                    epoch=epoch,
                )

            # Save per-clip diagnostic summaries (full-clip GT count via
            # the name-keyed aggregate; tuple-keyed clip_fish_counts holds
            # the per-window targets actually used during training).
            for clip_name, stats in clip_stats.items():
                if stats:  # Only save if we have data
                    target = clip_fish_counts_by_name.get(clip_name, 0)
                    save_clip_summary(clip_name, stats, output_dir, target)

            # Save combined summary
            save_all_clips_summary(clip_stats, clip_fish_counts_by_name, output_dir)

        # Periodic held-out evaluation (YOLO only). Runs predict.py as a
        # subprocess on train and test splits, appending to eval_history.
        ran_eval_this_epoch = False
        if (is_main_process
                and args.eval_every > 0
                and args.model_type == "yolo"
                and epoch % args.eval_every == 0):
            try:
                run_periodic_eval_yolo(
                    args, output_dir, yolo_model, epoch, eval_history,
                    eval_state_dict=(
                        pl_teacher_model.state_dict()
                        if (args.save_ema_weights and pl_teacher_model is not None)
                        else None
                    ),
                )
                ran_eval_this_epoch = True
            except Exception as e:
                print(f"  [periodic-eval] unexpected error at epoch {epoch}: {e}")

        # Best-by-<split>-mAP50 checkpoint + early stopping (YOLO only).
        # `--select-best-on` picks the split: 'test' (legacy) or 'val'
        # (rolling-CV: keeps test truly held-out until the final Stage 2 eval).
        # The chosen split's mAP50 trajectory from eval_history drives both
        # best_<split>_yolo.pt saving and early-stop patience.
        if ran_eval_this_epoch:
            sel_split = args.select_best_on
            sel_map50_history = eval_history.get(f'{sel_split}_mAP50', [])
            # NaN = the selected split's eval failed this epoch: neither update
            # best nor count no-improvement patience on a missing measurement.
            if sel_map50_history and math.isfinite(sel_map50_history[-1]):
                current_sel_map50 = float(sel_map50_history[-1])
                # Initialize tracker state lazily on first eval
                if 'best_sel_map50' not in locals():
                    best_sel_map50 = -1.0
                    no_improve_evals = 0

                if current_sel_map50 > best_sel_map50 + args.early_stop_min_improvement:
                    best_sel_map50 = current_sel_map50
                    no_improve_evals = 0
                    if args.model_type == "yolo":
                        _save_ema = args.save_ema_weights and pl_teacher_model is not None
                        ckpt = {
                            "epoch": epoch,
                            "model_state_dict": (pl_teacher_model.state_dict() if _save_ema
                                                 else yolo_model.model.state_dict()),
                            f"{sel_split}_mAP50": current_sel_map50,
                            "args": vars(args),
                        }
                        if _save_ema:
                            ckpt["student_state_dict"] = yolo_model.model.state_dict()
                            ckpt["weights_are_ema"] = True
                        torch.save(ckpt, output_dir / f"best_{sel_split}_yolo.pt")
                        print(f"  [best-by-{sel_split}] new peak {sel_split}_mAP50={current_sel_map50:.4f} "
                              f"at epoch {epoch} — saved best_{sel_split}_yolo.pt")
                else:
                    no_improve_evals += 1
                    print(f"  [best-by-{sel_split}] no improvement for {no_improve_evals} eval call(s) "
                          f"(current={current_sel_map50:.4f}, peak={best_sel_map50:.4f})")
                    if args.early_stop_patience > 0 and no_improve_evals >= args.early_stop_patience:
                        if is_main_process:
                            print(f"\n!!! Early stop at epoch {epoch}: {sel_split}_mAP50 has not "
                                  f"improved for {no_improve_evals} eval calls. "
                                  f"Peak={best_sel_map50:.4f}, current={current_sel_map50:.4f}.")
                            with (output_dir / "early_stopped.json").open("w") as f:
                                json.dump({
                                    'epoch': epoch,
                                    'select_best_on': sel_split,
                                    f'best_{sel_split}_map50': best_sel_map50,
                                    f'last_{sel_split}_map50': current_sel_map50,
                                    'no_improve_evals': no_improve_evals,
                                    'patience': args.early_stop_patience,
                                }, f, indent=2)
                        break

        # Persist per-epoch loss history as JSON so analysis can run
        # mid-training and survive crashes / early aborts.
        if is_main_process:
            def _to_jsonable(o):
                if isinstance(o, np.ndarray):
                    return o.tolist()
                if hasattr(o, "item"):  # numpy scalars, torch 0-d tensors
                    try:
                        return o.item()
                    except Exception:
                        pass
                return float(o)
            history_payload = {
                'epochs_completed': epoch,
                'loss_history': {k: list(v) for k, v in loss_history.items()},
                'gradient_history': {k: list(v) for k, v in gradient_history.items()},
                'eval_history': {k: list(v) for k, v in eval_history.items()},
            }
            if getattr(args, 'tracker_type', 'kalman') == 'sam3':
                history_payload['tracker_gradient_history'] = {
                    k: list(v) for k, v in tracker_gradient_history.items()
                }
                history_payload['tracker_learning_history'] = {
                    k: list(v) for k, v in tracker_learning_history.items()
                }
            with (output_dir / "loss_history.json").open("w") as f:
                json.dump(history_payload, f, indent=2, default=_to_jsonable)

        # Divergence detection / early abort.
        if args.divergence_abort and not is_warmup:
            diverged = False
            reason = ""
            if math.isnan(avg_loss) or math.isinf(avg_loss):
                diverged = True
                reason = f"avg_loss={avg_loss} is NaN/Inf"
            # Compare on absolute magnitude — losses can be negative when
            # non-trainable terms (e.g., GIoU) are summed into the total,
            # in which case `avg_loss > factor*best_loss` would trip on
            # any negative loss against any negative best.
            elif (
                best_loss < float('inf')
                and abs(best_loss) > 1e-8
                and abs(avg_loss) > args.divergence_factor * abs(best_loss)
            ):
                diverged = True
                reason = (f"|avg_loss|={abs(avg_loss):.4f} > "
                          f"{args.divergence_factor:.1f}x |best| ({abs(best_loss):.4f})")
            if diverged:
                if is_main_process:
                    print(f"\n!!! Divergence detected at epoch {epoch}: {reason}. Aborting.")
                    abort_path = output_dir / "diverged.json"
                    with abort_path.open("w") as f:
                        json.dump({
                            'epoch': epoch,
                            'avg_loss': float(avg_loss),
                            'best_loss': float(best_loss),
                            'divergence_factor': args.divergence_factor,
                            'reason': reason,
                        }, f, indent=2, default=float)
                break

        # Clean up
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save comprehensive diagnostics at the end of training (only on rank 0)
    if is_main_process:
        print("\n=== Saving comprehensive diagnostics ===")
        save_all_diagnostics(diag_collector, output_dir)

        print("\n=== Training complete ===")
        print(f"Best loss: {best_loss:.4f}")
        print(f"Models saved to {output_dir}")
        print(f"Diagnostic plots saved to {output_dir / 'diagnostics'}")

    # Cleanup distributed training
    cleanup_distributed()


if __name__ == "__main__":
    main()