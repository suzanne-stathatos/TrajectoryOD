#!/usr/bin/env python3
"""
Shared evaluation utilities for YOLO and SAM3 checkpoint evaluation.

This module contains common functions for:
- Loading MOT format annotations
- Box format conversions (xywh <-> xyxy)
- IoU computation and box matching
- GIF generation with TP/FP/FN annotations
- Net count error estimation (max and IoU-based tracking)
"""
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import cv2
import imageio
import numpy as np
import torch
import torchmetrics


# -------------------------
# Data Loading Utilities
# -------------------------

def discover_clips(frames_dir: str, annotations_dir: str) -> List[Tuple[str, str]]:
    """
    Discover clip directories and their annotation files.
    
    Args:
        frames_dir: Directory containing frame subdirectories
        annotations_dir: Directory containing annotation subdirectories
    
    Returns:
        List of (clip_path, annotation_path) tuples
    """
    frames_dir = Path(os.path.expanduser(frames_dir))
    annotations_dir = Path(os.path.expanduser(annotations_dir))
    
    clips = []
    for clip_dir in sorted(frames_dir.iterdir()):
        if not clip_dir.is_dir():
            continue
        ann_file = annotations_dir / clip_dir.name / "gt.txt"
        if ann_file.exists():
            clips.append((str(clip_dir), str(ann_file)))
    
    return clips


def load_mot_annotations(annotations_path: str) -> Dict[int, List]:
    """
    Load MOT format annotations.
    
    Args:
        annotations_path: Path to gt.txt file
    
    Returns:
        Dict mapping frame_idx (0-indexed) to list of [x, y, w, h] boxes
    """
    annotations = {}
    with open(annotations_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(',')
            if len(parts) >= 6:
                frame_idx = int(parts[0]) - 1  # Convert to 0-indexed
                x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                if frame_idx not in annotations:
                    annotations[frame_idx] = []
                annotations[frame_idx].append([x, y, w, h])
    return annotations


def get_sorted_frame_files(clip_dir: Path) -> List[Path]:
    """
    Get frame files sorted numerically by frame number.
    
    Args:
        clip_dir: Path to clip directory
    
    Returns:
        List of frame file paths sorted by frame number
    """
    jpg_files = sorted(clip_dir.glob("*.jpg"), key=lambda x: int(x.stem))
    png_files = sorted(clip_dir.glob("*.png"), key=lambda x: int(x.stem))
    return jpg_files + png_files


# -------------------------
# Box Format Utilities
# -------------------------

def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert [x, y, w, h] to [x1, y1, x2, y2]."""
    if len(boxes) == 0:
        return boxes
    result = boxes.copy()
    result[:, 2] = boxes[:, 0] + boxes[:, 2]  # x2 = x + w
    result[:, 3] = boxes[:, 1] + boxes[:, 3]  # y2 = y + h
    return result


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to [x, y, w, h]."""
    if len(boxes) == 0:
        return boxes
    result = boxes.copy()
    result[:, 2] = boxes[:, 2] - boxes[:, 0]  # w = x2 - x1
    result[:, 3] = boxes[:, 3] - boxes[:, 1]  # h = y2 - y1
    return result


def xyxy_to_xywh_torch(boxes: torch.Tensor) -> torch.Tensor:
    """Convert [x1, y1, x2, y2] to [x, y, w, h] for torch tensors."""
    if len(boxes) == 0:
        return boxes
    result = boxes.clone()
    result[:, 2] = boxes[:, 2] - boxes[:, 0]  # w = x2 - x1
    result[:, 3] = boxes[:, 3] - boxes[:, 1]  # h = y2 - y1
    return result


# -------------------------
# IoU and Matching Utilities
# -------------------------

def compute_iou_xywh(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute IoU between two boxes in xywh format."""
    # Convert to xyxy
    x1_1, y1_1 = box1[0], box1[1]
    x2_1, y2_1 = box1[0] + box1[2], box1[1] + box1[3]
    x1_2, y1_2 = box2[0], box2[1]
    x2_2, y2_2 = box2[0] + box2[2], box2[1] + box2[3]
    
    # Intersection
    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)
    
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0
    
    inter_area = (xi2 - xi1) * (yi2 - yi1)
    
    # Union
    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]
    union_area = area1 + area2 - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


def box_iou_batch(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    """
    Compute IoU between two sets of boxes in xyxy format.
    
    Args:
        box1: [N, 4] boxes in xyxy format
        box2: [M, 4] boxes in xyxy format
    
    Returns:
        [N, M] IoU matrix
    """
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    
    lt = torch.max(box1[:, None, :2], box2[None, :, :2])  # [N, M, 2]
    rb = torch.min(box1[:, None, 2:], box2[None, :, 2:])  # [N, M, 2]
    
    wh = (rb - lt).clamp(min=0)  # [N, M, 2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N, M]
    
    union = area1[:, None] + area2[None, :] - inter
    iou = inter / union.clamp(min=1e-8)
    return iou


def match_boxes(
    pred_boxes: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float = 0.5,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Match predictions to GT using greedy IoU matching.
    Boxes are in xywh format.
    
    Args:
        pred_boxes: [N, 4] prediction boxes in xywh format
        gt_boxes: [M, 4] ground truth boxes in xywh format
        iou_threshold: Minimum IoU for a match
    
    Returns:
        tp_pred_indices: indices of predictions that are TPs
        fp_pred_indices: indices of predictions that are FPs
        fn_gt_indices: indices of GT boxes that are FNs
    """
    tp_pred_indices = []
    fp_pred_indices = []
    matched_gt = set()
    
    for pred_idx in range(len(pred_boxes)):
        best_iou = iou_threshold
        best_gt_idx = None
        
        for gt_idx in range(len(gt_boxes)):
            if gt_idx in matched_gt:
                continue
            iou = compute_iou_xywh(pred_boxes[pred_idx], gt_boxes[gt_idx])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        if best_gt_idx is not None:
            tp_pred_indices.append(pred_idx)
            matched_gt.add(best_gt_idx)
        else:
            fp_pred_indices.append(pred_idx)
    
    # FN: GT boxes that were not matched
    fn_gt_indices = [i for i in range(len(gt_boxes)) if i not in matched_gt]
    
    return tp_pred_indices, fp_pred_indices, fn_gt_indices


# -------------------------
# Per-clip mAP Computation
# -------------------------

def compute_voc_ap(recall: np.ndarray, precision: np.ndarray, use_07_metric: bool = False) -> float:
    """
    Compute VOC AP given precision and recall.

    Args:
        recall: Recall values (sorted)
        precision: Precision values (sorted)
        use_07_metric: If True, use VOC 2007 11-point interpolation.
                      If False, use VOC 2010+ all-point interpolation.

    Returns:
        Average Precision (AP)
    """
    if use_07_metric:
        # VOC 2007 metric: 11-point interpolation
        ap = 0.0
        for t in np.arange(0.0, 1.1, 0.1):
            if np.sum(recall >= t) == 0:
                p = 0
            else:
                p = np.max(precision[recall >= t])
            ap += p / 11.0
    else:
        # VOC 2010+ metric: all-point interpolation
        # Add sentinel values at the beginning and end
        mrec = np.concatenate(([0.0], recall, [1.0]))
        mpre = np.concatenate(([0.0], precision, [0.0]))

        # Compute the precision envelope
        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

        # Integrate area under curve
        i = np.where(mrec[1:] != mrec[:-1])[0]
        ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])

    return ap


def compute_voc_map_at_iou(
    pred_boxes_list: List[np.ndarray],
    pred_scores_list: List[np.ndarray],
    gt_boxes_list: List[np.ndarray],
    iou_threshold: float,
) -> float:
    """
    Compute PASCAL VOC mAP at a single IoU threshold for a clip.
    Uses proper precision-recall curve computation.
    Boxes are in xywh format.

    Args:
        pred_boxes_list: List of [N, 4] prediction boxes per frame
        pred_scores_list: List of [N] prediction scores per frame
        gt_boxes_list: List of [M, 4] GT boxes per frame
        iou_threshold: IoU threshold for matching

    Returns:
        mAP value (Average Precision) at the specified IoU threshold
    """
    # Collect all predictions with their frame indices
    all_preds = []
    for frame_idx, (boxes, scores) in enumerate(zip(pred_boxes_list, pred_scores_list)):
        for box, score in zip(boxes, scores):
            all_preds.append({
                'frame_idx': frame_idx,
                'box': box,
                'score': score,
                'matched': False,
            })

    # Collect all GT boxes with their frame indices
    all_gt = []
    gt_matched = []
    for frame_idx, boxes in enumerate(gt_boxes_list):
        for box in boxes:
            all_gt.append({
                'frame_idx': frame_idx,
                'box': box,
            })
            gt_matched.append(False)

    # Sort predictions by confidence (descending)
    all_preds.sort(key=lambda x: x['score'], reverse=True)

    # Match predictions to GT
    tp = np.zeros(len(all_preds))
    fp = np.zeros(len(all_preds))

    for pred_idx, pred in enumerate(all_preds):
        # Find GT boxes in the same frame
        best_iou = 0
        best_gt_idx = -1

        for gt_idx, gt in enumerate(all_gt):
            if gt['frame_idx'] != pred['frame_idx']:
                continue
            if gt_matched[gt_idx]:
                continue

            # Compute IoU
            iou = compute_iou_xywh(pred['box'], gt['box'])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        # Check if match is good enough
        if best_iou >= iou_threshold:
            if not gt_matched[best_gt_idx]:
                tp[pred_idx] = 1
                gt_matched[best_gt_idx] = True
            else:
                fp[pred_idx] = 1
        else:
            fp[pred_idx] = 1

    # Compute precision-recall curve
    cumsum_tp = np.cumsum(tp)
    cumsum_fp = np.cumsum(fp)

    num_gt = len(all_gt)
    if num_gt == 0:
        return 0.0

    recall = cumsum_tp / num_gt
    precision = cumsum_tp / (cumsum_tp + cumsum_fp + 1e-10)

    # Compute AP using VOC 2010+ all-point interpolation
    ap = compute_voc_ap(recall, precision, use_07_metric=False)

    return ap


def compute_map_at_iou(
    pred_boxes_list: List[np.ndarray],
    pred_scores_list: List[np.ndarray],
    gt_boxes_list: List[np.ndarray],
    iou_threshold: float,
) -> float:
    """
    Compute mAP at a single IoU threshold for a clip.
    Boxes are in xywh format.
    
    Args:
        pred_boxes_list: List of [N, 4] prediction boxes per frame
        pred_scores_list: List of [N] prediction scores per frame
        gt_boxes_list: List of [M, 4] GT boxes per frame
        iou_threshold: IoU threshold for this mAP calculation
    
    Returns:
        mAP value at the specified IoU threshold
    """
    metric = torchmetrics.detection.MeanAveragePrecision(
        box_format='xywh',
        iou_thresholds=[iou_threshold],
        rec_thresholds=list(np.linspace(0, 1, 101)),
        max_detection_thresholds=[1, 10, 100],
    )
    
    has_data = False
    for pred_boxes, pred_scores, gt_boxes in zip(pred_boxes_list, pred_scores_list, gt_boxes_list):
        if len(pred_boxes) > 0 and len(gt_boxes) > 0:
            preds_dict = {
                'boxes': torch.tensor(pred_boxes, dtype=torch.float32),
                'scores': torch.tensor(pred_scores, dtype=torch.float32),
                'labels': torch.zeros(len(pred_boxes), dtype=torch.int64),
            }
            target_dict = {
                'boxes': torch.tensor(gt_boxes, dtype=torch.float32),
                'labels': torch.zeros(len(gt_boxes), dtype=torch.int64),
            }
            metric.update([preds_dict], [target_dict])
            has_data = True
    
    if not has_data:
        return 0.0
    
    results = metric.compute()
    # When only one IoU threshold is used, 'map' equals that threshold's AP
    return float(results['map'])


def compute_clip_maps(
    pred_boxes_list: List[np.ndarray],
    pred_scores_list: List[np.ndarray],
    gt_boxes_list: List[np.ndarray],
) -> Dict[str, float]:
    """
    Compute mAP at multiple IoU thresholds (50, 70, 90) for a single clip.
    Uses Pascal VOC mAP calculation (same as eval_yolo_checkpoint.py).

    Args:
        pred_boxes_list: List of prediction boxes per frame (xywh format)
        pred_scores_list: List of prediction scores per frame
        gt_boxes_list: List of GT boxes per frame (xywh format)

    Returns:
        Dict with 'mAP50', 'mAP70', 'mAP90' values
    """
    return {
        'mAP50': compute_voc_map_at_iou(pred_boxes_list, pred_scores_list, gt_boxes_list, 0.5),
        'mAP70': compute_voc_map_at_iou(pred_boxes_list, pred_scores_list, gt_boxes_list, 0.7),
        'mAP90': compute_voc_map_at_iou(pred_boxes_list, pred_scores_list, gt_boxes_list, 0.9),
    }


def compute_clip_tracking_metrics_from_mot(
    pred_boxes_by_frame: Dict[int, List[Tuple[np.ndarray, int]]],
    gt_boxes_by_frame: Dict[int, List[Tuple[np.ndarray, int]]],
    iou_threshold: float = 0.5,
    pred_scores_by_frame: Optional[Dict[int, List[float]]] = None,
) -> Dict[str, float]:
    """
    Compute tracking metrics (mAP50, HOTA, MOTA, IDF1) for a clip.

    This is the CANONICAL implementation used by both eval_mot.py and
    detector_adapt_train.py to ensure identical metrics.

    Args:
        pred_boxes_by_frame: Dict mapping frame_idx -> [(box_xyxy, track_id), ...]
        gt_boxes_by_frame: Dict mapping frame_idx -> [(box_xyxy, track_id), ...]
        iou_threshold: IoU threshold for matching (default: 0.5)
        pred_scores_by_frame: Optional dict mapping frame_idx -> [score, ...]
                             If provided, compute proper mAP@50 using torchmetrics
                             Otherwise use simplified precision-based mAP50

    Returns:
        Dict with mAP50, HOTA, DetA, AssA, MOTA, MOTP, IDSW, IDF1,
        precision, recall, TP, FP, FN, GT values.
        HOTA/MOTA/IDF1 are computed via TrackEval (with simplified fallback).
    """
    try:
        from torchvision.ops import box_iou as torch_box_iou
        TORCH_AVAILABLE = True
    except ImportError:
        TORCH_AVAILABLE = False

    if not gt_boxes_by_frame:
        return {}

    # Collect all TP, FP, FN counts across frames
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_gt = 0

    # Get all frames
    all_frames = sorted(set(list(pred_boxes_by_frame.keys()) + list(gt_boxes_by_frame.keys())))
    n_frames = max(all_frames) + 1 if all_frames else 0

    # Collect per-frame data for TrackEval (HOTA/MOTA/IDF1)
    all_gt_track_ids_raw = set()
    all_pred_track_ids_raw = set()
    per_frame_gt_ids = []       # raw GT track IDs per frame
    per_frame_tracker_ids = []  # raw pred track IDs per frame
    per_frame_similarity = []   # IoU matrices (gt x tracker) per frame

    for frame_idx in range(n_frames):
        gt_boxes_and_ids = gt_boxes_by_frame.get(frame_idx, [])
        pred_boxes_and_ids = pred_boxes_by_frame.get(frame_idx, [])

        if not gt_boxes_and_ids:
            total_fp += len(pred_boxes_and_ids)
            # Still record frame for TrackEval
            per_frame_gt_ids.append([])
            per_frame_tracker_ids.append([tid for _, tid in pred_boxes_and_ids] if pred_boxes_and_ids else [])
            per_frame_similarity.append(np.empty((0, len(pred_boxes_and_ids))))
            for _, tid in (pred_boxes_and_ids or []):
                all_pred_track_ids_raw.add(tid)
            continue

        gt_boxes = np.array([box for box, _ in gt_boxes_and_ids])
        gt_track_ids = [tid for _, tid in gt_boxes_and_ids]
        total_gt += len(gt_boxes)
        for tid in gt_track_ids:
            all_gt_track_ids_raw.add(tid)

        if not pred_boxes_and_ids:
            total_fn += len(gt_boxes)
            per_frame_gt_ids.append(gt_track_ids)
            per_frame_tracker_ids.append([])
            per_frame_similarity.append(np.empty((len(gt_boxes), 0)))
            continue

        pred_boxes = np.array([box for box, _ in pred_boxes_and_ids])
        pred_track_ids = [tid for _, tid in pred_boxes_and_ids]
        for tid in pred_track_ids:
            all_pred_track_ids_raw.add(tid)

        # Compute IoU matrix (pred x gt for greedy matching, transposed for TrackEval)
        if TORCH_AVAILABLE:
            gt_tensor = torch.from_numpy(gt_boxes).float()
            pred_tensor = torch.from_numpy(pred_boxes).float()
            iou_matrix = torch_box_iou(pred_tensor, gt_tensor).numpy()
        else:
            iou_matrix = np.zeros((len(pred_boxes), len(gt_boxes)))
            for i, pred_box in enumerate(pred_boxes):
                for j, gt_box in enumerate(gt_boxes):
                    iou_matrix[i, j] = compute_iou_xyxy(pred_box, gt_box)

        # Store (gt x tracker) IoU for TrackEval
        per_frame_gt_ids.append(gt_track_ids)
        per_frame_tracker_ids.append(pred_track_ids)
        per_frame_similarity.append(iou_matrix.T)

        # Greedy matching for precision/recall/mAP50 TP/FP/FN counting
        matched_gt = set()
        matched_pred = set()
        for pred_idx in range(len(pred_boxes)):
            best_iou = 0
            best_gt_idx = -1
            for gt_idx in range(len(gt_boxes)):
                if gt_idx in matched_gt:
                    continue
                if iou_matrix[pred_idx, gt_idx] > best_iou:
                    best_iou = iou_matrix[pred_idx, gt_idx]
                    best_gt_idx = gt_idx
            if best_iou >= iou_threshold:
                matched_gt.add(best_gt_idx)
                matched_pred.add(pred_idx)
                total_tp += 1
            else:
                total_fp += 1

        total_fn += len(gt_boxes) - len(matched_gt)
        total_fp += len(pred_boxes) - len(matched_pred) - (len(pred_boxes) - len(matched_pred))

    # Compute metrics (EXACT same as original)
    metrics = {}

    # Compute precision/recall
    if total_tp + total_fp > 0:
        precision = total_tp / (total_tp + total_fp)
        recall = total_tp / total_gt if total_gt > 0 else 0
        metrics['precision'] = precision
        metrics['recall'] = recall

    # mAP50: Use proper torchmetrics calculation if scores are provided
    if pred_scores_by_frame is not None:
        # Convert to format expected by compute_map_at_iou
        pred_boxes_list = []
        pred_scores_list = []
        gt_boxes_list = []

        for frame_idx in range(n_frames):
            # Get pred boxes and scores for this frame
            pred_boxes_and_ids = pred_boxes_by_frame.get(frame_idx, [])
            pred_scores = pred_scores_by_frame.get(frame_idx, [])

            if pred_boxes_and_ids:
                pred_boxes_xyxy = np.array([box for box, _ in pred_boxes_and_ids])
                # Convert xyxy to xywh for mAP calculation
                pred_boxes_xywh = np.zeros_like(pred_boxes_xyxy)
                pred_boxes_xywh[:, 0] = pred_boxes_xyxy[:, 0]  # x
                pred_boxes_xywh[:, 1] = pred_boxes_xyxy[:, 1]  # y
                pred_boxes_xywh[:, 2] = pred_boxes_xyxy[:, 2] - pred_boxes_xyxy[:, 0]  # w
                pred_boxes_xywh[:, 3] = pred_boxes_xyxy[:, 3] - pred_boxes_xyxy[:, 1]  # h
                pred_boxes_list.append(pred_boxes_xywh)
                pred_scores_list.append(np.array(pred_scores))
            else:
                pred_boxes_list.append(np.empty((0, 4)))
                pred_scores_list.append(np.empty((0,)))

            # Get GT boxes for this frame
            gt_boxes_and_ids = gt_boxes_by_frame.get(frame_idx, [])
            if gt_boxes_and_ids:
                gt_boxes_xyxy = np.array([box for box, _ in gt_boxes_and_ids])
                # Convert xyxy to xywh
                gt_boxes_xywh = np.zeros_like(gt_boxes_xyxy)
                gt_boxes_xywh[:, 0] = gt_boxes_xyxy[:, 0]  # x
                gt_boxes_xywh[:, 1] = gt_boxes_xyxy[:, 1]  # y
                gt_boxes_xywh[:, 2] = gt_boxes_xyxy[:, 2] - gt_boxes_xyxy[:, 0]  # w
                gt_boxes_xywh[:, 3] = gt_boxes_xyxy[:, 3] - gt_boxes_xyxy[:, 1]  # h
                gt_boxes_list.append(gt_boxes_xywh)
            else:
                gt_boxes_list.append(np.empty((0, 4)))

        # Compute proper mAP@50 using PASCAL VOC metric (precision-recall curve)
        metrics['mAP50'] = compute_voc_map_at_iou(pred_boxes_list, pred_scores_list, gt_boxes_list, iou_threshold)
    else:
        # Fall back to simplified precision-based mAP50
        if total_tp + total_fp > 0:
            metrics['mAP50'] = precision  # Simplified

    # --- TrackEval-based MOTA / IDF1 / HOTA computation ---
    # Uses the TrackEval library (Hungarian matching, proper ID switches, global
    # optimal ID assignment for IDF1, multi-threshold HOTA with correct AssA).
    try:
        import sys as _sys
        _trackeval_path = str(Path(__file__).resolve().parent.parent / 'TrackEval')   # TrackEval/ at the repository root
        if _trackeval_path not in _sys.path:
            _sys.path.insert(0, _trackeval_path)
        from trackeval.metrics.hota import HOTA as _HOTA
        from trackeval.metrics.clear import CLEAR as _CLEAR
        from trackeval.metrics.identity import Identity as _Identity

        # Map arbitrary track IDs to 0-based contiguous indices
        gt_id_map = {tid: idx for idx, tid in enumerate(sorted(all_gt_track_ids_raw))}
        pred_id_map = {tid: idx for idx, tid in enumerate(sorted(all_pred_track_ids_raw))}
        num_gt_ids = len(gt_id_map)
        num_tracker_ids = len(pred_id_map)

        te_gt_ids = []
        te_tracker_ids = []
        te_similarity = []
        num_gt_dets = 0
        num_tracker_dets = 0

        for t in range(n_frames):
            gt_ids_t = np.array([gt_id_map[tid] for tid in per_frame_gt_ids[t]], dtype=np.int64)
            tracker_ids_t = np.array([pred_id_map[tid] for tid in per_frame_tracker_ids[t]], dtype=np.int64)
            te_gt_ids.append(gt_ids_t)
            te_tracker_ids.append(tracker_ids_t)
            te_similarity.append(per_frame_similarity[t])
            num_gt_dets += len(gt_ids_t)
            num_tracker_dets += len(tracker_ids_t)

        trackeval_data = {
            'num_timesteps': n_frames,
            'num_gt_ids': num_gt_ids,
            'num_tracker_ids': num_tracker_ids,
            'num_gt_dets': num_gt_dets,
            'num_tracker_dets': num_tracker_dets,
            'gt_ids': te_gt_ids,
            'tracker_ids': te_tracker_ids,
            'similarity_scores': te_similarity,
        }

        hota_metric = _HOTA()
        clear_metric = _CLEAR(config={'THRESHOLD': iou_threshold, 'PRINT_CONFIG': False})
        identity_metric = _Identity(config={'THRESHOLD': iou_threshold, 'PRINT_CONFIG': False})

        hota_res = hota_metric.eval_sequence(trackeval_data)
        clear_res = clear_metric.eval_sequence(trackeval_data)
        identity_res = identity_metric.eval_sequence(trackeval_data)

        # HOTA averaged across IoU thresholds 0.05-0.95 (standard definition)
        metrics['HOTA'] = float(np.mean(hota_res['HOTA']))
        metrics['DetA'] = float(np.mean(hota_res['DetA']))
        metrics['AssA'] = float(np.mean(hota_res['AssA']))
        metrics['MOTA'] = float(clear_res['MOTA'])
        metrics['MOTP'] = float(clear_res['MOTP'])
        metrics['IDSW'] = int(clear_res['IDSW'])
        metrics['IDF1'] = float(identity_res['IDF1'])

    except Exception as _trackeval_err:
        import warnings
        warnings.warn(f"TrackEval metrics unavailable ({_trackeval_err}), falling back to simplified metrics")
        # ---- Simplified fallback (original implementation) ----
        # MOTA = 1 - (FN + FP + ID_switches) / total_gt  (no ID switch counting)
        if total_gt > 0:
            mota = 1 - (total_fn + total_fp) / total_gt
            metrics['MOTA'] = max(0, mota)
        # IDF1 approximated with TP/FP/FN (not proper IDTP/IDFP/IDFN)
        if total_tp + total_fp + total_fn > 0:
            metrics['IDF1'] = 2 * total_tp / (2 * total_tp + total_fp + total_fn)
        # HOTA with crude AssA approximation
        if total_tp > 0:
            det_a = total_tp / (total_tp + total_fp / 2 + total_fn / 2)
            metrics['HOTA'] = np.sqrt(det_a * 0.5)

    # Add debug counts
    metrics['TP'] = total_tp
    metrics['FP'] = total_fp
    metrics['FN'] = total_fn
    metrics['GT'] = total_gt

    return metrics


def compute_iou_xyxy(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute IoU between two boxes in xyxy format."""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)

    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0

    inter_area = (xi2 - xi1) * (yi2 - yi1)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = area1 + area2 - inter_area

    return inter_area / union_area if union_area > 0 else 0.0


def create_global_metrics() -> Dict[str, torchmetrics.detection.MeanAveragePrecision]:
    """
    Create a dictionary of MeanAveragePrecision metrics for different IoU thresholds.
    
    Returns:
        Dict mapping metric names to MeanAveragePrecision instances
    """
    return {
        'mAP50': torchmetrics.detection.MeanAveragePrecision(
            box_format='xywh',
            iou_thresholds=[0.5],
            rec_thresholds=list(np.linspace(0, 1, 101)),
            max_detection_thresholds=[1, 10, 100],
        ),
        'mAP70': torchmetrics.detection.MeanAveragePrecision(
            box_format='xywh',
            iou_thresholds=[0.7],
            rec_thresholds=list(np.linspace(0, 1, 101)),
            max_detection_thresholds=[1, 10, 100],
        ),
        'mAP90': torchmetrics.detection.MeanAveragePrecision(
            box_format='xywh',
            iou_thresholds=[0.9],
            rec_thresholds=list(np.linspace(0, 1, 101)),
            max_detection_thresholds=[1, 10, 100],
        ),
    }


# -------------------------
# Net Count Error Helpers
# -------------------------

def count_gt_tracks(annotations_path: str) -> int:
    """
    Count unique track IDs from MOT annotation file.
    
    Args:
        annotations_path: Path to gt.txt file
    
    Returns:
        Number of unique track IDs
    """
    track_ids = set()
    with open(annotations_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(',')
            if len(parts) >= 2:
                try:
                    track_ids.add(int(float(parts[1])))  # track_id is column 1 in MOT format
                except (ValueError, IndexError):
                    continue
    return len(track_ids)


def estimate_pred_tracks_max(per_frame_counts: List[int]) -> int:
    """
    Simple estimate: use max detections in any frame.
    
    Args:
        per_frame_counts: List of detection counts per frame
    
    Returns:
        Estimated number of tracks (max count)
    """
    return max(per_frame_counts) if per_frame_counts else 0


def estimate_pred_tracks_iou(
    all_frame_boxes: List[torch.Tensor],  # List of [N, 4] boxes per frame (xyxy format)
    iou_threshold: float = 0.3,
    max_gap: int = 5,  # Max frames a track can be missing
) -> int:
    """
    Track detections across frames using greedy IoU matching.
    
    Args:
        all_frame_boxes: List of [N, 4] boxes per frame in xyxy format
        iou_threshold: IoU threshold for matching detections across frames
        max_gap: Maximum frames a track can be missing before expiring
    
    Returns:
        Estimated number of unique tracks
    """
    if not all_frame_boxes or all(len(b) == 0 for b in all_frame_boxes):
        return 0
    
    # Each track: (last_box, last_frame_idx, track_id)
    active_tracks: List[Tuple[torch.Tensor, int, int]] = []
    next_track_id = 0
    all_track_ids = set()
    
    for frame_idx, boxes in enumerate(all_frame_boxes):
        if boxes is None or len(boxes) == 0:
            continue
        
        boxes = boxes.cpu() if boxes.is_cuda else boxes
        matched_det = set()
        updated_tracks = []
        
        # Filter out expired tracks and try to match active ones
        for last_box, last_frame, track_id in active_tracks:
            if frame_idx - last_frame > max_gap:
                continue  # Track expired, don't carry forward
            
            if len(boxes) == 0:
                updated_tracks.append((last_box, last_frame, track_id))
                continue
            
            # Find best matching detection
            ious = box_iou_batch(boxes, last_box.unsqueeze(0)).squeeze(-1)
            best_idx = ious.argmax().item()
            best_iou = ious[best_idx].item()
            
            if best_iou >= iou_threshold and best_idx not in matched_det:
                # Match found - update track
                matched_det.add(best_idx)
                updated_tracks.append((boxes[best_idx], frame_idx, track_id))
            else:
                # No match - keep track alive but don't update box
                updated_tracks.append((last_box, last_frame, track_id))
        
        # Start new tracks for unmatched detections
        for det_idx in range(len(boxes)):
            if det_idx not in matched_det:
                updated_tracks.append((boxes[det_idx], frame_idx, next_track_id))
                all_track_ids.add(next_track_id)
                next_track_id += 1
        
        active_tracks = updated_tracks
    
    return len(all_track_ids)


def compute_clip_counts_from_cached(
    clip_path: str,
    annotations_path: str,
    pred_boxes_list: List[np.ndarray],
    iou_track_threshold: float = 0.3,
) -> Dict:
    """
    Compute count metrics for a single clip using already-cached predictions.
    
    Args:
        clip_path: Path to clip directory
        annotations_path: Path to MOT annotation file
        pred_boxes_list: List of prediction boxes per frame (xywh format, numpy)
        iou_track_threshold: IoU threshold for tracking-based count estimation
    
    Returns:
        Dict with gt_count, pred_count_max, pred_count_iou, net errors, etc.
    """
    # Count GT tracks
    gt_count = count_gt_tracks(annotations_path)
    
    # Convert xywh boxes to xyxy tensors for IoU tracking
    all_frame_boxes_xyxy = []
    per_frame_counts = []
    
    for pred_boxes_xywh in pred_boxes_list:
        per_frame_counts.append(len(pred_boxes_xywh))
        if len(pred_boxes_xywh) > 0:
            # Convert xywh to xyxy
            boxes_xyxy = pred_boxes_xywh.copy()
            boxes_xyxy[:, 2] = pred_boxes_xywh[:, 0] + pred_boxes_xywh[:, 2]  # x2 = x + w
            boxes_xyxy[:, 3] = pred_boxes_xywh[:, 1] + pred_boxes_xywh[:, 3]  # y2 = y + h
            all_frame_boxes_xyxy.append(torch.tensor(boxes_xyxy, dtype=torch.float32))
        else:
            all_frame_boxes_xyxy.append(torch.zeros((0, 4), dtype=torch.float32))
    
    # Estimate predicted track counts
    pred_count_max = estimate_pred_tracks_max(per_frame_counts)
    pred_count_iou = estimate_pred_tracks_iou(all_frame_boxes_xyxy, iou_threshold=iou_track_threshold)
    
    return {
        "gt_count": gt_count,
        "pred_count_max": pred_count_max,
        "pred_count_iou": pred_count_iou,
        "net_error_max": pred_count_max - gt_count,
        "net_error_iou": pred_count_iou - gt_count,
        "per_frame_counts": per_frame_counts,
    }


def compute_count_metrics_from_cached(
    clips_data: List[Dict],
    clips: List[Tuple[str, str]],
    iou_track_threshold: float = 0.3,
) -> Tuple[Dict, List[Dict]]:
    """
    Compute net count error metrics using already-cached predictions.
    
    Args:
        clips_data: List of dicts from main eval loop with 'pred_boxes' per clip
        clips: List of (clip_path, annotations_path) tuples
        iou_track_threshold: IoU threshold for tracking-based count estimation
    
    Returns:
        metrics: dict with aggregated count metrics
        clip_results: list of per-clip count results
    """
    clip_results = []
    
    print("\n=== Computing clip-level counts (from cached predictions) ===")
    for clip_data, (clip_path, annotations_path) in zip(clips_data, clips):
        result = compute_clip_counts_from_cached(
            clip_path=clip_path,
            annotations_path=annotations_path,
            pred_boxes_list=clip_data['pred_boxes'],
            iou_track_threshold=iou_track_threshold,
        )
        result["clip_name"] = clip_data['clip_name']
        clip_results.append(result)
    
    # Aggregate metrics
    gt_counts = [r["gt_count"] for r in clip_results]
    pred_counts_max = [r["pred_count_max"] for r in clip_results]
    pred_counts_iou = [r["pred_count_iou"] for r in clip_results]
    net_errors_max = [r["net_error_max"] for r in clip_results]
    net_errors_iou = [r["net_error_iou"] for r in clip_results]
    
    total_gt = sum(gt_counts)
    total_pred_max = sum(pred_counts_max)
    total_pred_iou = sum(pred_counts_iou)
    
    metrics = {
        # Aggregated totals
        "total_gt_tracks": total_gt,
        "total_pred_tracks_max": total_pred_max,
        "total_pred_tracks_iou": total_pred_iou,
        "total_net_error_max": total_pred_max - total_gt,
        "total_net_error_iou": total_pred_iou - total_gt,
        
        # Per-clip statistics for net error (max method)
        "net_error_max_mean": float(np.mean(net_errors_max)),
        "net_error_max_std": float(np.std(net_errors_max)),
        "net_error_max_min": int(min(net_errors_max)),
        "net_error_max_max": int(max(net_errors_max)),
        
        # Per-clip statistics for net error (IoU tracking method)  
        "net_error_iou_mean": float(np.mean(net_errors_iou)),
        "net_error_iou_std": float(np.std(net_errors_iou)),
        "net_error_iou_min": int(min(net_errors_iou)),
        "net_error_iou_max": int(max(net_errors_iou)),
        
        # Per-clip GT count stats
        "gt_count_mean": float(np.mean(gt_counts)),
        "gt_count_std": float(np.std(gt_counts)),
        
        # Relative error (as percentage of GT)
        "net_error_max_pct": 100 * (total_pred_max - total_gt) / max(total_gt, 1),
        "net_error_iou_pct": 100 * (total_pred_iou - total_gt) / max(total_gt, 1),
        
        # Number of clips
        "num_clips_evaluated": len(clips),
    }
    
    return metrics, clip_results


# -------------------------
# GIF Generation
# -------------------------

# Colors in BGR for OpenCV
COLOR_TP = (0, 255, 0)      # Green - True Positives
COLOR_FP = (0, 0, 255)      # Red - False Positives
COLOR_FN = (0, 255, 255)    # Yellow - False Negatives


def draw_box_on_frame(
    frame: np.ndarray,
    box: np.ndarray,
    color: Tuple[int, int, int],
    label: str,
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw a box on a frame with a label.
    
    Args:
        frame: Image array (BGR)
        box: Box in xywh format
        color: BGR color tuple
        label: Text label to display
        thickness: Line thickness
    
    Returns:
        Frame with box drawn
    """
    x, y, w, h = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    x2, y2 = x + w, y + h
    
    # Draw rectangle
    cv2.rectangle(frame, (x, y), (x2, y2), color, thickness)
    
    # Draw label background
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, 1)
    cv2.rectangle(frame, (x, y - text_h - 4), (x + text_w, y), color, -1)
    
    # Draw label text
    cv2.putText(frame, label, (x, y - 2), font, font_scale, (255, 255, 255), 1)
    
    return frame


def generate_annotated_gif(
    clip_path: str,
    pred_boxes_list: List[np.ndarray],
    pred_scores_list: List[np.ndarray],
    gt_boxes_list: List[np.ndarray],
    output_path: str,
    iou_threshold: float = 0.5,
    fps: int = 10,
    max_frames: Optional[int] = None,
    max_height: int = 256,
    min_score_for_gif: float = 0.1,
):
    """
    Generate an annotated GIF for a clip with TP/FP/FN boxes.
    Boxes are in xywh format.
    
    Args:
        clip_path: Path to clip directory containing frame images
        pred_boxes_list: List of prediction boxes per frame (xywh format)
        pred_scores_list: List of prediction scores per frame
        gt_boxes_list: List of GT boxes per frame (xywh format)
        output_path: Path to save the GIF
        iou_threshold: IoU threshold for TP/FP matching
        fps: Frames per second for the GIF
        max_frames: Maximum number of frames to include (None for all)
        max_height: Maximum height for GIF frames (preserves aspect ratio)
        min_score_for_gif: Minimum score threshold for displaying predictions
    
    Colors:
        - True Positives: Green (0, 255, 0)
        - False Positives: Red (0, 0, 255)
        - False Negatives: Yellow (0, 255, 255)
    """
    clip_dir = Path(clip_path)
    frame_files = get_sorted_frame_files(clip_dir)
    
    if max_frames is not None:
        frame_files = frame_files[:max_frames]
    
    frames_for_gif = []
    
    # Running totals for display
    running_tp = 0
    running_fp = 0
    running_fn = 0
    
    for frame_idx, frame_path in enumerate(frame_files):
        # Load frame
        frame = cv2.imread(str(frame_path))
        if frame is None:
            continue
        
        # Get predictions and GT for this frame
        if frame_idx < len(pred_boxes_list):
            pred_boxes = pred_boxes_list[frame_idx]
            pred_scores = pred_scores_list[frame_idx]
        else:
            pred_boxes = np.zeros((0, 4))
            pred_scores = np.zeros(0)
        
        if frame_idx < len(gt_boxes_list):
            gt_boxes = gt_boxes_list[frame_idx]
        else:
            gt_boxes = np.zeros((0, 4))
        
        # Filter out low-confidence predictions for GIF display
        if len(pred_scores) > 0:
            mask = pred_scores >= min_score_for_gif
            pred_boxes = pred_boxes[mask]
            pred_scores = pred_scores[mask]
        
        # Match predictions to GT
        tp_indices, fp_indices, fn_indices = match_boxes(pred_boxes, gt_boxes, iou_threshold)
        
        running_tp += len(tp_indices)
        running_fp += len(fp_indices)
        running_fn += len(fn_indices)
        
        # Draw FN boxes (GT with no match) - Yellow
        for gt_idx in fn_indices:
            frame = draw_box_on_frame(frame, gt_boxes[gt_idx], COLOR_FN, "FN")
        
        # Draw FP boxes (predictions with no match) - Red
        for pred_idx in fp_indices:
            conf = pred_scores[pred_idx] if pred_idx < len(pred_scores) else 0
            frame = draw_box_on_frame(frame, pred_boxes[pred_idx], COLOR_FP, f"FP {conf:.2f}")
        
        # Draw TP boxes (matched predictions) - Green
        for pred_idx in tp_indices:
            conf = pred_scores[pred_idx] if pred_idx < len(pred_scores) else 0
            frame = draw_box_on_frame(frame, pred_boxes[pred_idx], COLOR_TP, f"TP {conf:.2f}")
        
        # Add running totals text
        text = f"TP:{running_tp} FP:{running_fp} FN:{running_fn}"
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)
        
        # Resize to max_height while preserving aspect ratio
        h, w = frame.shape[:2]
        if h > max_height:
            scale = max_height / h
            new_w = int(w * scale)
            frame = cv2.resize(frame, (new_w, max_height), interpolation=cv2.INTER_AREA)
        
        # Convert BGR to RGB for GIF
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames_for_gif.append(frame_rgb)
    
    # Save GIF
    if frames_for_gif:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        imageio.mimsave(output_path, frames_for_gif, fps=fps, loop=0)


# -------------------------
# Prediction Save/Load (MOT format)
# -------------------------

def save_predictions_mot(
    clips_data: List[Dict],
    output_dir: str,
):
    """
    Save detection predictions to MOT format files for each clip.
    
    Creates a preds.txt file for each clip in the output directory,
    following MOT format: <frame>,<id>,<bb_left>,<bb_top>,<bb_width>,<bb_height>,<conf>,<class>,<visibility>
    
    For detections (no tracking), id=-1, class=-1, visibility=-1.
    
    Args:
        clips_data: List of dicts with 'clip_name', 'pred_boxes' (xywh), 'pred_scores'
        output_dir: Directory to save prediction files
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for clip_data in clips_data:
        clip_name = clip_data['clip_name']
        pred_boxes_list = clip_data['pred_boxes']
        pred_scores_list = clip_data['pred_scores']
        
        # Create clip subdirectory
        clip_dir = os.path.join(output_dir, clip_name)
        os.makedirs(clip_dir, exist_ok=True)
        
        preds_path = os.path.join(clip_dir, "preds.txt")
        
        with open(preds_path, 'w') as f:
            for frame_idx, (boxes, scores) in enumerate(zip(pred_boxes_list, pred_scores_list)):
                # MOT format is 1-indexed for frames
                frame_num = frame_idx + 1
                for box, score in zip(boxes, scores):
                    # box is in xywh format
                    x, y, w, h = box
                    # MOT format: frame,id (unknown without tracker),bb_left,bb_top,bb_width,bb_height,conf,class,visibility
                    # Use -1 for id, class, visibility since these are detections not tracks (no tracking)
                    f.write(f"{frame_num},-1,{x:.2f},{y:.2f},{w:.2f},{h:.2f},{score:.4f},-1,-1\n")
    
    print(f"[save] Saved predictions for {len(clips_data)} clips to {output_dir}")


def load_predictions_mot(
    preds_dir: str,
    clips: List[Tuple[str, str]],
) -> List[Dict]:
    """
    Load detection predictions from MOT format files.
    
    Args:
        preds_dir: Directory containing prediction files (clip_name/preds.txt)
        clips: List of (clip_path, annotations_path) tuples
    
    Returns:
        List of dicts with 'clip_path', 'clip_name', 'pred_boxes', 'pred_scores', 'gt_boxes'
    """
    clips_data = []
    
    for clip_path, annotations_path in clips:
        clip_name = Path(clip_path).name
        preds_path = os.path.join(preds_dir, clip_name, "preds.txt")
        
        # Load GT annotations
        gt_annotations = load_mot_annotations(annotations_path)
        
        # Get frame files to know how many frames
        clip_dir = Path(clip_path)
        frame_files = get_sorted_frame_files(clip_dir)
        n_frames = len(frame_files)
        
        # Initialize empty predictions for each frame
        pred_boxes_list = [np.zeros((0, 4)) for _ in range(n_frames)]
        pred_scores_list = [np.zeros(0) for _ in range(n_frames)]
        gt_boxes_list = [np.zeros((0, 4)) for _ in range(n_frames)]
        
        # Fill GT boxes
        for frame_idx in range(n_frames):
            gt_boxes = gt_annotations.get(frame_idx, [])
            gt_boxes_list[frame_idx] = np.array(gt_boxes) if gt_boxes else np.zeros((0, 4))
        
        # Load predictions if file exists
        if os.path.exists(preds_path):
            # Parse predictions grouped by frame
            frame_preds = {}  # frame_idx -> [(box, score), ...]
            
            with open(preds_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    parts = line.split(',')
                    if len(parts) >= 7:
                        frame_num = int(parts[0])
                        frame_idx = frame_num - 1  # Convert to 0-indexed
                        x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                        conf = float(parts[6])
                        
                        if frame_idx not in frame_preds:
                            frame_preds[frame_idx] = []
                        frame_preds[frame_idx].append(([x, y, w, h], conf))
            
            # Convert to arrays
            for frame_idx, preds in frame_preds.items():
                if frame_idx < n_frames and preds:
                    boxes = np.array([p[0] for p in preds])
                    scores = np.array([p[1] for p in preds])
                    pred_boxes_list[frame_idx] = boxes
                    pred_scores_list[frame_idx] = scores
        else:
            print(f"[warn] No predictions file found: {preds_path}")
        
        clips_data.append({
            'clip_path': clip_path,
            'clip_name': clip_name,
            'pred_boxes': pred_boxes_list,
            'pred_scores': pred_scores_list,
            'gt_boxes': gt_boxes_list,
        })
    
    print(f"[load] Loaded predictions for {len(clips_data)} clips from {preds_dir}")
    return clips_data


def generate_debug_gifs(
    clips_data: List[Dict],
    gif_dir: str,
    n_best: int = 5,
    n_worst: int = 5,
    fps: int = 10,
    max_frames: Optional[int] = None,
    max_height: int = 256,
    min_score_for_gif: float = 0.1,
    iou_threshold: float = 0.5,
):
    """
    Generate debug GIFs for best and worst performing clips.
    
    Args:
        clips_data: List of dicts with 'clip_path', 'clip_name', 'mAP50', 
                    'pred_boxes', 'pred_scores', 'gt_boxes'
        gif_dir: Directory to save GIFs
        n_best: Number of best clips to visualize
        n_worst: Number of worst clips to visualize
        fps: Frames per second for GIFs
        max_frames: Maximum frames per GIF
        max_height: Maximum height for GIF frames
        min_score_for_gif: Minimum score threshold for displaying predictions
        iou_threshold: IoU threshold for TP/FP matching
    """
    os.makedirs(gif_dir, exist_ok=True)
    
    # Sort by mAP50
    sorted_clips = sorted(clips_data, key=lambda x: x['mAP50'], reverse=True)
    
    # Generate best GIFs
    print(f"\nGenerating {n_best} best clip GIFs...")
    for i, clip_data in enumerate(sorted_clips[:n_best]):
        output_path = os.path.join(
            gif_dir, 
            f"best_{i+1:02d}_{clip_data['clip_name']}_mAP{clip_data['mAP50']:.3f}.gif"
        )
        print(f"  [{i+1}/{n_best}] {clip_data['clip_name']} (mAP50={clip_data['mAP50']:.3f})")
        generate_annotated_gif(
            clip_path=clip_data['clip_path'],
            pred_boxes_list=clip_data['pred_boxes'],
            pred_scores_list=clip_data['pred_scores'],
            gt_boxes_list=clip_data['gt_boxes'],
            output_path=output_path,
            iou_threshold=iou_threshold,
            fps=fps,
            max_frames=max_frames,
            max_height=max_height,
            min_score_for_gif=min_score_for_gif,
        )
    
    # Generate worst GIFs
    print(f"\nGenerating {n_worst} worst clip GIFs...")
    for i, clip_data in enumerate(sorted_clips[-n_worst:]):
        output_path = os.path.join(
            gif_dir,
            f"worst_{i+1:02d}_{clip_data['clip_name']}_mAP{clip_data['mAP50']:.3f}.gif"
        )
        print(f"  [{i+1}/{n_worst}] {clip_data['clip_name']} (mAP50={clip_data['mAP50']:.3f})")
        generate_annotated_gif(
            clip_path=clip_data['clip_path'],
            pred_boxes_list=clip_data['pred_boxes'],
            pred_scores_list=clip_data['pred_scores'],
            gt_boxes_list=clip_data['gt_boxes'],
            output_path=output_path,
            iou_threshold=iou_threshold,
            fps=fps,
            max_frames=max_frames,
            max_height=max_height,
            min_score_for_gif=min_score_for_gif,
        )


# -------------------------
# Tracking Debug GIF Generation
# -------------------------

def create_tracking_debug_gif(
    clip_name: str,
    frames_dir: Path,
    gt_file: Path,
    pred_file: Path,
    output_path: Path,
    fps: int = 10,
    max_frames: Optional[int] = None,
    raw_detections: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    image_size: int = 1008,
):
    """
    Create a debug GIF showing GT boxes (white), predicted track boxes (colored by track ID),
    and optionally untracked detections (orange) with IoU annotations.
    
    Args:
        clip_name: Name of the clip
        frames_dir: Path to directory containing frame images
        gt_file: Path to GT MOT file
        pred_file: Path to predicted tracks MOT file
        output_path: Path to save output GIF
        fps: Frames per second for GIF
        max_frames: Maximum frames to include (None for all)
        raw_detections: Optional dict mapping frame_idx to (boxes_cxcywh, scores) for untracked viz
        image_size: Image size used during inference (for scaling raw detections)
    """
    from PIL import Image, ImageDraw, ImageFont
    
    frames_dir = Path(frames_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Load frames
    frame_files = sorted(
        list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.png")), 
        key=lambda x: int(x.stem.split('.')[0])
    )
    if not frame_files:
        print(f"[debug gif] No frames found in {frames_dir}")
        return
    
    if max_frames:
        frame_files = frame_files[:max_frames]
    
    # Parse GT boxes (MOT format: frame,id,x,y,w,h,conf,class,vis,extra - 1-indexed)
    gt_boxes_by_frame = {}
    if gt_file and gt_file.exists():
        with open(gt_file, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 6:
                    frame_id = int(parts[0])  # 1-indexed
                    track_id = int(parts[1])
                    x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                    if frame_id not in gt_boxes_by_frame:
                        gt_boxes_by_frame[frame_id] = []
                    gt_boxes_by_frame[frame_id].append({
                        'track_id': track_id,
                        'box': (x, y, w, h),
                    })
    
    # Parse predicted boxes (same MOT format)
    pred_boxes_by_frame = {}
    if pred_file and pred_file.exists():
        with open(pred_file, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 6:
                    frame_id = int(parts[0])  # 1-indexed
                    track_id = int(parts[1])
                    x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                    conf = float(parts[6]) if len(parts) > 6 else 1.0
                    if frame_id not in pred_boxes_by_frame:
                        pred_boxes_by_frame[frame_id] = []
                    pred_boxes_by_frame[frame_id].append({
                        'track_id': track_id,
                        'box': (x, y, w, h),
                        'conf': conf,
                    })
    
    # Generate colors for track IDs
    unique_pred_ids = set()
    for boxes in pred_boxes_by_frame.values():
        for b in boxes:
            unique_pred_ids.add(b['track_id'])
    
    track_colors = {}
    color_palette = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (255, 128, 0), (128, 0, 255),
        (0, 255, 128), (255, 0, 128),
    ]
    for i, track_id in enumerate(sorted(unique_pred_ids)):
        track_colors[track_id] = color_palette[i % len(color_palette)]
    
    # Try to load a font
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
    except:
        font = ImageFont.load_default()
        font_small = font
    
    frames_out = []
    total_untracked = 0
    total_raw_detections = 0
    
    print(f"[debug gif] Creating debug GIF with {len(frame_files)} frames...")
    print(f"[debug gif] GT boxes found in {len(gt_boxes_by_frame)} frames")
    print(f"[debug gif] Pred boxes found in {len(pred_boxes_by_frame)} frames")
    
    for frame_idx, frame_file in enumerate(frame_files):
        frame_num = frame_idx + 1  # 1-indexed for MOT format
        
        img = Image.open(frame_file).convert('RGB')
        draw = ImageDraw.Draw(img)
        
        gt_boxes = gt_boxes_by_frame.get(frame_num, [])
        pred_boxes = pred_boxes_by_frame.get(frame_num, [])
        
        # Draw GT boxes in white (thicker outline)
        for gt in gt_boxes:
            x, y, w, h = gt['box']
            x1, y1, x2, y2 = x, y, x + w, y + h
            for offset in range(-2, 3):
                draw.rectangle([x1 + offset, y1, x2 + offset, y2], outline=(255, 255, 255))
                draw.rectangle([x1, y1 + offset, x2, y2 + offset], outline=(255, 255, 255))
            label = f"GT-{gt['track_id']}"
            draw.text((x1 + 2, y1 - 16), label, fill=(255, 255, 255), font=font_small)
        
        # Draw untracked detections in orange (if raw_detections provided)
        untracked_count = 0
        frame_raw_count = 0
        if raw_detections is not None and frame_idx in raw_detections:
            raw_boxes_cxcywh, raw_scores = raw_detections[frame_idx]
            if hasattr(raw_boxes_cxcywh, 'numel') and raw_boxes_cxcywh.numel() > 0:
                orig_w, orig_h = img.size
                raw_boxes_np = raw_boxes_cxcywh.cpu().numpy()
                raw_scores_np = raw_scores.cpu().numpy()
                frame_raw_count = len(raw_boxes_np)
                
                for det_idx in range(len(raw_boxes_np)):
                    cx, cy, bw, bh = raw_boxes_np[det_idx]
                    score = raw_scores_np[det_idx]
                    
                    # Convert from normalized cxcywh to pixel xyxy
                    x1_norm = (cx - bw/2) * image_size
                    y1_norm = (cy - bh/2) * image_size
                    x2_norm = (cx + bw/2) * image_size
                    y2_norm = (cy + bh/2) * image_size
                    
                    scale_x = orig_w / image_size
                    scale_y = orig_h / image_size
                    rx1 = x1_norm * scale_x
                    ry1 = y1_norm * scale_y
                    rx2 = x2_norm * scale_x
                    ry2 = y2_norm * scale_y
                    rw = rx2 - rx1
                    rh = ry2 - ry1
                    
                    # Check if tracked
                    is_tracked = False
                    for pred in pred_boxes:
                        px, py, pw, ph = pred['box']
                        iou = compute_iou_xywh(
                            np.array([rx1, ry1, rw, rh]),
                            np.array([px, py, pw, ph])
                        )
                        if iou > 0.5:
                            is_tracked = True
                            break
                    
                    if not is_tracked:
                        untracked_count += 1
                        orange_color = (255, 165, 0)
                        # Draw dashed box
                        for i in range(0, int(rx2 - rx1), 6):
                            if (i // 3) % 2 == 0:
                                draw.line([(rx1 + i, ry1), (min(rx1 + i + 3, rx2), ry1)], fill=orange_color, width=1)
                                draw.line([(rx1 + i, ry2), (min(rx1 + i + 3, rx2), ry2)], fill=orange_color, width=1)
                        for i in range(0, int(ry2 - ry1), 6):
                            if (i // 3) % 2 == 0:
                                draw.line([(rx1, ry1 + i), (rx1, min(ry1 + i + 3, ry2))], fill=orange_color, width=1)
                                draw.line([(rx2, ry1 + i), (rx2, min(ry1 + i + 3, ry2))], fill=orange_color, width=1)
                        label = f"{score:.2f}"
                        draw.text((rx1, ry1 - 12), label, fill=orange_color, font=font_small)
        
        total_untracked += untracked_count
        total_raw_detections += frame_raw_count
        
        # Compute IoU between each pred and all GTs
        pred_ious = []
        for pred in pred_boxes:
            px, py, pw, ph = pred['box']
            best_iou = 0.0
            best_gt_id = None
            for gt in gt_boxes:
                gx, gy, gw, gh = gt['box']
                iou = compute_iou_xywh(
                    np.array([px, py, pw, ph]),
                    np.array([gx, gy, gw, gh])
                )
                if iou > best_iou:
                    best_iou = iou
                    best_gt_id = gt['track_id']
            pred_ious.append((pred, best_iou, best_gt_id))
        
        # Draw predicted boxes in color
        for pred, best_iou, best_gt_id in pred_ious:
            x, y, w, h = pred['box']
            track_id = pred['track_id']
            x1, y1, x2, y2 = x, y, x + w, y + h
            color = track_colors.get(track_id, (128, 128, 128))
            
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            
            if best_iou > 0:
                label = f"T{track_id} IoU={best_iou:.2f}"
                if best_gt_id is not None:
                    for gt in gt_boxes:
                        if gt['track_id'] == best_gt_id:
                            gx, gy, gw, gh = gt['box']
                            pred_cx, pred_cy = x1 + w/2, y1 + h/2
                            gt_cx, gt_cy = gx + gw/2, gy + gh/2
                            draw.line([(pred_cx, pred_cy), (gt_cx, gt_cy)], fill=color, width=1)
                            break
            else:
                label = f"T{track_id} NoMatch"
            
            bbox = draw.textbbox((x1, y2 + 2), label, font=font_small)
            draw.rectangle([bbox[0]-1, bbox[1]-1, bbox[2]+1, bbox[3]+1], fill=(0, 0, 0))
            draw.text((x1, y2 + 2), label, fill=color, font=font_small)
        
        # Add frame info overlay
        if raw_detections is not None:
            info_text = f"Frame {frame_num} | GT: {len(gt_boxes)} | Tracked: {len(pred_boxes)} | Untracked: {untracked_count}"
        else:
            info_text = f"Frame {frame_num} | GT: {len(gt_boxes)} | Pred: {len(pred_boxes)}"
        bbox = draw.textbbox((10, 10), info_text, font=font)
        draw.rectangle([bbox[0]-2, bbox[1]-2, bbox[2]+2, bbox[3]+2], fill=(0, 0, 0))
        draw.text((10, 10), info_text, fill=(255, 255, 255), font=font)
        
        frames_out.append(np.array(img))
    
    # Save GIF
    imageio.mimsave(str(output_path), frames_out, fps=fps, loop=0)
    print(f"[debug gif] Saved debug GIF to {output_path}")
    
    # Print summary stats
    total_gt = sum(len(gt_boxes_by_frame.get(f+1, [])) for f in range(len(frame_files)))
    total_pred = sum(len(pred_boxes_by_frame.get(f+1, [])) for f in range(len(frame_files)))
    print(f"[debug gif] Total GT detections: {total_gt}")
    print(f"[debug gif] Total pred detections: {total_pred}")
    if raw_detections is not None:
        print(f"[debug gif] Total raw detections: {total_raw_detections}")
        print(f"[debug gif] Untracked detections: {total_untracked}")


def create_sidebyside_tracking_gif(
    clip_name: str,
    frames_dir: Path,
    gt_file: Path,
    pred_file: Path,
    output_path: Path,
    image_width: int,
    fps: int = 10,
    max_frames: Optional[int] = None,
):
    """
    Create a side-by-side GIF showing tracking visualization alongside a track angles plot.

    The left side shows the frame with GT (green/red dashed for TP/FN) and predicted tracks (colored solid).
    The right side shows a track angles plot with a vertical time indicator.

    Args:
        clip_name: Name of the clip
        frames_dir: Path to directory containing frame images
        gt_file: Path to GT MOT file
        pred_file: Path to predicted tracks MOT file
        output_path: Path to save output GIF
        image_width: Original image width (for angle computation)
        fps: Frames per second for GIF
        max_frames: Maximum frames to include (None for all)
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from PIL import Image, ImageDraw, ImageFont
    from torchvision.ops import box_iou as torchvision_box_iou
    import torch

    frames_dir = Path(frames_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load frames
    frame_files = sorted(
        list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.png")),
        key=lambda x: int(x.stem.split('.')[0])
    )
    if not frame_files:
        print(f"[sidebyside gif] No frames found in {frames_dir}")
        return

    if max_frames:
        frame_files = frame_files[:max_frames]

    n_frames = len(frame_files)

    # Load tracks and compute angles
    gt_tracks = load_mot_tracks_with_boxes(str(gt_file)) if gt_file.exists() else {}
    pred_tracks = load_mot_tracks_with_boxes(str(pred_file)) if pred_file.exists() else {}

    # Use image_width as height fallback (assume square if not specified)
    gt_angles = compute_track_angles(gt_tracks, image_width, image_width)
    pred_angles = compute_track_angles(pred_tracks, image_width, image_width)

    print(f"[sidebyside gif] Loaded {len(gt_tracks)} GT tracks, {len(pred_tracks)} pred tracks")

    # Compute GT-Pred track matching to determine TP (green) vs FN (red) GT tracks
    gt_matched = set()
    iou_match_thresh = 0.3
    frame_match_ratio = 0.3

    # Convert tracks to dict[frame_id -> box_xyxy] for easier lookup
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
            matched_frames = 0
            for frame_id in gt_frames:
                if frame_id in pred_frame_dict:
                    gt_box = gt_frame_dict[frame_id]  # xyxy
                    pred_box = pred_frame_dict[frame_id]  # xyxy
                    gt_xyxy = torch.tensor([[gt_box[0], gt_box[1], gt_box[2], gt_box[3]]])
                    pred_xyxy = torch.tensor([[pred_box[0], pred_box[1], pred_box[2], pred_box[3]]])
                    iou = torchvision_box_iou(gt_xyxy, pred_xyxy)[0, 0].item()
                    if iou >= iou_match_thresh:
                        matched_frames += 1
            best_match_frames = max(best_match_frames, matched_frames)

        if best_match_frames >= len(gt_frames) * frame_match_ratio:
            gt_matched.add(gt_tid)

    n_gt_tp = len(gt_matched)
    n_gt_fn = len(gt_tracks) - n_gt_tp
    print(f"[sidebyside gif] GT tracks: {n_gt_tp} TP (matched), {n_gt_fn} FN (unmatched)")

    # Generate colors for predicted tracks
    pred_colors = _generate_track_colors(list(pred_tracks.keys()))

    # Parse GT and pred boxes for visualization
    gt_boxes_by_frame = {}
    for gt_tid, frame_boxes in gt_tracks.items():
        for fid, box_xyxy in frame_boxes:
            if fid not in gt_boxes_by_frame:
                gt_boxes_by_frame[fid] = []
            is_tp = gt_tid in gt_matched
            gt_boxes_by_frame[fid].append({
                'track_id': gt_tid,
                'box_xyxy': box_xyxy,
                'is_tp': is_tp,
            })

    pred_boxes_by_frame = {}
    for pred_tid, frame_boxes in pred_tracks.items():
        for fid, box_xyxy in frame_boxes:
            if fid not in pred_boxes_by_frame:
                pred_boxes_by_frame[fid] = []
            pred_boxes_by_frame[fid].append({
                'track_id': pred_tid,
                'box_xyxy': box_xyxy,
            })

    # Try to load a font
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
    except:
        font = ImageFont.load_default()

    # Create side-by-side frames
    sidebyside_frames = []

    for frame_idx, frame_file in enumerate(frame_files):
        frame_num = frame_idx + 1  # 1-indexed for MOT format

        # Load and annotate frame
        img = Image.open(frame_file).convert('RGB')
        draw = ImageDraw.Draw(img)
        frame_height, frame_width = img.height, img.width

        # Draw GT boxes (green dashed for TP, red dashed for FN)
        gt_boxes = gt_boxes_by_frame.get(frame_num, [])
        for gt in gt_boxes:
            box = gt['box_xyxy']
            x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
            color = (50, 230, 50) if gt['is_tp'] else (255, 50, 50)
            # Draw dashed rectangle
            for i in range(0, int(x2 - x1), 8):
                if (i // 4) % 2 == 0:
                    draw.line([(x1 + i, y1), (min(x1 + i + 4, x2), y1)], fill=color, width=2)
                    draw.line([(x1 + i, y2), (min(x1 + i + 4, x2), y2)], fill=color, width=2)
            for i in range(0, int(y2 - y1), 8):
                if (i // 4) % 2 == 0:
                    draw.line([(x1, y1 + i), (x1, min(y1 + i + 4, y2))], fill=color, width=2)
                    draw.line([(x2, y1 + i), (x2, min(y1 + i + 4, y2))], fill=color, width=2)
            label = f"GT{gt['track_id']}"
            draw.text((x1, y1 - 14), label, fill=color, font=font)

        # Draw predicted boxes (solid colored)
        pred_boxes = pred_boxes_by_frame.get(frame_num, [])
        for pred in pred_boxes:
            box = pred['box_xyxy']
            x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
            track_id = pred['track_id']
            color = pred_colors.get(track_id, (0, 255, 0))
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            label = f"T{track_id}"
            draw.text((x1, y2 + 2), label, fill=color, font=font)

        # Add frame info
        info_text = f"Frame {frame_num} | GT: {len(gt_boxes)} | Pred: {len(pred_boxes)}"
        draw.rectangle([8, 8, 280, 26], fill=(0, 0, 0, 180))
        draw.text((10, 10), info_text, fill=(255, 255, 255), font=font)

        # Add legend
        legend_y = frame_height - 60
        draw.rectangle([8, legend_y - 2, 180, legend_y + 52], fill=(0, 0, 0, 180))
        draw.text((12, legend_y), f"GT TP: {n_gt_tp} (green dashed)", fill=(50, 230, 50), font=font)
        draw.text((12, legend_y + 16), f"GT FN: {n_gt_fn} (red dashed)", fill=(255, 50, 50), font=font)
        draw.text((12, legend_y + 32), f"Pred: {len(pred_tracks)} (solid)", fill=(255, 255, 255), font=font)

        annotated_frame = np.array(img)

        # Create track angle plot for this frame
        fig, ax = plt.subplots(figsize=(frame_width / 100, frame_height / 100), dpi=100, facecolor='black')
        ax.set_facecolor('black')
        ax.spines['bottom'].set_color('white')
        ax.spines['top'].set_color('white')
        ax.spines['left'].set_color('white')
        ax.spines['right'].set_color('white')
        ax.tick_params(colors='white', which='both')

        # Plot GT tracks (green dashed for TP, red dashed for FN)
        for track_id, angles in gt_angles.items():
            visible = [(f, a) for f, a in angles if f <= frame_num]
            if visible:
                frame_vals, angle_vals = zip(*visible)
                if track_id in gt_matched:
                    color = (0.2, 0.9, 0.2)
                else:
                    color = (1.0, 0.2, 0.2)
                ax.plot(frame_vals, angle_vals, '--', color=color, linewidth=2.5, alpha=0.8)
                ax.scatter(frame_vals, angle_vals, s=12, c=[color], marker='o', alpha=0.6, edgecolors='white', linewidths=0.3)

        # Plot predicted tracks (solid colored)
        for track_id, angles in pred_angles.items():
            visible = [(f, a) for f, a in angles if f <= frame_num]
            if visible:
                frame_vals, angle_vals = zip(*visible)
                color = tuple(c/255 for c in pred_colors.get(track_id, (0, 255, 0)))
                ax.plot(frame_vals, angle_vals, '-', color=color, linewidth=1.5, alpha=0.9)
                ax.scatter(frame_vals, angle_vals, s=16, c=[color], marker='s', alpha=0.9, edgecolors='none')

        # Add vertical line for current frame
        ax.axvline(x=frame_num, color='cyan', linestyle='-', linewidth=2, alpha=0.8)
        ax.axhline(y=0, color='white', linestyle=':', alpha=0.3)

        ax.set_xlabel('Frame', fontsize=8, color='white')
        ax.set_ylabel('Angle (°)', fontsize=8, color='white')
        ax.set_xlim(1, n_frames + 5)
        ax.set_ylim(-95, 95)
        ax.set_title(f'Track Angles | GT: {n_gt_tp} TP, {n_gt_fn} FN | Pred: {len(pred_tracks)}', fontsize=9, color='white')

        # Add legend
        legend_elements = [
            Line2D([0], [0], color=(0.2, 0.9, 0.2), linestyle='--', linewidth=2, label=f'GT TP ({n_gt_tp})'),
            Line2D([0], [0], color=(1.0, 0.2, 0.2), linestyle='--', linewidth=2, label=f'GT FN ({n_gt_fn})'),
            Line2D([0], [0], color='white', linestyle='-', linewidth=1.5, label=f'Pred ({len(pred_tracks)})'),
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=7,
                 facecolor='black', edgecolor='gray', labelcolor='white')

        plt.tight_layout()

        # Convert plot to image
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

    # Save GIF
    imageio.mimsave(str(output_path), sidebyside_frames, fps=fps, loop=0)
    print(f"[sidebyside gif] Saved side-by-side GIF to {output_path}")


# -------------------------
# Center Line Crossing Detection
# -------------------------

def load_track_trajectories(mot_file: str) -> Dict[int, List[Tuple[int, float, float]]]:
    """
    Load track trajectories from MOT format file.
    
    Args:
        mot_file: Path to MOT format file (gt.txt or predictions)
    
    Returns:
        Dict mapping track_id to list of (frame_id, x_center, y_center) tuples
        sorted by frame_id
    """
    tracks = {}
    mot_path = Path(mot_file)
    
    if not mot_path.exists():
        return tracks
    
    with open(mot_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(',')
            if len(parts) >= 6:
                try:
                    frame_id = int(parts[0])
                    track_id = int(float(parts[1]))
                    x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                    x_center = x + w / 2
                    y_center = y + h / 2
                    
                    if track_id not in tracks:
                        tracks[track_id] = []
                    tracks[track_id].append((frame_id, x_center, y_center))
                except (ValueError, IndexError):
                    continue
    
    # Sort each track by frame_id
    for track_id in tracks:
        tracks[track_id].sort(key=lambda x: x[0])
    
    return tracks


def count_center_crossings(
    tracks: Dict[int, List[Tuple[int, float, float]]],
    center_x: float,
    min_track_length: int = 3,
) -> Tuple[int, int]:
    """
    Count tracks that cross the vertical center line.
    
    A crossing is detected when a track's x_center goes from one side of
    center_x to the other. Direction is determined by the sign of the change.
    
    Args:
        tracks: Dict from load_track_trajectories
        center_x: X coordinate of the center line
        min_track_length: Minimum number of detections for a valid track
    
    Returns:
        (upstream_count, downstream_count) where:
        - upstream = crossings from right to left (x decreases across center)
        - downstream = crossings from left to right (x increases across center)
    """
    upstream = 0
    downstream = 0
    
    for track_id, trajectory in tracks.items():
        if len(trajectory) < min_track_length:
            continue
        
        # Check if track crosses center line
        crossed = False
        direction = None
        
        for i in range(1, len(trajectory)):
            prev_x = trajectory[i-1][1]
            curr_x = trajectory[i][1]
            
            # Check for crossing
            if (prev_x < center_x <= curr_x) or (prev_x <= center_x < curr_x):
                # Left to right crossing (downstream)
                if not crossed:
                    downstream += 1
                    crossed = True
                    direction = 'downstream'
            elif (prev_x > center_x >= curr_x) or (prev_x >= center_x > curr_x):
                # Right to left crossing (upstream)
                if not crossed:
                    upstream += 1
                    crossed = True
                    direction = 'upstream'
    
    return upstream, downstream


def compute_crossing_metrics(
    gt_file: str,
    pred_file: str,
    image_width: int,
    min_track_length: int = 3,
) -> Dict:
    """
    Compute center line crossing metrics for a single clip.
    
    Args:
        gt_file: Path to GT MOT file
        pred_file: Path to prediction MOT file
        image_width: Width of the image (center line is at image_width/2)
        min_track_length: Minimum track length for counting
    
    Returns:
        Dict with crossing counts and errors
    """
    center_x = image_width / 2
    
    gt_tracks = load_track_trajectories(gt_file)
    pred_tracks = load_track_trajectories(pred_file)
    
    gt_upstream, gt_downstream = count_center_crossings(gt_tracks, center_x, min_track_length)
    pred_upstream, pred_downstream = count_center_crossings(pred_tracks, center_x, min_track_length)
    
    gt_total = gt_upstream + gt_downstream
    pred_total = pred_upstream + pred_downstream
    
    return {
        'gt_upstream': gt_upstream,
        'gt_downstream': gt_downstream,
        'gt_total_crossings': gt_total,
        'pred_upstream': pred_upstream,
        'pred_downstream': pred_downstream,
        'pred_total_crossings': pred_total,
        'upstream_error': pred_upstream - gt_upstream,
        'downstream_error': pred_downstream - gt_downstream,
        'total_crossing_error': pred_total - gt_total,
        'n_gt_tracks': len(gt_tracks),
        'n_pred_tracks': len(pred_tracks),
    }


def compute_all_crossing_metrics(
    clips: List[Tuple[str, str]],
    pred_track_dir: str,
    image_width: int,
    min_track_length: int = 3,
) -> Tuple[Dict, List[Dict]]:
    """
    Compute crossing metrics for all clips.
    
    Args:
        clips: List of (clip_path, gt_annotation_path) tuples
        pred_track_dir: Directory containing prediction MOT files ({clip_name}.txt)
        image_width: Width of the image
        min_track_length: Minimum track length for counting
    
    Returns:
        (aggregate_metrics, per_clip_results)
    """
    pred_track_dir = Path(pred_track_dir)
    per_clip_results = []
    
    total_gt_upstream = 0
    total_gt_downstream = 0
    total_pred_upstream = 0
    total_pred_downstream = 0
    
    for clip_path, gt_file in clips:
        clip_name = Path(clip_path).name
        pred_file = pred_track_dir / f"{clip_name}.txt"
        
        if not pred_file.exists():
            continue
        
        metrics = compute_crossing_metrics(
            gt_file=gt_file,
            pred_file=str(pred_file),
            image_width=image_width,
            min_track_length=min_track_length,
        )
        metrics['clip_name'] = clip_name
        per_clip_results.append(metrics)
        
        total_gt_upstream += metrics['gt_upstream']
        total_gt_downstream += metrics['gt_downstream']
        total_pred_upstream += metrics['pred_upstream']
        total_pred_downstream += metrics['pred_downstream']
    
    # Aggregate metrics
    total_gt = total_gt_upstream + total_gt_downstream
    total_pred = total_pred_upstream + total_pred_downstream
    
    aggregate = {
        'total_gt_upstream': total_gt_upstream,
        'total_gt_downstream': total_gt_downstream,
        'total_gt_crossings': total_gt,
        'total_pred_upstream': total_pred_upstream,
        'total_pred_downstream': total_pred_downstream,
        'total_pred_crossings': total_pred,
        'total_upstream_error': total_pred_upstream - total_gt_upstream,
        'total_downstream_error': total_pred_downstream - total_gt_downstream,
        'total_crossing_error': total_pred - total_gt,
        'crossing_error_pct': 100 * (total_pred - total_gt) / total_gt if total_gt > 0 else 0,
        'upstream_error_pct': 100 * (total_pred_upstream - total_gt_upstream) / total_gt_upstream if total_gt_upstream > 0 else 0,
        'downstream_error_pct': 100 * (total_pred_downstream - total_gt_downstream) / total_gt_downstream if total_gt_downstream > 0 else 0,
    }
    
    # Per-clip error statistics
    if per_clip_results:
        errors = [r['total_crossing_error'] for r in per_clip_results]
        abs_errors = [abs(e) for e in errors]
        aggregate['crossing_mae'] = float(np.mean(abs_errors))
        aggregate['crossing_rmse'] = float(np.sqrt(np.mean([e**2 for e in errors])))
        aggregate['crossing_mean_error'] = float(np.mean(errors))
        aggregate['crossing_std_error'] = float(np.std(errors))
    
    return aggregate, per_clip_results


def plot_crossing_comparison(
    per_clip_results: List[Dict],
    output_path: str,
    title: str = "Center Line Crossings: GT vs Predicted",
):
    """
    Generate a bar chart comparing GT and predicted crossings per clip.
    
    Args:
        per_clip_results: List of per-clip crossing metrics dicts
        output_path: Path to save the plot
        title: Plot title
    """
    import matplotlib.pyplot as plt
    
    if not per_clip_results:
        print("[crossing plot] No data to plot")
        return
    
    # Sort by clip name
    results = sorted(per_clip_results, key=lambda x: x['clip_name'])
    
    n_clips = len(results)
    clip_names = [r['clip_name'] for r in results]
    
    # Truncate long clip names
    clip_labels = [name[:20] + '...' if len(name) > 20 else name for name in clip_names]
    
    gt_upstream = [r['gt_upstream'] for r in results]
    gt_downstream = [r['gt_downstream'] for r in results]
    pred_upstream = [r['pred_upstream'] for r in results]
    pred_downstream = [r['pred_downstream'] for r in results]
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(12, n_clips * 0.5), 10))
    
    x = np.arange(n_clips)
    width = 0.35
    
    # Plot 1: Upstream crossings
    bars1 = ax1.bar(x - width/2, gt_upstream, width, label='GT Upstream', color='#2ecc71', alpha=0.8)
    bars2 = ax1.bar(x + width/2, pred_upstream, width, label='Pred Upstream', color='#27ae60', alpha=0.8, hatch='//')
    
    ax1.set_ylabel('Count')
    ax1.set_title('Upstream Crossings (Right → Left)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(clip_labels, rotation=45, ha='right', fontsize=8)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # Add error annotations
    for i, (gt, pred) in enumerate(zip(gt_upstream, pred_upstream)):
        error = pred - gt
        if error != 0:
            color = 'red' if error > 0 else 'blue'
            ax1.annotate(f'{error:+d}', (i, max(gt, pred) + 0.5), 
                        ha='center', fontsize=7, color=color)
    
    # Plot 2: Downstream crossings
    bars3 = ax2.bar(x - width/2, gt_downstream, width, label='GT Downstream', color='#3498db', alpha=0.8)
    bars4 = ax2.bar(x + width/2, pred_downstream, width, label='Pred Downstream', color='#2980b9', alpha=0.8, hatch='//')
    
    ax2.set_ylabel('Count')
    ax2.set_title('Downstream Crossings (Left → Right)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(clip_labels, rotation=45, ha='right', fontsize=8)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    # Add error annotations
    for i, (gt, pred) in enumerate(zip(gt_downstream, pred_downstream)):
        error = pred - gt
        if error != 0:
            color = 'red' if error > 0 else 'blue'
            ax2.annotate(f'{error:+d}', (i, max(gt, pred) + 0.5), 
                        ha='center', fontsize=7, color=color)
    
    # Compute totals for suptitle
    total_gt = sum(gt_upstream) + sum(gt_downstream)
    total_pred = sum(pred_upstream) + sum(pred_downstream)
    total_error = total_pred - total_gt
    
    fig.suptitle(f'{title}\nTotal: GT={total_gt}, Pred={total_pred}, Error={total_error:+d} ({100*total_error/total_gt:+.1f}%)' if total_gt > 0 else title,
                 fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    # Save
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"[crossing plot] Saved crossing comparison plot to {output_path}")


# -------------------------
# Track Angle Visualization
# -------------------------

def _compute_angle_from_box(box: np.ndarray, frame_width: int, frame_height: int) -> float:
    """
    Compute angle from bottom center of frame (transducer position).

    Convention:
      0° = directly above transducer (vertical)
      +90° = right edge
      -90° = left edge

    Args:
        box: Box in xyxy format [x1, y1, x2, y2]
        frame_width: Width of the frame in pixels
        frame_height: Height of the frame in pixels

    Returns:
        Angle in degrees (-90 to 90)
    """
    center_x = (box[0] + box[2]) / 2
    center_y = (box[1] + box[3]) / 2

    # Vector from bottom center to box center
    dx = center_x - frame_width / 2
    dy = frame_height - center_y  # Positive = upward

    # atan2(dx, dy) gives angle from vertical axis
    # Clamp to -90 to 90 range
    angle = math.degrees(math.atan2(dx, dy))
    return max(-90, min(90, angle))


def _generate_track_colors(track_ids: list) -> Dict[int, Tuple[int, int, int]]:
    """Generate distinct colors for track IDs using golden ratio distribution."""
    import colorsys
    track_colors = {}
    for i, tid in enumerate(track_ids):
        hue = (i * 0.618033988749895) % 1.0  # Golden ratio for good distribution
        rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
        track_colors[tid] = tuple(int(c * 255) for c in rgb)
    return track_colors


def load_mot_tracks_with_boxes(mot_file: str) -> Dict[int, List[Tuple[int, np.ndarray]]]:
    """
    Load tracks from MOT file with full box information.
    
    Args:
        mot_file: Path to MOT format file
    
    Returns:
        Dict mapping track_id to list of (frame_id, box_xyxy) tuples
    """
    tracks = {}
    mot_path = Path(mot_file)
    
    if not mot_path.exists():
        return tracks
    
    with open(mot_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(',')
            if len(parts) >= 6:
                try:
                    frame_id = int(parts[0])
                    track_id = int(float(parts[1]))
                    x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                    # Convert xywh to xyxy
                    box_xyxy = np.array([x, y, x + w, y + h])
                    
                    if track_id not in tracks:
                        tracks[track_id] = []
                    tracks[track_id].append((frame_id, box_xyxy))
                except (ValueError, IndexError):
                    continue
    
    # Sort each track by frame_id
    for track_id in tracks:
        tracks[track_id].sort(key=lambda x: x[0])
    
    return tracks


def compute_track_angles(
    tracks: Dict[int, List[Tuple[int, np.ndarray]]],
    image_width: int,
    image_height: int,
) -> Dict[int, List[Tuple[int, float]]]:
    """
    Compute angles for all tracks.

    Args:
        tracks: Dict from load_mot_tracks_with_boxes
        image_width: Width of the image
        image_height: Height of the image

    Returns:
        Dict mapping track_id to list of (frame_id, angle) tuples
    """
    track_angles = {}
    for track_id, detections in tracks.items():
        track_angles[track_id] = [
            (frame_id, _compute_angle_from_box(box, image_width, image_height))
            for frame_id, box in detections
        ]
    return track_angles


def compute_track_angles_with_sizes(
    tracks: Dict[int, List[Tuple[int, np.ndarray]]],
    image_width: int,
    image_height: int,
) -> Dict[int, List[Tuple[int, float, float]]]:
    """
    Compute angles and normalized box areas for all tracks.

    Args:
        tracks: Dict from load_mot_tracks_with_boxes (boxes in xyxy format)
        image_width: Width of the image
        image_height: Height of the image

    Returns:
        Dict mapping track_id to list of (frame_id, angle, normalized_area) tuples
        where normalized_area is box_area / image_area (0 to 1)
    """
    image_area = image_width * image_height
    track_data = {}
    for track_id, detections in tracks.items():
        track_data[track_id] = []
        for frame_id, box in detections:
            angle = _compute_angle_from_box(box, image_width, image_height)
            # box is xyxy format
            box_w = box[2] - box[0]
            box_h = box[3] - box[1]
            box_area = box_w * box_h
            normalized_area = box_area / image_area
            track_data[track_id].append((frame_id, angle, normalized_area))
    return track_data


def plot_track_angles(
    clip_name: str,
    gt_file: str,
    pred_file: str,
    output_path: str,
    image_width: int,
    image_height: Optional[int] = None,
    yolo_untracked: Optional[Dict[int, List[Tuple[np.ndarray, float]]]] = None,
    sam3_untracked: Optional[Dict[int, List[Tuple[np.ndarray, float]]]] = None,
    n_frames: Optional[int] = None,
    title_suffix: str = "",
    show_box_sizes: bool = True,
):
    """
    Generate a track angles plot comparing GT and predicted tracks.

    Shows:
    - Predicted tracks as solid colored lines with markers (size varies with box area)
    - GT tracks as dashed lines: green for matched (TP), red for unmatched (FN)
    - YOLO untracked detections as orange 'x' markers
    - SAM3 untracked detections as cyan '+' markers

    Args:
        clip_name: Name of the clip
        gt_file: Path to GT MOT file
        pred_file: Path to prediction MOT file
        output_path: Path to save the plot
        image_width: Width of the image
        image_height: Height of the image (required if show_box_sizes=True)
        yolo_untracked: Optional dict mapping frame_id to list of (box_xyxy, score) for YOLO
        sam3_untracked: Optional dict mapping frame_id to list of (box_xyxy, score) for SAM3
        n_frames: Total number of frames (for x-axis limit)
        title_suffix: Optional suffix to add to title
        show_box_sizes: If True, scale marker sizes based on box area (requires image_height)
    """
    import matplotlib.pyplot as plt
    from torchvision.ops import box_iou as torchvision_box_iou
    import torch

    # Load tracks
    gt_tracks = load_mot_tracks_with_boxes(gt_file)
    pred_tracks = load_mot_tracks_with_boxes(pred_file)

    # Compute angles (and optionally sizes)
    _height = image_height if image_height is not None else image_width
    use_sizes = show_box_sizes and image_height is not None
    if use_sizes:
        gt_angles_sizes = compute_track_angles_with_sizes(gt_tracks, image_width, image_height)
        pred_angles_sizes = compute_track_angles_with_sizes(pred_tracks, image_width, image_height)
        # Extract just angles for compatibility
        gt_angles = {tid: [(f, a) for f, a, _ in data] for tid, data in gt_angles_sizes.items()}
        pred_angles = {tid: [(f, a) for f, a, _ in data] for tid, data in pred_angles_sizes.items()}
    else:
        gt_angles = compute_track_angles(gt_tracks, image_width, _height)
        pred_angles = compute_track_angles(pred_tracks, image_width, _height)
        gt_angles_sizes = None
        pred_angles_sizes = None

    # Generate colors for predicted tracks
    pred_colors = _generate_track_colors(list(pred_tracks.keys()))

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
    
    # Determine x-axis limit
    all_frames = []
    for angles in gt_angles.values():
        all_frames.extend([f for f, _ in angles])
    for angles in pred_angles.values():
        all_frames.extend([f for f, _ in angles])
    if yolo_untracked:
        all_frames.extend(yolo_untracked.keys())
    if sam3_untracked:
        all_frames.extend(sam3_untracked.keys())
    
    max_frame = max(all_frames) if all_frames else 100
    if n_frames:
        max_frame = max(max_frame, n_frames)
    
    # Create the plot with dark theme
    fig, ax = plt.subplots(figsize=(14, 6), facecolor='black')
    ax.set_facecolor('black')
    ax.spines['bottom'].set_color('white')
    ax.spines['top'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['right'].set_color('white')
    ax.tick_params(colors='white', which='both')
    
    legend_handles = []
    legend_labels = []

    # Marker size scaling for box areas
    # Scale normalized area (0-1) to marker sizes (min 10, max 200 points^2)
    min_marker_size = 10
    max_marker_size = 200

    # Plot predicted tracks (solid lines with markers sized by box area)
    pred_line_added = False
    for track_id, angles in pred_angles.items():
        if angles:
            frame_vals, angle_vals = zip(*angles)
            color = tuple(c/255 for c in pred_colors.get(track_id, (0, 255, 0)))

            # Draw the line
            line, = ax.plot(frame_vals, angle_vals, '-', color=color,
                           linewidth=1.5, alpha=0.9)

            # Draw markers (with size based on box area if available)
            if use_sizes and pred_angles_sizes and track_id in pred_angles_sizes:
                sizes_data = pred_angles_sizes[track_id]
                # sizes_data is list of (frame_id, angle, normalized_area)
                norm_areas = [na for _, _, na in sizes_data]
                # Scale to marker sizes (sqrt to make area proportional to visual size)
                marker_sizes = [min_marker_size + (max_marker_size - min_marker_size) * np.sqrt(na * 100)
                               for na in norm_areas]
                # Clip to max
                marker_sizes = [min(s, max_marker_size) for s in marker_sizes]
                ax.scatter(frame_vals, angle_vals, s=marker_sizes, c=[color], marker='s',
                          alpha=0.9, edgecolors='none')
            else:
                ax.scatter(frame_vals, angle_vals, s=16, c=[color], marker='s',
                          alpha=0.9, edgecolors='none')

            # Add one legend entry for pred tracks (first one only, to show the style)
            if not pred_line_added:
                legend_handles.append(line)
                legend_labels.append(f'Pred ({len(pred_tracks)})')
                pred_line_added = True
    
    # Plot GT tracks (dashed lines: green for TP/matched, red for FN/unmatched)
    gt_tp_line_added = False
    gt_fn_line_added = False
    for track_id, angles in gt_angles.items():
        if angles:
            frame_vals, angle_vals = zip(*angles)

            # Color based on whether GT track is matched (TP) or unmatched (FN)
            if track_id in gt_matched:
                color = (0.2, 0.9, 0.2)  # Bright green for TP
                is_tp = True
            else:
                color = (1.0, 0.2, 0.2)  # Bright red for FN
                is_tp = False

            # Draw the dashed line
            line, = ax.plot(frame_vals, angle_vals, '--', color=color,
                           linewidth=2.5, alpha=0.8)

            # Draw circle markers (with size based on box area if available)
            if use_sizes and gt_angles_sizes and track_id in gt_angles_sizes:
                sizes_data = gt_angles_sizes[track_id]
                norm_areas = [na for _, _, na in sizes_data]
                marker_sizes = [min_marker_size + (max_marker_size - min_marker_size) * np.sqrt(na * 100)
                               for na in norm_areas]
                marker_sizes = [min(s, max_marker_size) for s in marker_sizes]
                ax.scatter(frame_vals, angle_vals, s=marker_sizes, c=[color], marker='o',
                          alpha=0.6, edgecolors='white', linewidths=0.5)
            else:
                ax.scatter(frame_vals, angle_vals, s=12, c=[color], marker='o',
                          alpha=0.6, edgecolors='white', linewidths=0.3)

            # Add to legend (only one entry per type)
            if is_tp and not gt_tp_line_added:
                legend_handles.append(line)
                legend_labels.append(f'GT TP ({n_gt_tp})')
                gt_tp_line_added = True
            elif not is_tp and not gt_fn_line_added:
                legend_handles.append(line)
                legend_labels.append(f'GT FN ({n_gt_fn})')
                gt_fn_line_added = True
    
    # Plot YOLO untracked detections (orange x markers)
    n_yolo_untracked = 0
    _height = image_height if image_height is not None else image_width
    if yolo_untracked:
        yolo_frames = []
        yolo_angles = []
        for frame_id, det_list in yolo_untracked.items():
            for box, score in det_list:
                angle = _compute_angle_from_box(box, image_width, _height)
                yolo_frames.append(frame_id)
                yolo_angles.append(angle)

        n_yolo_untracked = len(yolo_frames)
        if yolo_frames:
            scatter_yolo = ax.scatter(yolo_frames, yolo_angles,
                                     marker='x', c='orange', s=20, alpha=0.6)
            legend_handles.append(scatter_yolo)
            legend_labels.append('Untracked YOLO')

    # Plot SAM3 untracked detections (cyan + markers)
    n_sam3_untracked = 0
    if sam3_untracked:
        sam3_frames = []
        sam3_angles = []
        for frame_id, det_list in sam3_untracked.items():
            for box, score in det_list:
                angle = _compute_angle_from_box(box, image_width, _height)
                sam3_frames.append(frame_id)
                sam3_angles.append(angle)
        
        n_sam3_untracked = len(sam3_frames)
        if sam3_frames:
            scatter_sam3 = ax.scatter(sam3_frames, sam3_angles, 
                                     marker='+', c='cyan', s=25, alpha=0.6, linewidths=1.5)
            legend_handles.append(scatter_sam3)
            legend_labels.append('Untracked SAM3')
    
    # Draw center line
    ax.axhline(y=0, color='white', linestyle=':', alpha=0.3, linewidth=1)
    
    ax.set_xlabel('Frame', fontsize=12, color='white')
    ax.set_ylabel('Angle (degrees)', fontsize=12, color='white')
    ax.set_xlim(0, max_frame + 5)
    ax.set_ylim(-95, 95)
    ax.grid(True, alpha=0.2, color='gray')
    
    title = f'Track Angles - {clip_name}'
    if title_suffix:
        title += f' {title_suffix}'
    ax.set_title(title, fontsize=14, color='white')
    
    # Add stats text
    n_gt_tracks = len(gt_tracks)
    n_pred_tracks = len(pred_tracks)
    n_untracked = n_yolo_untracked + n_sam3_untracked
    stats_text = f'GT: {n_gt_tp} TP (green) + {n_gt_fn} FN (red) = {n_gt_tracks} | Pred Tracks: {n_pred_tracks}'
    if n_yolo_untracked > 0 or n_sam3_untracked > 0:
        if n_yolo_untracked > 0 and n_sam3_untracked > 0:
            stats_text += f' | Untracked YOLO: {n_yolo_untracked} | Untracked SAM3: {n_sam3_untracked}'
        elif n_yolo_untracked > 0:
            stats_text += f' | Untracked YOLO: {n_yolo_untracked}'
        else:
            stats_text += f' | Untracked SAM3: {n_sam3_untracked}'
    if use_sizes:
        stats_text += ' | Marker size = box area'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
            color='white', verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.7, edgecolor='gray'))
    
    if legend_handles:
        # Limit legend entries for readability
        max_legend = 12
        if len(legend_handles) > max_legend:
            legend_handles = legend_handles[:max_legend]
            legend_labels = legend_labels[:max_legend]
            legend_labels[-1] = '...'
        
        legend = ax.legend(legend_handles, legend_labels, loc='upper right', fontsize=8,
                          facecolor='black', edgecolor='gray', labelcolor='white')
    
    # Save
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, facecolor='black', edgecolor='none', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"[track angles] Saved track angles plot to {output_path}")


def generate_all_track_angle_plots(
    clips: List[Tuple[str, str]],
    pred_track_dir: str,
    output_dir: str,
    image_width: int,
    image_height: Optional[int] = None,
    yolo_untracked_per_clip: Optional[Dict[str, Dict[int, List[Tuple[np.ndarray, float]]]]] = None,
    sam3_untracked_per_clip: Optional[Dict[str, Dict[int, List[Tuple[np.ndarray, float]]]]] = None,
    show_box_sizes: bool = True,
):
    """
    Generate track angle plots for all clips.

    Args:
        clips: List of (clip_path, gt_annotation_path) tuples
        pred_track_dir: Directory containing prediction MOT files
        output_dir: Directory to save plots
        image_width: Width of the images
        image_height: Height of the images (required if show_box_sizes=True)
        yolo_untracked_per_clip: Dict mapping clip_name to untracked YOLO detections
            (each value is Dict[frame_id, List[(box_xyxy, score)]])
        sam3_untracked_per_clip: Dict mapping clip_name to untracked SAM3 detections
            (each value is Dict[frame_id, List[(box_xyxy, score)]])
        show_box_sizes: If True, scale marker sizes based on box area
    """
    pred_track_dir = Path(pred_track_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for clip_path, gt_file in clips:
        clip_name = Path(clip_path).name
        pred_file = pred_track_dir / f"{clip_name}.txt"
        
        if not pred_file.exists():
            continue
        
        # Count frames for x-axis
        frame_dir = Path(clip_path)
        n_frames = len(list(frame_dir.glob("*.jpg"))) + len(list(frame_dir.glob("*.png")))
        
        output_path = output_dir / f"{clip_name}_angles.png"
        
        # Get untracked detections for this clip
        yolo_untracked = yolo_untracked_per_clip.get(clip_name) if yolo_untracked_per_clip else None
        sam3_untracked = sam3_untracked_per_clip.get(clip_name) if sam3_untracked_per_clip else None
        
        plot_track_angles(
            clip_name=clip_name,
            gt_file=gt_file,
            pred_file=str(pred_file),
            output_path=str(output_path),
            image_width=image_width,
            image_height=image_height,
            yolo_untracked=yolo_untracked,
            sam3_untracked=sam3_untracked,
            n_frames=n_frames,
            show_box_sizes=show_box_sizes,
        )


def compute_global_map(
    clips_data: List[Dict],
    iou_threshold: float = 0.5,
) -> float:
    """
    Compute global mAP across all clips using Pascal VOC style evaluation.

    This pools all predictions and GT boxes globally, sorts by confidence,
    and computes a single precision-recall curve. This is the correct way
    to compute mAP across a dataset (vs averaging per-clip mAPs).

    Args:
        clips_data: List of dicts, each with:
            - 'pred_boxes': List of np.array per frame (xywh format)
            - 'pred_scores': List of np.array per frame
            - 'gt_boxes': List of np.array per frame (xywh format)
        iou_threshold: IoU threshold for matching (default: 0.5)

    Returns:
        Global mAP value
    """
    all_preds = []  # List of (score, is_tp)
    total_gt = 0

    for clip_data in clips_data:
        pred_boxes_list = clip_data['pred_boxes']
        pred_scores_list = clip_data['pred_scores']
        gt_boxes_list = clip_data['gt_boxes']

        for pred_boxes, pred_scores, gt_boxes in zip(pred_boxes_list, pred_scores_list, gt_boxes_list):
            total_gt += len(gt_boxes)

            if len(pred_boxes) == 0:
                continue

            # For each prediction, determine if it's a TP or FP
            gt_matched = [False] * len(gt_boxes)

            # Sort predictions by score (highest first) for greedy matching
            sorted_indices = np.argsort(-pred_scores)

            for pred_idx in sorted_indices:
                pred_box = pred_boxes[pred_idx]
                pred_score = pred_scores[pred_idx]

                best_iou = 0.0
                best_gt_idx = None

                for gt_idx, gt_box in enumerate(gt_boxes):
                    if gt_matched[gt_idx]:
                        continue
                    iou = compute_iou_xywh(pred_box, gt_box)
                    if iou >= iou_threshold and iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx

                if best_gt_idx is not None:
                    all_preds.append((pred_score, True))  # TP
                    gt_matched[best_gt_idx] = True
                else:
                    all_preds.append((pred_score, False))  # FP

    if len(all_preds) == 0 or total_gt == 0:
        return 0.0

    # Sort all predictions globally by score (highest first)
    all_preds.sort(key=lambda x: -x[0])

    # Compute precision and recall at each prediction point
    precisions = []
    recalls = []
    cumulative_tp = 0
    cumulative_fp = 0

    for score, is_tp in all_preds:
        if is_tp:
            cumulative_tp += 1
        else:
            cumulative_fp += 1

        precision = cumulative_tp / (cumulative_tp + cumulative_fp)
        recall = cumulative_tp / total_gt

        precisions.append(precision)
        recalls.append(recall)

    # Interpolate precision (Pascal VOC style)
    precisions = np.array(precisions)
    recalls = np.array(recalls)

    # For each recall level, precision = max(precision at recall >= r)
    precisions_interp = np.zeros_like(precisions)
    max_precision = 0.0
    for i in range(len(precisions) - 1, -1, -1):
        max_precision = max(max_precision, precisions[i])
        precisions_interp[i] = max_precision

    # Compute AP as area under interpolated PR curve
    ap = 0.0
    prev_recall = 0.0
    for i in range(len(recalls)):
        ap += (recalls[i] - prev_recall) * precisions_interp[i]
        prev_recall = recalls[i]

    return ap
