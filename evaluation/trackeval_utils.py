#!/usr/bin/env python3
"""
TrackEval integration utilities for multi-object tracking evaluation.

This module provides:
- run_trackeval: Run TrackEval metrics (HOTA, MOTA, IDF1) on tracked predictions
- Helper functions for computing tracking metrics

Requires TrackEval to be installed or available as a local submodule.
"""
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

# Try to import trackeval, falling back to local submodule if needed
try:
    import trackeval
except ImportError:
    # Try local TrackEval submodule
    trackeval_path = Path(__file__).resolve().parent.parent / "TrackEval"   # TrackEval/ at the repository root
    if trackeval_path.exists():
        sys.path.insert(0, str(trackeval_path))
        try:
            import trackeval
        except ImportError:
            trackeval = None
    else:
        trackeval = None

try:
    import pandas as pd
except ImportError:
    pd = None


def compute_iou_xywh(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute IoU between two boxes in xywh format."""
    x1_1, y1_1 = box1[0], box1[1]
    x2_1, y2_1 = box1[0] + box1[2], box1[1] + box1[3]
    x1_2, y1_2 = box2[0], box2[1]
    x2_2, y2_2 = box2[0] + box2[2], box2[1] + box2[3]
    
    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)
    
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0
    
    inter_area = (xi2 - xi1) * (yi2 - yi1)
    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]
    union_area = area1 + area2 - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


def run_trackeval(
    track_dir: Path,
    frames_dir: Path,
    annos_root: Path,
    domain: str,
    clip_name: Optional[str] = None,
    iou_threshold: float = 0.5,
    verbose: bool = True,
) -> Tuple[Dict, "pd.DataFrame"]:
    """
    Run TrackEval on tracked predictions.
    
    Args:
        track_dir: Directory containing trackeval_mot_results/{domain}/preds/*.txt
        frames_dir: Directory containing frame subdirectories
        annos_root: Directory containing GT annotations ({domain}/{clip_name}/gt.txt)
        domain: Domain name (e.g., 'kenai-channel')
        clip_name: Optional single clip to evaluate (None = all clips)
        iou_threshold: IoU threshold for metrics (default: 0.5)
        verbose: Print debug information
    
    Returns:
        overall_metrics: Dict with HOTA, MOTA, IDF1 averaged
        per_sequence_df: DataFrame with per-sequence metrics
    """
    if trackeval is None:
        print("[trackeval] ERROR: trackeval not available. Install with: pip install trackeval")
        if pd is None:
            return {}, None
        return {}, pd.DataFrame()
    
    if pd is None:
        print("[trackeval] WARNING: pandas not available, returning empty DataFrame")
    
    track_dir = Path(track_dir)
    frames_dir = Path(frames_dir)
    annos_root = Path(annos_root)
    
    # Get sequence info
    gt_folder = annos_root / domain
    pred_folder = track_dir / domain / 'preds'
    
    if verbose:
        print(f"[trackeval] Running tracking evaluation...")
        print(f"[trackeval] GT folder: {gt_folder} (exists: {gt_folder.exists()})")
        print(f"[trackeval] Pred folder: {pred_folder} (exists: {pred_folder.exists()})")
        if clip_name:
            print(f"[trackeval] Evaluating single clip: {clip_name}")
    
    seq_info = {}
    checked_seqs = 0
    
    # If clip_name is specified, only check that clip
    if clip_name:
        seq_dirs_to_check = [gt_folder / clip_name] if (gt_folder / clip_name).exists() else []
    else:
        seq_dirs_to_check = list(gt_folder.iterdir()) if gt_folder.exists() else []
    
    for seq_dir in seq_dirs_to_check:
        if not seq_dir.is_dir():
            continue
        checked_seqs += 1
        gt_file = seq_dir / "gt.txt"
        pred_file = pred_folder / f"{seq_dir.name}.txt"
        
        # Debug output
        if verbose and (clip_name or checked_seqs <= 3):
            print(f"[trackeval]   Checking {seq_dir.name}:")
            print(f"[trackeval]     GT file: {gt_file} (exists: {gt_file.exists()})")
            print(f"[trackeval]     Pred file: {pred_file} (exists: {pred_file.exists()})")
        
        if gt_file.exists() and pred_file.exists():
            frame_dir = frames_dir / domain / seq_dir.name
            if frame_dir.exists():
                n_frames = len(list(frame_dir.glob("*.jpg"))) + len(list(frame_dir.glob("*.png")))
                seq_info[seq_dir.name] = n_frames
                if verbose and (clip_name or checked_seqs <= 3):
                    print(f"[trackeval]     Frame dir: {frame_dir} ({n_frames} frames) -> ADDED")
    
    if verbose:
        print(f"[trackeval] Checked {checked_seqs} sequences, found {len(seq_info)} with GT+pred+frames")
    
    if not seq_info:
        print(f"[trackeval] No sequences found for domain {domain}")
        if pred_folder.exists():
            pred_files = list(pred_folder.glob("*.txt"))
            print(f"[trackeval] Pred folder contains {len(pred_files)} files")
        if pd is None:
            return {}, None
        return {}, pd.DataFrame()
    
    # Debug: Print sample boxes and compute IoU
    if verbose:
        _debug_sample_boxes(gt_folder, pred_folder, list(seq_info.keys())[:1])
    
    # Configure dataset (matching MOTChallenge format)
    dataset_config = {
        'SEQ_INFO': seq_info,
        'SPLIT_TO_EVAL': domain,
        'GT_FOLDER': str(gt_folder),
        'TRACKERS_FOLDER': str(track_dir),
        'TRACKERS_TO_EVAL': [domain],
        'OUTPUT_FOLDER': None,
        'TRACKER_SUB_FOLDER': 'preds',
        'SKIP_SPLIT_FOL': True,
        'TRACKER_LOC_FORMAT': '{trackers_folder}/{tracker}/preds/{seq}.txt',
        'GT_LOC_FORMAT': '{gt_folder}/{seq}/gt.txt',
        'DO_PREPROC': False,
        'PRINT_CONFIG': verbose,
    }
    
    if verbose:
        print(f"[trackeval] Dataset config:")
        print(f"[trackeval]   GT_FOLDER: {dataset_config['GT_FOLDER']}")
        print(f"[trackeval]   TRACKERS_FOLDER: {dataset_config['TRACKERS_FOLDER']}")
        print(f"[trackeval]   SEQ_INFO: {seq_info}")
    
    dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
    
    # Configure evaluator
    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config['DISPLAY_LESS_PROGRESS'] = True
    eval_config['TIME_PROGRESS'] = False
    eval_config['USE_PARALLEL'] = False
    eval_config['NUM_PARALLEL_CORES'] = 1
    eval_config['PRINT_ONLY_COMBINED'] = False
    eval_config['PRINT_RESULTS'] = verbose
    eval_config['PRINT_CONFIG'] = verbose
    
    evaluator = trackeval.Evaluator(eval_config)
    
    # Metrics to compute
    metrics_dict = {
        'METRICS': ['HOTA', 'CLEAR', 'Identity'],
        'THRESHOLD': iou_threshold,
        'PRINT_CONFIG': verbose,
    }
    metrics_list = [
        trackeval.metrics.HOTA(metrics_dict),
        trackeval.metrics.CLEAR(metrics_dict),
        trackeval.metrics.Identity(metrics_dict),
    ]
    
    try:
        raw_results, messages = evaluator.evaluate([dataset], metrics_list)
    except Exception as e:
        print(f"[trackeval] Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        if pd is None:
            return {}, None
        return {}, pd.DataFrame()
    
    # Extract results
    overall_metrics = {}
    per_seq_data = []
    
    dataset_results = raw_results.get('MotChallenge2DBox', {})
    tracker_results = dataset_results.get(domain, {})
    
    if verbose:
        print(f"\n[trackeval] Results structure:")
        print(f"[trackeval]   Available datasets: {list(raw_results.keys())}")
        print(f"[trackeval]   Available trackers: {list(dataset_results.keys())}")
        print(f"[trackeval]   Available sequences: {list(tracker_results.keys())}")
    
    for seq_name, seq_results in tracker_results.items():
        pedestrian_results = seq_results.get('pedestrian', seq_results)
        
        hota_data = pedestrian_results.get('HOTA', {})
        clear_data = pedestrian_results.get('CLEAR', {})
        identity_data = pedestrian_results.get('Identity', {})
        
        hota_scores = hota_data.get('HOTA', [0])
        hota_mean = float(np.mean(hota_scores)) if len(hota_scores) > 0 else 0.0
        hota_min_thresh = float(hota_scores[0]) if len(hota_scores) > 0 else 0.0
        
        mota_score = float(clear_data.get('MOTA', 0))
        idf1_score = float(identity_data.get('IDF1', 0))
        
        if seq_name == 'COMBINED_SEQ':
            overall_metrics['HOTA'] = hota_mean
            overall_metrics['HOTA_min_thresh'] = hota_min_thresh
            overall_metrics['MOTA'] = mota_score
            overall_metrics['IDF1'] = idf1_score
            if verbose:
                print(f"\n[trackeval] Combined results:")
                print(f"[trackeval]   HOTA (mean): {hota_mean:.4f}")
                print(f"[trackeval]   HOTA (min thresh): {hota_min_thresh:.4f}")
                print(f"[trackeval]   MOTA: {mota_score:.4f}")
                print(f"[trackeval]   IDF1: {idf1_score:.4f}")
        else:
            per_seq_data.append({
                'sequence': seq_name,
                'HOTA': hota_mean,
                'HOTA_min_thresh': hota_min_thresh,
                'MOTA': mota_score,
                'IDF1': idf1_score,
            })
            if verbose:
                print(f"[trackeval] Sequence {seq_name}: HOTA={hota_mean:.4f}, MOTA={mota_score:.4f}, IDF1={idf1_score:.4f}")
    
    if pd is not None:
        per_seq_df = pd.DataFrame(per_seq_data)
    else:
        per_seq_df = None
    
    return overall_metrics, per_seq_df


def _debug_sample_boxes(gt_folder: Path, pred_folder: Path, seq_names: list):
    """Debug helper to print sample boxes and compute IoU."""
    for seq_name in seq_names:
        gt_file = gt_folder / seq_name / "gt.txt"
        pred_file = pred_folder / f"{seq_name}.txt"
        print(f"\n[trackeval debug] Comparing boxes for {seq_name}:")
        
        gt_boxes_by_frame = {}
        pred_boxes_by_frame = {}
        
        if gt_file.exists():
            with open(gt_file, 'r') as f:
                gt_lines = f.readlines()
            print(f"  GT (first 3 lines of {len(gt_lines)} total):")
            for line in gt_lines[:3]:
                print(f"    {line.strip()}")
            for line in gt_lines:
                parts = line.strip().split(',')
                if len(parts) >= 6:
                    frame_id = int(parts[0])
                    x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                    if frame_id not in gt_boxes_by_frame:
                        gt_boxes_by_frame[frame_id] = []
                    gt_boxes_by_frame[frame_id].append((x, y, w, h))
        
        if pred_file.exists():
            with open(pred_file, 'r') as f:
                pred_lines = f.readlines()
            print(f"  Predictions (first 3 lines of {len(pred_lines)} total):")
            for line in pred_lines[:3]:
                print(f"    {line.strip()}")
            for line in pred_lines:
                parts = line.strip().split(',')
                if len(parts) >= 6:
                    frame_id = int(parts[0])
                    x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                    if frame_id not in pred_boxes_by_frame:
                        pred_boxes_by_frame[frame_id] = []
                    pred_boxes_by_frame[frame_id].append((x, y, w, h))
        
        # Compute sample IoUs
        common_frames = set(gt_boxes_by_frame.keys()) & set(pred_boxes_by_frame.keys())
        if common_frames:
            sample_frame = min(common_frames)
            gt_box = gt_boxes_by_frame[sample_frame][0]
            pred_box = pred_boxes_by_frame[sample_frame][0]
            sample_iou = compute_iou_xywh(np.array(gt_box), np.array(pred_box))
            print(f"  Sample IoU for frame {sample_frame}:")
            print(f"    GT box (xywh): {gt_box}")
            print(f"    Pred box (xywh): {pred_box}")
            print(f"    IoU: {sample_iou:.4f}")
            if sample_iou < 0.5:
                print(f"    WARNING: IoU < 0.5, boxes may not match!")
        else:
            gt_frames = list(gt_boxes_by_frame.keys())[:5]
            pred_frames = list(pred_boxes_by_frame.keys())[:5]
            print(f"  WARNING: No common frames between GT ({gt_frames}) and Pred ({pred_frames})")


def count_gt_tracks(annotation_file: Path) -> int:
    """Count unique track IDs in GT annotation file."""
    annotation_file = Path(annotation_file)
    track_ids = set()
    if annotation_file.exists():
        with open(annotation_file) as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 2:
                    try:
                        track_ids.add(int(parts[1]))
                    except ValueError:
                        continue
    return len(track_ids)


def count_pred_tracks(pred_file: Path) -> int:
    """Count unique track IDs in prediction file."""
    pred_file = Path(pred_file)
    track_ids = set()
    if pred_file.exists():
        with open(pred_file) as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 2:
                    try:
                        track_ids.add(int(parts[1]))
                    except ValueError:
                        continue
    return len(track_ids)


def compute_count_error(
    gt_file: Path,
    pred_file: Path,
) -> Dict[str, int]:
    """
    Compute count error between GT and prediction MOT files.
    
    Args:
        gt_file: Path to GT annotation file
        pred_file: Path to prediction file
    
    Returns:
        Dict with gt_count, pred_count, net_error
    """
    gt_count = count_gt_tracks(gt_file)
    pred_count = count_pred_tracks(pred_file)
    
    return {
        'gt_count': gt_count,
        'pred_count': pred_count,
        'net_error': pred_count - gt_count,
    }
