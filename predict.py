#!/usr/bin/env python3
"""
Unified prediction script for fish tracking.

Supports multiple model types (SAM3, SAM3+LoRA, YOLO, Faster R-CNN) and runs
detection + tracking.

Usage:
    # SAM3 base model
    python predict.py \
        --model-type sam3 \
        --domain kenai-channel \
        --video-root $DATA_ROOT/flappy_fish_sonarish_mot/frames \
        --annotations-root $DATA_ROOT/flappy_fish_sonarish_mot/annotations \
        --output-dir ./predictions \
        --compute-metrics

    # SAM3 with LoRA
    python predict.py \
        --model-type sam3-lora \
        --checkpoint ./sam3_finetune_lora/checkpoint_epoch_10.pt \
        --domain kenai-channel \
        --video-root $DATA_ROOT/flappy_fish_sonarish_mot/frames \
        --annotations-root $DATA_ROOT/flappy_fish_sonarish_mot/annotations \
        --output-dir ./predictions \
        --compute-metrics

    # YOLO model
    python predict.py \
        --model-type yolo \
        --checkpoint ./yolo_train/best.pt \
        --domain kenai-channel \
        --video-root $DATA_ROOT/flappy_fish_sonarish_mot/frames \
        --annotations-root $DATA_ROOT/flappy_fish_sonarish_mot/annotations \
        --output-dir ./predictions \
        --compute-metrics

    # Single clip inference
    python predict.py \
        --model-type sam3-lora \
        --checkpoint ./sam3_finetune_lora/checkpoint_epoch_10.pt \
        --domain kenai-channel \
        --video-root $DATA_ROOT/flappy_fish_sonarish_mot/frames \
        --annotations-root $DATA_ROOT/flappy_fish_sonarish_mot/annotations \
        --output-dir ./predictions \
        --clip-name 2018-08-16-JD228_Channel_Stratum1_Set1_CH_2018-08-16_060006_532_732 \
        --compute-metrics
"""

import argparse
import json
import os
import sys
import warnings
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

# Suppress warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# Add SAM3 to path
PROJECT_ROOT = Path(__file__).resolve().parent
SAM3_ROOT = PROJECT_ROOT / "sam3"
if str(SAM3_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM3_ROOT))

# Load box_ops directly from file to avoid triggering sam3/__init__.py
# (which imports huggingface_hub, iopath, etc. not needed for DETR)
import importlib.util as _ilu
_box_ops_path = SAM3_ROOT / "sam3" / "model" / "box_ops.py"
if not _box_ops_path.exists():  # SAM3 checkout is optional; use the equivalent local box_ops.py
    _box_ops_path = PROJECT_ROOT / "box_ops.py"
_box_ops_spec = _ilu.spec_from_file_location("box_ops", _box_ops_path)
_box_ops = _ilu.module_from_spec(_box_ops_spec)
_box_ops_spec.loader.exec_module(_box_ops)
box_cxcywh_to_xyxy = _box_ops.box_cxcywh_to_xyxy


def _lazy_build_sam3_video_model(*args, **kwargs):
    from sam3.model_builder import build_sam3_video_model
    return build_sam3_video_model(*args, **kwargs)


# Tracking and evaluation imports
from tracker.tracking_utils import TrackManager, KalmanBoxTracker, save_tracks_to_mot
from evaluation.eval_utils import compute_clip_tracking_metrics_from_mot, compute_clip_maps, compute_global_map

try:
    from sam3_native_tracker import SAM3NativeTracker
except ImportError:
    SAM3NativeTracker = None
try:
    from sam3_memory_tracker_eval import SAM3MemoryTrackerEval
except ImportError:
    SAM3MemoryTrackerEval = None

# Diagnostic imports from training script (optional — not available in DDT env)
try:
    from detector_adapt_train import (
        get_tracker_params_for_epoch,
        save_diagnostic_frame,
        save_diagnostic_clip,
        compute_clip_tracking_metrics,
        save_track_angles_plot,
        DiagnosticCollector,
        save_all_diagnostics,
        _draw_dashed_rectangle,
        load_mot_annotations as load_mot_annotations_retrain,
    )
    HAS_DIAGNOSTICS = True
except ImportError:
    HAS_DIAGNOSTICS = False
    try:
        from detector_adapt_train import (
            compute_clip_tracking_metrics,
            get_tracker_params_for_epoch,
        )
    except ImportError:
        compute_clip_tracking_metrics = None
        get_tracker_params_for_epoch = None

# Try to import ultralytics YOLO
try:
    from ultralytics import YOLO
    HAS_ULTRALYTICS = True
except ImportError:
    HAS_ULTRALYTICS = False
    YOLO = None


# =============================================================================
# Utility Functions
# =============================================================================

def ensure_dir(p: str):
    """Create directory if it doesn't exist."""
    os.makedirs(p, exist_ok=True)


def list_clip_dirs(domain_dir: Path) -> List[Path]:
    """List all clip directories in a domain directory."""
    return sorted([d for d in domain_dir.iterdir() if d.is_dir()])


def load_mot_annotations(gt_path: Path) -> Dict[int, List[Tuple[np.ndarray, int]]]:
    """
    Load MOT annotations from gt.txt file.

    Returns:
        Dict mapping frame_idx (0-indexed) to list of (box_xyxy, track_id) tuples
    """
    annotations = {}
    if not gt_path.exists():
        return annotations

    with open(gt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(',')
            if len(parts) >= 6:
                frame_idx = int(parts[0]) - 1  # Convert to 0-indexed
                track_id = int(parts[1])
                x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                # Convert xywh to xyxy
                box_xyxy = np.array([x, y, x + w, y + h])
                if frame_idx not in annotations:
                    annotations[frame_idx] = []
                annotations[frame_idx].append((box_xyxy, track_id))

    return annotations


def get_fish_count_from_mot(
    gt_path: Path,
    max_frames: Optional[int] = None,
    frame_offset: int = 0,
) -> int:
    """
    Count unique track IDs in MOT file within frame range.

    Args:
        gt_path: Path to gt.txt file
        max_frames: Maximum number of frames to consider (None = all)
        frame_offset: Frame offset to apply (0-indexed)

    Returns:
        Number of unique track IDs
    """
    track_ids = set()
    if not gt_path.exists():
        return 0

    with open(gt_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 2:
                try:
                    frame_idx = int(parts[0]) - 1  # Convert to 0-indexed
                    track_id = int(parts[1])

                    # Apply frame filtering
                    if max_frames is not None:
                        if frame_idx < frame_offset or frame_idx >= frame_offset + max_frames:
                            continue

                    track_ids.add(track_id)
                except ValueError:
                    continue

    return len(track_ids)


def get_first_track_frame(gt_path: Path) -> Optional[int]:
    """Get the first frame (0-indexed) that contains a GT track, or None."""
    if not gt_path.exists():
        return None
    first_frame = None
    with open(gt_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 2:
                try:
                    frame_idx = int(parts[0]) - 1  # Convert to 0-indexed
                except ValueError:
                    continue
                if first_frame is None or frame_idx < first_frame:
                    first_frame = frame_idx
    return first_frame


def compute_auto_frame_offset(
    gt_path: Path,
    frames_before: int,
    max_frames: Optional[int],
    total_frames: int,
) -> int:
    """Frame offset starting N frames before the first GT track.

    Same semantics as detector_adapt_train.compute_auto_frame_offset so
    eval windows match the trainer's --auto-frame-offset windows.
    """
    first_track_frame = get_first_track_frame(gt_path)
    if first_track_frame is None:
        return 0
    offset = max(0, first_track_frame - frames_before)
    if max_frames is not None and offset + max_frames > total_frames:
        offset = max(0, total_frames - max_frames)
    return offset


def load_clip_frames(
    clip_dir: Path,
    image_size: int,
    max_frames: Optional[int] = None,
    frame_offset: int = 0,
    resize_mode: str = "square",
) -> Tuple[torch.Tensor, int, Tuple[int, int], Tuple[int, int]]:
    """
    Load frames from a clip directory.

    Args:
        clip_dir: Path to clip directory
        image_size: Target image size
        max_frames: Maximum number of frames to load (None = all)
        frame_offset: Frame offset to start from
        resize_mode: How to resize frames:
            - "square": Resize to (image_size, image_size) - default, for SAM3
            - "longest": Resize longest side to image_size, preserve aspect ratio - CFC paper style
            - "none": No resizing, use original frames - for YOLO with internal resize

    Returns:
        (frames_tensor, actual_offset, original_size, inference_size)
        - frames_tensor: [T, 3, H, W] tensor of frames
        - actual_offset: Actual frame offset used
        - original_size: (width, height) of original frames
        - inference_size: (width, height) of frames after resizing
    """
    from PIL import Image
    import torchvision.transforms as T

    # Get sorted frame files
    jpg_files = sorted(clip_dir.glob("*.jpg"), key=lambda x: int(x.stem))
    png_files = sorted(clip_dir.glob("*.png"), key=lambda x: int(x.stem))
    frame_files = sorted(jpg_files + png_files, key=lambda x: int(x.stem))

    if not frame_files:
        raise ValueError(f"No frames found in {clip_dir}")

    # Apply frame offset
    actual_offset = min(frame_offset, len(frame_files) - 1)
    frame_files = frame_files[actual_offset:]

    # Apply max_frames limit
    if max_frames is not None:
        frame_files = frame_files[:max_frames]

    # Load first frame to get original size
    first_frame = Image.open(frame_files[0]).convert('RGB')
    original_size = first_frame.size  # (width, height)
    orig_w, orig_h = original_size

    # Create transform based on resize_mode
    if resize_mode == "square":
        # SAM3 style: force square
        transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
        ])
        inference_size = (image_size, image_size)
    elif resize_mode == "longest":
        # CFC paper style: resize longest side, preserve aspect ratio
        if orig_w >= orig_h:
            new_w = image_size
            new_h = int(orig_h * image_size / orig_w)
        else:
            new_h = image_size
            new_w = int(orig_w * image_size / orig_h)
        transform = T.Compose([
            T.Resize((new_h, new_w)),
            T.ToTensor(),
        ])
        inference_size = (new_w, new_h)
    elif resize_mode == "none":
        # No resizing - use original size
        transform = T.ToTensor()
        inference_size = original_size
    else:
        raise ValueError(f"Unknown resize_mode: {resize_mode}")

    # Load all frames
    frames = []
    for frame_file in frame_files:
        frame = Image.open(frame_file).convert('RGB')
        frame = transform(frame)
        frames.append(frame)

    frames = torch.stack(frames)

    return frames, actual_offset, original_size, inference_size


# =============================================================================
# LoRA Utilities (for SAM3-LoRA)
# =============================================================================

class LoRALinear(torch.nn.Module):
    """LoRA adapter for linear layers."""
    def __init__(self, original_layer: torch.nn.Linear, rank: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.original_layer = original_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        self.in_features = original_layer.in_features
        self.out_features = original_layer.out_features

        device = original_layer.weight.device
        dtype = original_layer.weight.dtype
        self.lora_A = torch.nn.Parameter(torch.zeros(rank, self.in_features, device=device, dtype=dtype))
        self.lora_B = torch.nn.Parameter(torch.zeros(self.out_features, rank, device=device, dtype=dtype))
        torch.nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

        self.dropout = torch.nn.Dropout(dropout) if dropout > 0 else torch.nn.Identity()

        # Freeze original layer
        original_layer.weight.requires_grad = False
        if original_layer.bias is not None:
            original_layer.bias.requires_grad = False

    @property
    def weight(self) -> torch.Tensor:
        return self.original_layer.weight

    @property
    def bias(self):
        return self.original_layer.bias

    def forward(self, x):
        original_out = self.original_layer(x)
        lora_out = self.dropout(x)
        lora_out = torch.nn.functional.linear(
            torch.nn.functional.linear(lora_out, self.lora_A),
            self.lora_B
        )
        return original_out + lora_out * self.scaling


def inject_lora_into_model(
    model,
    rank: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
    target_modules: List[str] = None,
) -> Dict[str, LoRALinear]:
    """
    Inject LoRA adapters into model's linear layers.

    Args:
        model: Model to inject LoRA into
        rank: LoRA rank
        alpha: LoRA alpha (scaling factor)
        dropout: LoRA dropout
        target_modules: List of module name patterns to inject LoRA into

    Returns:
        Dict mapping module paths to LoRA modules
    """
    if target_modules is None:
        target_modules = [
            "out_proj", "q_proj", "k_proj", "v_proj",
            "self_attn", "cross_attn", "attn",
            "linear1", "linear2", "lin1", "lin2",
            "mlp", "fc1", "fc2", "c_fc", "c_proj",
        ]

    lora_modules = {}

    def should_inject(name: str) -> bool:
        """Check if module name matches any target pattern."""
        return any(pattern in name for pattern in target_modules)

    def inject_recursive(parent_module, parent_name=""):
        """Recursively inject LoRA into linear layers."""
        for name, child in parent_module.named_children():
            full_name = f"{parent_name}.{name}" if parent_name else name

            if isinstance(child, torch.nn.Linear) and should_inject(full_name):
                # Replace with LoRA adapter
                lora_layer = LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout)
                setattr(parent_module, name, lora_layer)
                lora_modules[full_name] = lora_layer
            else:
                # Recurse into child modules
                inject_recursive(child, full_name)

    inject_recursive(model)
    return lora_modules


def load_lora_checkpoint(
    model,
    lora_modules: Dict[str, LoRALinear],
    checkpoint_path: str,
) -> Dict:
    """
    Load LoRA weights from checkpoint.

    Supports both checkpoint formats:
    - Nested: lora_state_dict[name] = {"lora_A": tensor, "lora_B": tensor}
    - Flat:   lora_state_dict["name.lora_A"] = tensor, lora_state_dict["name.lora_B"] = tensor

    Args:
        model: Model with LoRA adapters injected
        lora_modules: Dict of LoRA modules
        checkpoint_path: Path to checkpoint file

    Returns:
        Checkpoint metadata
    """
    # weights_only=False is required: trainer checkpoints carry vars(args) and
    # the frozen_pseudo_cache with numpy arrays, which the
    # torch>=2.6 weights_only default refuses to unpickle.
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    except TypeError:  # older torch without the kwarg
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

    if 'lora_state_dict' not in checkpoint:
        print("  Warning: No 'lora_state_dict' key found in checkpoint")
        return {'epoch': checkpoint.get('epoch', 'unknown'), 'loss': checkpoint.get('loss', 'unknown')}

    raw_state = checkpoint['lora_state_dict']

    # Detect format: flat ("name.lora_A" keys) vs nested (name -> {lora_A, lora_B})
    sample_key = next(iter(raw_state.keys()), "")
    is_flat = sample_key.endswith('.lora_A') or sample_key.endswith('.lora_B')

    if is_flat:
        # Convert flat -> nested
        nested_state: Dict[str, Dict[str, torch.Tensor]] = {}
        for key, tensor in raw_state.items():
            if key.endswith('.lora_A'):
                base = key[:-7]
                nested_state.setdefault(base, {})['lora_A'] = tensor
            elif key.endswith('.lora_B'):
                base = key[:-7]
                nested_state.setdefault(base, {})['lora_B'] = tensor
    else:
        nested_state = raw_state

    loaded_count = 0
    for name, module in lora_modules.items():
        if name in nested_state:
            entry = nested_state[name]
            module.lora_A.data.copy_(entry['lora_A'])
            module.lora_B.data.copy_(entry['lora_B'])
            loaded_count += 1

    print(f"  Loaded {loaded_count}/{len(nested_state)} LoRA layers from checkpoint")
    if loaded_count == 0:
        print(f"  WARNING: No LoRA weights loaded! Check checkpoint format.")
        print(f"    Checkpoint layers (sample): {list(nested_state.keys())[:3]}")
        print(f"    Injected modules (sample):  {list(lora_modules.keys())[:3]}")
    elif loaded_count < len(nested_state):
        ckpt_keys = set(nested_state.keys())
        model_keys = set(lora_modules.keys())
        missing_in_model = ckpt_keys - model_keys
        if missing_in_model:
            print(f"  Note: {len(missing_in_model)} checkpoint layers not found in model")

    # Surface the prompt the LoRA was trained with, so the caller can auto-apply
    # it. Without this the auto-apply guard downstream is dead code and every
    # sam3-lora run silently falls back to the default prompt "sonarfish" -- which
    # produced ZERO detections from a correctly-trained SpotGEOv2 model (trained
    # with prompt "dot") and looked like a broken checkpoint. SAM3 is
    # prompt-conditioned, so a prompt mismatch fails silently rather than loudly.
    # Different training scripts record it in different places, so check both.
    text_prompt = None
    for holder in (checkpoint.get('metadata'), checkpoint.get('args')):
        if holder is None:
            continue
        value = (holder.get('text_prompt') if isinstance(holder, dict)
                 else getattr(holder, 'text_prompt', None))
        if value:
            text_prompt = value
            break

    meta = {
        'epoch': checkpoint.get('epoch', 'unknown'),
        'loss': checkpoint.get('loss', 'unknown'),
    }
    if text_prompt:
        meta['text_prompt'] = text_prompt
    return meta


# =============================================================================
# Model Detection Wrappers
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
        conf_threshold: float = 0.3,
        debug: bool = False,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Run SAM3 inference on frames.

        Args:
            frames: [T, 3, H, W] tensor of frames
            text_prompt: Text prompt for detection
            conf_threshold: Confidence threshold
            debug: Print debug info

        Returns:
            List of (boxes_cxcywh, scores) tuples for each frame
        """
        from sam3.model.data_misc import FindStage
        from sam3.model.geometry_encoders import Prompt

        results = []
        T = frames.shape[0]
        detector = self.model.detector

        # Process frames in batches to save memory
        batch_size = 4
        for batch_start in range(0, T, batch_size):
            batch_end = min(batch_start + batch_size, T)
            batch_frames = frames[batch_start:batch_end].to(self.device)
            B = batch_frames.shape[0]

            # Forward through backbone
            backbone_out = detector.backbone(batch_frames, [text_prompt] * B)

            # Determine backbone output device and fix mismatches
            backbone_device = self.device
            if isinstance(backbone_out, dict):
                if 'vision_pos_enc' in backbone_out and backbone_out['vision_pos_enc']:
                    backbone_device = backbone_out['vision_pos_enc'][0].device
                elif 'backbone_fpn' in backbone_out and backbone_out['backbone_fpn']:
                    backbone_device = backbone_out['backbone_fpn'][0].device
                elif 'vision_features' in backbone_out:
                    backbone_device = backbone_out['vision_features'].device

            if backbone_device != self.device:
                backbone_out = self._move_dict_to_device(backbone_out, self.device)
                backbone_device = self.device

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

            prompt, prompt_mask, backbone_out = detector._encode_prompt(
                backbone_out, find_input, geometric_prompt
            )

            backbone_out, encoder_out, _ = detector._run_encoder(
                backbone_out, find_input, prompt, prompt_mask
            )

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

            pred_logits = out["pred_logits"].to(self.device)
            pred_boxes = out["pred_boxes"].to(self.device)

            for i in range(B):
                scores = torch.sigmoid(pred_logits[i].squeeze(-1))
                mask = scores >= conf_threshold
                if mask.any():
                    filtered_boxes = pred_boxes[i, mask]
                    filtered_scores = scores[mask]
                    results.append((filtered_boxes, filtered_scores))
                else:
                    results.append((
                        torch.empty(0, 4, device=self.device),
                        torch.empty(0, device=self.device),
                    ))

            del batch_frames, backbone_out, encoder_out, out

        return results


def _load_bgr_hwc_uint8(path: Path) -> np.ndarray:
    """Load image as H×W×3 uint8 BGR using Pillow.

    Ultralytics' path-based loading uses OpenCV, which can fail on some PNGs
    (e.g. libpng \"bad parameters to zlib\") while Pillow often succeeds.

    IMPORTANT: YOLO expects BGR format (OpenCV convention), so we convert
    from PIL's RGB to BGR.
    """
    from PIL import Image

    with Image.open(path) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return rgb[:, :, ::-1]  # RGB -> BGR


class YOLODetector:
    """Wrapper for YOLO model inference."""
    def __init__(self, model, device: str = "cuda", image_size: int = 896, max_det: int = 300):
        self.model = model
        self.device = device
        self.image_size = image_size
        # Ultralytics' default cap (300) truncates dense frames (VISO holds up to ~300 GT boxes per frame
        # and the score-0.001 dumps need more); --yolo-max-det raises it, default unchanged.
        self.max_det = max_det

    @torch.no_grad()
    def inference_from_paths(
        self,
        frame_paths: List[Path],
        conf_threshold: float = 0.3,
        debug: bool = False,
    ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], Tuple[int, int]]:
        """
        Run YOLO inference on frame files.

        Frames are read with Pillow then passed as numpy arrays so Ultralytics does not
        use OpenCV on paths (avoids libpng/zlib errors on some PNG encodings).
        YOLO handles resizing internally and returns boxes in original image coordinates.

        Args:
            frame_paths: List of paths to frame images
            conf_threshold: Confidence threshold
            debug: Print debug info

        Returns:
            (results, original_size) where:
            - results: List of (boxes_cxcywh_normalized, scores) tuples for each frame
            - original_size: (width, height) of original images
        """
        results = []
        original_size = None

        for i, frame_path in enumerate(frame_paths):
            frame_bgr = _load_bgr_hwc_uint8(frame_path)
            if original_size is None:
                h, w = frame_bgr.shape[:2]
                original_size = (w, h)

            yolo_results = self.model(
                frame_bgr,
                imgsz=self.image_size,
                conf=conf_threshold,
                iou=0.25,
                max_det=self.max_det,
                verbose=False,
            )

            # Extract boxes and scores (YOLO returns boxes in original image coordinates)
            if len(yolo_results) > 0 and len(yolo_results[0].boxes) > 0:
                boxes_xyxy = yolo_results[0].boxes.xyxy.cpu()  # [N, 4] in original coords
                scores = yolo_results[0].boxes.conf.cpu()  # [N]

                # DEBUG: Print YOLO output coordinate range (first frame only)
                if debug and i == 0 and len(boxes_xyxy) > 0:
                    print(f"  [DEBUG] Original image size: {original_size}")
                    print(f"  [DEBUG] YOLO imgsz: {self.image_size}")
                    print(f"  [DEBUG] YOLO boxes_xyxy range: x=[{boxes_xyxy[:,0].min():.1f}, {boxes_xyxy[:,2].max():.1f}], y=[{boxes_xyxy[:,1].min():.1f}, {boxes_xyxy[:,3].max():.1f}]")
                    print(f"  [DEBUG] YOLO num detections: {len(boxes_xyxy)}, scores: [{scores.min():.3f}, {scores.max():.3f}]")

                # Convert xyxy to cxcywh (normalized to [0, 1] based on original image size)
                W, H = original_size  # width, height
                boxes_cxcywh = torch.zeros_like(boxes_xyxy)
                boxes_cxcywh[:, 0] = (boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) / 2 / W  # cx
                boxes_cxcywh[:, 1] = (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) / 2 / H  # cy
                boxes_cxcywh[:, 2] = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) / W  # w
                boxes_cxcywh[:, 3] = (boxes_xyxy[:, 3] - boxes_xyxy[:, 1]) / H  # h
            else:
                boxes_cxcywh = torch.zeros((0, 4))
                scores = torch.zeros((0,))

            results.append((boxes_cxcywh, scores))

        return results, original_size

    @torch.no_grad()
    def inference(
        self,
        frames: torch.Tensor,
        text_prompt: str = None,  # Not used for YOLO
        conf_threshold: float = 0.3,
        debug: bool = False,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Run YOLO inference on pre-loaded frames (legacy method for SAM3 compatibility).

        Note: For YOLO, prefer inference_from_paths() which matches eval_yolo_checkpoint.py.

        Args:
            frames: [T, 3, H, W] tensor of frames
            text_prompt: Unused for YOLO
            conf_threshold: Confidence threshold
            debug: Print debug info

        Returns:
            List of (boxes_cxcywh, scores) tuples for each frame
        """
        results = []
        T = frames.shape[0]

        # YOLO expects numpy arrays or PIL images
        # Convert frames to numpy arrays [H, W, 3]
        for i in range(T):
            frame = frames[i].cpu().numpy()  # [3, H, W]
            frame = np.transpose(frame, (1, 2, 0))  # [H, W, 3]
            frame = (frame * 255).astype(np.uint8)

            # Run YOLO inference with NMS and imgsz for consistent behavior
            yolo_results = self.model(frame, imgsz=self.image_size, conf=conf_threshold, iou=0.25, max_det=self.max_det, verbose=False)

            # Extract boxes and scores
            if len(yolo_results) > 0 and len(yolo_results[0].boxes) > 0:
                boxes_xyxy = yolo_results[0].boxes.xyxy.cpu()  # [N, 4]
                scores = yolo_results[0].boxes.conf.cpu()  # [N]

                # DEBUG: Print YOLO output coordinate range (first frame only)
                if debug and i == 0 and len(boxes_xyxy) > 0:
                    print(f"  [DEBUG] Frame shape: {frame.shape}")
                    print(f"  [DEBUG] YOLO raw boxes_xyxy range: x=[{boxes_xyxy[:,0].min():.1f}, {boxes_xyxy[:,2].max():.1f}], y=[{boxes_xyxy[:,1].min():.1f}, {boxes_xyxy[:,3].max():.1f}]")
                    print(f"  [DEBUG] YOLO num detections: {len(boxes_xyxy)}, scores: [{scores.min():.3f}, {scores.max():.3f}]")

                # Convert xyxy to cxcywh (normalized to [0, 1])
                H, W = frame.shape[:2]
                boxes_cxcywh = torch.zeros_like(boxes_xyxy)
                boxes_cxcywh[:, 0] = (boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) / 2 / W  # cx
                boxes_cxcywh[:, 1] = (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) / 2 / H  # cy
                boxes_cxcywh[:, 2] = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) / W  # w
                boxes_cxcywh[:, 3] = (boxes_xyxy[:, 3] - boxes_xyxy[:, 1]) / H  # h
            else:
                boxes_cxcywh = torch.zeros((0, 4))
                scores = torch.zeros((0,))

            results.append((boxes_cxcywh, scores))

        return results


# =============================================================================
# Precomputed-detections "detector" (detfile)
# =============================================================================

class DetFileDetector:
    """Replays precomputed per-clip detections from JSON files.

    Bridges detectors whose checkpoints predict.py cannot load natively (e.g.
    SF-YOLO's classic-YOLOv5 teacher checkpoints): dump detections with the
    foreign codebase (sota_baselines/sf-yolo/dump_detections_cfc22.py), then
    evaluate through the identical tracker + metrics path via
    --model-type detfile --detections-dir <dir>.

    JSON schema, one file per clip at <detections_dir>/<clip_name>.json:
      {"image_size": [W, H],
       "frames": {"<frame_stem>": [[cx, cy, w, h, score], ...]}}
    with boxes cxcywh-normalized to the ORIGINAL image size — the same
    convention YOLODetector.inference_from_paths returns.
    """

    def __init__(self, detections_dir):
        self.detections_dir = Path(detections_dir)

    @torch.no_grad()
    def inference_from_paths(
        self,
        frame_paths: List[Path],
        conf_threshold: float = 0.3,
        debug: bool = False,
    ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], Tuple[int, int]]:
        clip_name = frame_paths[0].parent.name
        det_path = self.detections_dir / f"{clip_name}.json"
        if not det_path.exists():
            raise FileNotFoundError(
                f"No detection file for clip {clip_name!r}: {det_path}"
            )
        with open(det_path) as f:
            payload = json.load(f)
        original_size = tuple(payload["image_size"])
        frame_dets = payload["frames"]
        results = []
        for fp in frame_paths:
            if fp.stem not in frame_dets:
                raise KeyError(
                    f"Frame {fp.stem!r} of clip {clip_name!r} missing from "
                    f"{det_path} — detections were dumped with a different "
                    f"frame enumeration; re-run the dump script."
                )
            dets = frame_dets[fp.stem]
            if dets:
                arr = torch.tensor(dets, dtype=torch.float32)
                arr = arr[arr[:, 4] >= conf_threshold]
                results.append((arr[:, :4], arr[:, 4]))
            else:
                results.append((torch.zeros((0, 4)), torch.zeros((0,))))
        return results, original_size


# =============================================================================
# Faster R-CNN Detector
# =============================================================================

class FasterRCNNDetector:
    """Wrapper for torchvision Faster R-CNN model inference."""

    def __init__(self, model, device: str = "cuda", image_size: int = 896):
        self.model = model
        self.device = device
        self.image_size = image_size

    @torch.no_grad()
    def inference_from_paths(
        self,
        frame_paths: List[Path],
        conf_threshold: float = 0.3,
        debug: bool = False,
    ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], Tuple[int, int]]:
        """Run Faster R-CNN inference on frame files.

        Returns:
            (results, original_size) where:
            - results: List of (boxes_cxcywh_normalized, scores) per frame
            - original_size: (width, height) of original images
        """
        from PIL import Image
        from torchvision import transforms as Tviz

        self.model.eval()
        to_tensor = Tviz.ToTensor()
        results = []
        original_size = None

        for i, frame_path in enumerate(frame_paths):
            img = Image.open(frame_path).convert("RGB")
            if original_size is None:
                original_size = img.size  # (W, H)

            img_resized = img.resize((self.image_size, self.image_size), Image.BILINEAR)
            img_tensor = to_tensor(img_resized).to(self.device)  # [C, H, W] in [0, 1]

            preds = self.model([img_tensor])[0]
            scores = preds["scores"].cpu()
            boxes_xyxy = preds["boxes"].cpu()

            mask = scores >= conf_threshold
            scores = scores[mask]
            boxes_xyxy = boxes_xyxy[mask]

            if debug and i == 0 and len(boxes_xyxy) > 0:
                print(f"  [DEBUG] FasterRCNN detections: {len(boxes_xyxy)}, "
                      f"scores: [{scores.min():.3f}, {scores.max():.3f}]")

            if len(boxes_xyxy) > 0:
                # Convert xyxy pixel (in resized coords) -> cxcywh normalized [0, 1]
                # Scale back to original image coords first, then normalize
                orig_w, orig_h = original_size
                sx = orig_w / self.image_size
                sy = orig_h / self.image_size
                boxes_orig = boxes_xyxy.clone()
                boxes_orig[:, [0, 2]] *= sx
                boxes_orig[:, [1, 3]] *= sy

                boxes_cxcywh = torch.zeros_like(boxes_orig)
                boxes_cxcywh[:, 0] = (boxes_orig[:, 0] + boxes_orig[:, 2]) / 2 / orig_w
                boxes_cxcywh[:, 1] = (boxes_orig[:, 1] + boxes_orig[:, 3]) / 2 / orig_h
                boxes_cxcywh[:, 2] = (boxes_orig[:, 2] - boxes_orig[:, 0]) / orig_w
                boxes_cxcywh[:, 3] = (boxes_orig[:, 3] - boxes_orig[:, 1]) / orig_h
            else:
                boxes_cxcywh = torch.zeros((0, 4))
                scores = torch.zeros((0,))

            results.append((boxes_cxcywh, scores))

        return results, original_size

    @torch.no_grad()
    def inference(
        self,
        frames: torch.Tensor,
        text_prompt: str = None,
        conf_threshold: float = 0.3,
        debug: bool = False,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Run Faster R-CNN inference on pre-loaded frames.

        Args:
            frames: [T, 3, H, W] tensor of frames (in [0, 1] range)
            text_prompt: Unused for Faster R-CNN
            conf_threshold: Confidence threshold
            debug: Print debug info

        Returns:
            List of (boxes_cxcywh_normalized, scores) tuples per frame
        """
        self.model.eval()
        results = []
        T = frames.shape[0]
        H, W = frames.shape[2], frames.shape[3]

        for i in range(T):
            img_tensor = frames[i].to(self.device)
            preds = self.model([img_tensor])[0]

            scores = preds["scores"].cpu()
            boxes_xyxy = preds["boxes"].cpu()

            mask = scores >= conf_threshold
            scores = scores[mask]
            boxes_xyxy = boxes_xyxy[mask]

            if len(boxes_xyxy) > 0:
                boxes_cxcywh = torch.zeros_like(boxes_xyxy)
                boxes_cxcywh[:, 0] = (boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) / 2 / W
                boxes_cxcywh[:, 1] = (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) / 2 / H
                boxes_cxcywh[:, 2] = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) / W
                boxes_cxcywh[:, 3] = (boxes_xyxy[:, 3] - boxes_xyxy[:, 1]) / H
            else:
                boxes_cxcywh = torch.zeros((0, 4))
                scores = torch.zeros((0,))

            results.append((boxes_cxcywh, scores))

        return results


# ---- Deformable DETR constants and detector --------------------------------

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class DeformableDETRDetector:
    """Wrapper for Deformable DETR (DDT architecture) inference.

    Uses the same ResNet + multi-scale deformable attention architecture as DDT,
    MIC, SIGMA, Adaptive Teacher and other domain-adaptive baselines, enabling
    fair comparison under identical backbone capacity.
    """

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
        ).squeeze(0)
        img = (img - _IMAGENET_MEAN.to(img.device)) / _IMAGENET_STD.to(img.device)
        mask = torch.zeros(1, new_h, new_w, dtype=torch.bool, device=img.device)
        return img.unsqueeze(0), mask, (h, w)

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
            pred_logits = out["logit_all"][-1]
            pred_boxes = out["boxes_all"][-1]

            prob = pred_logits.sigmoid()
            scores, _ = prob[0].max(dim=-1)
            boxes_cxcywh = pred_boxes[0]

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


# =============================================================================
# Model Loading
# =============================================================================

def load_model(args, device):
    """
    Load model based on model_type.

    Args:
        args: Command-line arguments
        device: Device to load model on

    Returns:
        Detector wrapper (SAM3Detector, YOLODetector, FasterRCNNDetector, or DeformableDETRDetector)
    """
    if args.model_type == "sam3":
        print("\n=== Loading SAM3 base model ===")
        model = _lazy_build_sam3_video_model(checkpoint_path=None, load_from_HF=True, device=device)
        model.eval()
        model = model.to(device)
        detector = SAM3Detector(model, device=device)

    elif args.model_type == "sam3-lora":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for sam3-lora model type")

        print("\n=== Loading SAM3 model with LoRA ===")
        print(f"  Checkpoint: {args.checkpoint}")

        # Load base SAM3 model
        model = _lazy_build_sam3_video_model(checkpoint_path=None, load_from_HF=True, device=device)

        # Disable activation checkpointing (required for LoRA)
        print("  Disabling activation checkpointing")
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

        # Freeze all parameters
        for param in model.parameters():
            param.requires_grad = False

        # Inject LoRA
        target_patterns = [
            "out_proj", "q_proj", "k_proj", "v_proj",
            "self_attn", "cross_attn", "attn",
            "linear1", "linear2", "lin1", "lin2",
            "mlp", "fc1", "fc2", "c_fc", "c_proj",
        ]

        lora_modules = inject_lora_into_model(
            model,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=0.0,  # No dropout for inference
            target_modules=target_patterns,
        )
        print(f"  Injected LoRA into {len(lora_modules)} modules")

        # Load checkpoint
        metadata = load_lora_checkpoint(model, lora_modules, args.checkpoint)
        print(f"  Loaded LoRA weights from epoch {metadata.get('epoch', 'unknown')}")
        _n_trk_lora = sum(1 for k in lora_modules if k.startswith('tracker.'))
        if getattr(args, 'track_type', None) == 'sam3-memory':
            # A checkpoint whose tracker.* LoRA never trained (all zeros) is
            # indistinguishable from stock SAM3 here — say what was loaded.
            print(f"  sam3-memory eval: {_n_trk_lora} tracker.* LoRA modules injected"
                  + (" (NONE — memory tracker runs at stock weights)" if _n_trk_lora == 0 else ""))

        # Auto-apply text_prompt from checkpoint if user didn't override it
        if 'text_prompt' in metadata and args.text_prompt == "sonarfish":
            args.text_prompt = metadata['text_prompt']
            print(f"  Using text prompt from checkpoint: '{args.text_prompt}'")

        model.eval()
        model = model.to(device)
        detector = SAM3Detector(model, device=device)

    elif args.model_type == "yolo":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for yolo model type")

        if not HAS_ULTRALYTICS:
            raise ImportError("ultralytics package not found. Install with: pip install ultralytics")

        print("\n=== Loading YOLO model ===")
        print(f"  Checkpoint: {args.checkpoint}")
        ckpt_path = Path(args.checkpoint).expanduser()
        # Preferred path: native Ultralytics checkpoint (.pt with 'model'/'ema').
        # Fallback path: custom training checkpoint with 'model_state_dict'.
        try:
            model = YOLO(str(ckpt_path))
        except Exception as yolo_load_err:
            print("  Native Ultralytics load failed; trying custom checkpoint fallback...")
            # torch.load compatibility across versions (weights_only was added in newer torch)
            try:
                ckpt_obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            except TypeError:
                ckpt_obj = torch.load(str(ckpt_path), map_location="cpu")

            if not isinstance(ckpt_obj, dict) or "model_state_dict" not in ckpt_obj:
                raise RuntimeError(
                    "Failed to load YOLO checkpoint. The file is neither a native Ultralytics "
                    "checkpoint nor a custom checkpoint with 'model_state_dict'.\n"
                    f"Original Ultralytics load error: {yolo_load_err}"
                ) from yolo_load_err

            # Resolve base YOLO checkpoint to instantiate architecture.
            base_ckpt = None
            if args.yolo_base_checkpoint:
                base_ckpt = Path(args.yolo_base_checkpoint).expanduser()
            else:
                train_args = ckpt_obj.get("args", {})
                yolo_from_train = train_args.get("yolo_checkpoint")
                if yolo_from_train:
                    base_ckpt = Path(yolo_from_train).expanduser()

            if base_ckpt is None or not base_ckpt.exists():
                raise RuntimeError(
                    "Custom YOLO checkpoint detected (contains 'model_state_dict'), but no valid base "
                    "YOLO checkpoint was found to build the model architecture.\n"
                    "Provide one with --yolo-base-checkpoint (e.g. your original best.pt used for training)."
                )

            print(f"  Base YOLO checkpoint: {base_ckpt}")
            model = YOLO(str(base_ckpt))
            model_state = ckpt_obj["model_state_dict"]
            try:
                model.model.load_state_dict(model_state, strict=True)
            except RuntimeError:
                # Some saved states come from fused graphs.
                model.model.fuse()
                model.model.to(device)
                model.model.load_state_dict(model_state, strict=True)
            print(f"  Loaded custom YOLO weights from epoch {ckpt_obj.get('epoch', 'unknown')}")

        detector = YOLODetector(model, device=device, image_size=args.image_size,
                                max_det=getattr(args, "yolo_max_det", 300))

    elif args.model_type == "detfile":
        if not getattr(args, "detections_dir", None):
            raise ValueError("--detections-dir is required for detfile model type")
        print("\n=== Using precomputed detections (detfile) ===")
        print(f"  Detections dir: {args.detections_dir}")
        detector = DetFileDetector(args.detections_dir)

    elif args.model_type == "fasterrcnn":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for fasterrcnn model type")

        print("\n=== Loading Faster R-CNN model ===")
        print(f"  Checkpoint: {args.checkpoint}")

        from torchvision.models.detection import fasterrcnn_resnet50_fpn
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

        # Build architecture (2 classes: background + fish)
        model = fasterrcnn_resnet50_fpn(
            weights=None,
            min_size=args.image_size,
            max_size=args.image_size,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=2)

        # Load trained weights
        ckpt_path = Path(args.checkpoint).expanduser()
        try:
            ckpt_obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        except TypeError:
            ckpt_obj = torch.load(str(ckpt_path), map_location="cpu")

        if isinstance(ckpt_obj, dict) and "model_state_dict" in ckpt_obj:
            model.load_state_dict(ckpt_obj["model_state_dict"])
            print(f"  Loaded weights from epoch {ckpt_obj.get('epoch', 'unknown')}")
        else:
            model.load_state_dict(ckpt_obj)
            print("  Loaded raw state_dict")

        model.to(device).eval()
        detector = FasterRCNNDetector(model, device=device, image_size=args.image_size)

    elif args.model_type == "deformable_detr":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for deformable_detr model type")

        print("\n=== Loading Deformable DETR model ===")
        print(f"  Checkpoint: {args.checkpoint}")

        project_root = Path(__file__).resolve().parent
        ddt_dir = project_root / "third_party" / "DDT"
        if not ddt_dir.exists():
            raise FileNotFoundError(
                f"DDT repo not found at {ddt_dir}. "
                "Run third_party/setup_third_party.sh first."
            )
        # Must be FIRST on sys.path, not merely present. TrajectoryOD has its own
        # top-level `models`/`datasets` packages that shadow DDT's, and callers
        # (e.g. exp_ablation_ddetr_*.sh) often put DDT on PYTHONPATH, which lands
        # it AFTER the repo root — so a "not in sys.path" guard would skip the
        # insert and leave DDT shadowed. Re-seat it at the front unconditionally.
        if str(ddt_dir) in sys.path:
            sys.path.remove(str(ddt_dir))
        sys.path.insert(0, str(ddt_dir))

        # detector_adapt_train imported TrajectoryOD's `models` package
        # into sys.modules; DDT's build_modules.py does `from models.backbones
        # import ...` which would otherwise resolve to the cached wrong package.
        # Evict `models` and any `models.*` submodules, let DDT's imports
        # populate sys.modules with its own versions, then restore afterward.
        # Both `models` AND `datasets` collide: TrajectoryOD has its own top-level
        # packages of those names, and DDT's build_modules.py does
        # `from models.backbones import ...` / `from datasets.coco_style_dataset
        # import ...`. Whichever is already in sys.modules wins, so evict both
        # families, let DDT populate its own, then restore ours. (Evicting only
        # `models` left `datasets` shadowed and raised ModuleNotFoundError:
        # datasets.coco_style_dataset — this eval path is otherwise untested
        # because no DETR experiment script evaluated through predict.py.)
        _ddt_shadowed = ("models", "datasets")

        def _ddt_collides(name: str) -> bool:
            return any(name == p or name.startswith(p + ".") for p in _ddt_shadowed)

        _saved_models_modules = {
            k: sys.modules.pop(k) for k in [m for m in list(sys.modules) if _ddt_collides(m)]
        }
        try:
            from build_modules import build_model as _build_deformable_detr
            from utils import resume_and_load as _ddetr_resume_and_load
            # same-backbone CGSA port: HSA slot conditioning (models/hsa_model.py,
            # models/sfda_ports.py live in DDT's `models` package, so import here)
            try:  # only checkpoints of slot-conditioned models need these (not shipped here)
                from models.hsa_model import build_hsa as _ddetr_build_hsa
                from models.sfda_ports import SlotConditionedDETR as _DDETRSlotWrapper
            except ImportError:
                _ddetr_build_hsa = _DDETRSlotWrapper = None
        finally:
            for k in [m for m in list(sys.modules) if _ddt_collides(m)]:
                del sys.modules[k]
            sys.modules.update(_saved_models_modules)

        ckpt_path = Path(args.checkpoint).expanduser()
        try:
            ckpt_obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        except TypeError:
            ckpt_obj = torch.load(str(ckpt_path), map_location="cpu")

        # Auto-load architecture args from checkpoint when available
        saved_args = ckpt_obj.get("args", {}) if isinstance(ckpt_obj, dict) else {}
        backbone = getattr(args, "ddetr_backbone", None) or saved_args.get("ddetr_backbone", "resnet50")
        num_classes = getattr(args, "ddetr_num_classes", None) or saved_args.get("ddetr_num_classes", 2)
        num_queries = getattr(args, "ddetr_num_queries", None) or saved_args.get("ddetr_num_queries", 300)
        hidden_dim = getattr(args, "ddetr_hidden_dim", None) or saved_args.get("ddetr_hidden_dim", 256)
        num_feature_levels = getattr(args, "ddetr_num_feature_levels", None) or saved_args.get("ddetr_num_feature_levels", 4)
        hsa_slots = getattr(args, "ddetr_hsa_slots", 0) or saved_args.get("hsa_slots", 0)
        if hsa_slots == 0 and isinstance(ckpt_obj, dict) and any(str(k).startswith("slot_mapper.") for k in ckpt_obj):
            hsa_slots = 25  # a CGSA-port checkpoint: keys carry the slot mapper
            print("  Detected slot_mapper keys -> hsa_slots=25 (CGSA port)")

        print(f"  Backbone: {backbone}")
        print(f"  Num classes: {num_classes}")
        print(f"  Num queries: {num_queries}")
        print(f"  Hidden dim: {hidden_dim}")
        print(f"  Feature levels: {num_feature_levels}")

        ddetr_model_args = SimpleNamespace(
            backbone=backbone,
            num_classes=num_classes,
            num_queries=num_queries,
            num_feature_levels=num_feature_levels,
            hidden_dim=hidden_dim,
            num_heads=8,
            num_encoder_layers=6,
            num_decoder_layers=6,
            feedforward_dim=1024,
            dropout=0.0,
            with_box_refine=False,
            hsa_slots=hsa_slots,
        )
        ddetr_model = _build_deformable_detr(ddetr_model_args, device)

        if isinstance(ckpt_obj, dict) and "model_state_dict" in ckpt_obj:
            ddetr_model.load_state_dict(ckpt_obj["model_state_dict"])
            print(f"  Loaded weights from epoch {ckpt_obj.get('epoch', 'unknown')}")
        else:
            ddetr_model = _ddetr_resume_and_load(ddetr_model, str(ckpt_path), device)
            print("  Loaded checkpoint via resume_and_load")

        ddetr_model.to(device).eval()
        if hsa_slots > 0:
            # slots are part of the forward pass: wrap detector + HSA so that
            # `model(img, mask)` recomputes them per frame (as CGSA's evaluate does)
            hsa_ckpt = getattr(args, "ddetr_hsa_ckpt", None)
            dino_w = getattr(args, "ddetr_dino_weights", None)
            if not hsa_ckpt or not dino_w:
                raise ValueError("CGSA-port checkpoint needs --ddetr-hsa-ckpt <dinosaur_*.pth> "
                                 "and --ddetr-dino-weights <dino_vitbase16_pretrain.pth>")
            _dinosaur, _vis_encoder, _ = _ddetr_build_hsa(None, dino_w, device)
            _sd = torch.load(hsa_ckpt, map_location="cpu", weights_only=False)
            _sd = _sd.get("model", _sd) if isinstance(_sd, dict) and "model" in _sd else _sd
            _sd = {k.replace("module.", ""): v for k, v in _sd.items()}
            print("  DINOSAUR (adapted) load:", _dinosaur.load_state_dict(_sd, strict=False))
            ddetr_model = _DDETRSlotWrapper(ddetr_model, _dinosaur, _vis_encoder).to(device).eval()
            print(f"  HSA slot conditioning active ({hsa_slots} slots)")
        # Input resize: CLI first, then the checkpoint's saved trainer args, then the class default (800 / 1332).
        # Without the saved args, trainer checkpoints adapted at another resolution
        # (SpotGEOv2: 1280 / 2048) were silently evaluated at 800 unless the flags were repeated on the CLI
        # (TRACE soft_sum ep5: 0.3906 mAP50 at 800 vs 0.4535 at 1280). A DDT-format source checkpoint carries no
        # saved args: pass the flags explicitly to match the adapted rows.
        _tse = getattr(args, "ddetr_target_short_edge", None) or saved_args.get("ddetr_target_short_edge")
        _mle = getattr(args, "ddetr_max_long_edge", None) or saved_args.get("ddetr_max_long_edge")
        print(f"  Input resize: short edge {_tse or DeformableDETRDetector.TARGET_SHORT_EDGE}, "
              f"max long edge {_mle or DeformableDETRDetector.MAX_LONG_EDGE}"
              f"{'' if getattr(args, 'ddetr_target_short_edge', None) or not _tse else ' (from checkpoint args)'}")
        detector = DeformableDETRDetector(
            ddetr_model, device=device, num_classes=num_classes,
            target_short_edge=_tse, max_long_edge=_mle,
        )

    else:
        raise ValueError(f"Unknown model type: {args.model_type}")

    return detector


# =============================================================================
# SAM3 Native Tracker Adapter (for predict.py)
# =============================================================================

class _SAM3TrackShim:
    """Minimal object mimicking TrackManager's track interface for metrics."""

    def __init__(self, track_id: int, frame_ids: List[int], boxes: List[np.ndarray], hits: int):
        self.track_id = track_id
        self.frame_ids = frame_ids
        self.boxes = boxes
        self.hits = hits


class _SAM3TrackerAdapter:
    """
    Lightweight adapter making SAM3NativeTracker compatible with the
    TrackManager interface used by process_clip / save_tracks_to_mot.
    """

    def __init__(self, sam3_model, tracker_params: Dict):
        self.min_hits = tracker_params.get('min_hits', 3)
        self.sam3_tracker = SAM3NativeTracker(
            sam3_model=sam3_model,
            score_threshold=tracker_params.get('low_thresh', 0.1),
            assoc_iou_thresh=tracker_params.get('iou_threshold', 0.3),
            new_det_thresh=tracker_params.get('low_thresh', 0.1),
            max_objects=100,
            min_hits_for_valid=self.min_hits,
        )
        self.sam3_tracker.reset()
        self._all_detections: Dict[int, List[Tuple[int, np.ndarray, float]]] = defaultdict(list)
        self._frame_count = 0

        # Populated by finalize() for compute_clip_tracking_metrics compatibility
        self.tracks: list = []
        self.dead_tracks: list = []

    def update(self, boxes_xyxy: np.ndarray, scores: np.ndarray, frame_idx: int):
        self._frame_count = max(self._frame_count, frame_idx + 1)
        device = next(self.sam3_tracker.sam3_model.parameters()).device
        if len(boxes_xyxy) > 0:
            boxes_t = torch.from_numpy(boxes_xyxy).float().to(device)
            scores_t = torch.from_numpy(scores).float().to(device)
        else:
            boxes_t = torch.zeros(0, 4, device=device)
            scores_t = torch.zeros(0, device=device)

        active_tracks = self.sam3_tracker.update(
            frame_idx=frame_idx, boxes=boxes_t, scores=scores_t,
        )
        for track_id, box, score in active_tracks:
            box_np = box.cpu().numpy() if isinstance(box, torch.Tensor) else box
            self._all_detections[track_id].append((frame_idx, box_np, score))

    def finalize(self):
        """Build .tracks list from accumulated detections for metrics compat."""
        valid_ids = {t.track_id for t in self.sam3_tracker.get_valid_tracks()}
        self.tracks = []
        for tid, dets in self._all_detections.items():
            if tid in valid_ids:
                frame_ids = [d[0] for d in dets]
                boxes = [d[1] for d in dets]
                self.tracks.append(_SAM3TrackShim(
                    track_id=tid,
                    frame_ids=frame_ids,
                    boxes=boxes,
                    hits=len(dets),
                ))
        self.dead_tracks = []

    def get_track_consistent_detections(self) -> Dict[int, List[Tuple[int, np.ndarray, float]]]:
        valid_ids = {t.track_id for t in self.sam3_tracker.get_valid_tracks()}
        return {tid: dets for tid, dets in self._all_detections.items() if tid in valid_ids}


# =============================================================================
# Clip Processing
# =============================================================================

def _metrics_for_clip_with_no_frames(
    clip_name: str, gt_count: int, compute_metrics: bool
) -> Dict:
    """Default metrics when a clip has no loadable frame files."""
    out: Dict = {
        "clip_name": clip_name,
        "gt_tracks": gt_count,
        "pred_tracks": 0,
        "count_error": -gt_count,
        "abs_error": abs(gt_count),
    }
    if compute_metrics:
        out.update(
            {
                "mAP50": 0.0,
                "tracking_mAP50": 0.0,
                "HOTA": 0.0,
                "MOTA": 0.0,
                "IDF1": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "TP": 0,
                "FP": 0,
                "FN": 0,
            }
        )
    return out


def process_clip(
    clip_dir: Path,
    detector,
    args,
    device: str,
    tracker_params: Dict,
    mot_dir: Path,
    annotations_root: Path,
    diag_collector: Optional["DiagnosticCollector"] = None,
) -> Dict:
    """
    Process a single clip: detect, track, save MOT, optionally compute metrics
    and generate diagnostics.

    Args:
        clip_dir: Path to clip directory
        detector: Detector wrapper (SAM3Detector, YOLODetector, or FasterRCNNDetector)
        args: Command-line arguments
        device: Device
        tracker_params: Tracker parameters
        mot_dir: MOT output directory
        annotations_root: Annotations root directory
        diag_collector: Optional DiagnosticCollector for aggregated diagnostics

    Returns:
        Dict with clip metrics
    """
    clip_name = clip_dir.name

    # Effective frame offset for this clip: --auto-frame-offset positions the
    # window relative to the clip's first GT track (matching the trainer's
    # windows); otherwise the fixed --frame-offset applies.
    clip_frame_offset = args.frame_offset
    if getattr(args, "auto_frame_offset", None) is not None:
        _gt_path = annotations_root / args.domain / clip_name / "gt.txt"
        _total_frames = len(list(clip_dir.glob("*.jpg")) + list(clip_dir.glob("*.png")))
        clip_frame_offset = compute_auto_frame_offset(
            _gt_path, args.auto_frame_offset, args.max_frames, _total_frames
        )

    # Detection confidence threshold used before tracking.
    conf_for_detection = args.score_threshold
    if (
        args.model_type in {"sam3", "sam3-lora"}
        and args.track_config
        and abs(args.score_threshold - 0.3) < 1e-9
    ):
        # When a track config is provided and score-threshold was left at default,
        # align SAM3 pre-filtering with tracker low threshold so detections are not
        # dropped before raw mAP/tracking can evaluate them.
        low_thresh = tracker_params.get("low_thresh")
        if low_thresh is not None and low_thresh < conf_for_detection:
            conf_for_detection = float(low_thresh)
            if args.verbose:
                print(
                    f"  [INFO] Using tracker low threshold for SAM3 detections: "
                    f"{conf_for_detection:.4f} (default --score-threshold was {args.score_threshold:.4f})"
                )

    # YOLO / Faster R-CNN: use file-path based inference
    # SAM3: use tensor-based inference with pre-loaded frames
    if args.model_type in ("yolo", "fasterrcnn", "detfile"):
        # Get sorted frame files
        jpg_files = sorted(clip_dir.glob("*.jpg"), key=lambda x: int(x.stem))
        png_files = sorted(clip_dir.glob("*.png"), key=lambda x: int(x.stem))
        frame_files = sorted(jpg_files + png_files, key=lambda x: int(x.stem))

        # Apply frame offset and max_frames
        if frame_files:
            actual_offset = min(clip_frame_offset, len(frame_files) - 1)
            frame_files = frame_files[actual_offset:]
        else:
            actual_offset = 0
        if args.max_frames is not None:
            frame_files = frame_files[:args.max_frames]

        T = len(frame_files)

        if T == 0:
            print(
                f"WARNING: No .jpg/.png frames in {clip_dir} — skipping clip {clip_name!r}",
                flush=True,
            )
            return None

        if args.verbose:
            print(f"\n[Clip: {clip_name}]")
            print(f"  Processing {T} frames via file paths (offset: {actual_offset})")

        detections, original_size = detector.inference_from_paths(
            frame_files,
            conf_threshold=conf_for_detection,
            debug=args.verbose,
        )

        # Both YOLO and Faster R-CNN normalize boxes relative to original image size
        inference_size = original_size
        if inference_size is None:
            raise RuntimeError(
                f"Inference returned no image size for {clip_dir} "
                f"({T} frame path(s) passed). This should not happen after a non-empty "
                f"frame list; check detector.inference_from_paths."
            )
        inf_w, inf_h = inference_size

        # Load frames tensor for diagnostics (if needed)
        frames = None
        if args.diagnostics:
            frames, _, _, _ = load_clip_frames(
                clip_dir, args.image_size, args.max_frames,
                frame_offset=clip_frame_offset,
                resize_mode="longest",
            )
            frames = frames.to(device)

    else:
        # SAM3 / Deformable DETR: use tensor-based inference
        if args.model_type == "deformable_detr":
            resize_mode = "longest"
        else:
            resize_mode = "square"  # SAM3 needs square images

        # Load frames
        frames, actual_offset, original_size, inference_size = load_clip_frames(
            clip_dir, args.image_size, args.max_frames,
            frame_offset=clip_frame_offset,
            resize_mode=resize_mode,
        )
        T = frames.shape[0]

        if args.model_type == "deformable_detr":
            # DETR handles its own preprocessing and moves frames to GPU
            # per-frame inside inference(), so keep frames on CPU.
            pass
        else:
            frames = frames.to(device)

        # Both SAM3 and DETR output normalized [0,1] coords.
        inference_size = original_size
        inf_w, inf_h = inference_size

        # This branch loads frames as a tensor and never builds a file list, but
        # --dump-detections needs per-frame stems. Rebuild them with the same
        # ordering/offset/truncation load_clip_frames applied.
        if getattr(args, "dump_detections", None):
            _jpg = sorted(clip_dir.glob("*.jpg"), key=lambda x: int(x.stem))
            _png = sorted(clip_dir.glob("*.png"), key=lambda x: int(x.stem))
            frame_files = sorted(_jpg + _png, key=lambda x: int(x.stem))[actual_offset:]
            if args.max_frames is not None:
                frame_files = frame_files[:args.max_frames]

        if args.verbose:
            print(f"\n[Clip: {clip_name}]")
            print(f"  Loaded {T} frames (offset: {actual_offset}, original: {original_size})")

        if args.model_type == "deformable_detr":
            amp_dtype = torch.float16
        else:
            amp_dtype = torch.bfloat16
        autocast_ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if device == "cuda" and args.amp else nullcontext()

        with torch.no_grad(), autocast_ctx:
            detections = detector.inference(
                frames,
                text_prompt=args.text_prompt,
                conf_threshold=conf_for_detection,
                debug=args.verbose,
            )

    # Optional: persist the raw detections in the DetFileDetector schema, so a
    # protocol change (score threshold, tracker family) becomes a cheap
    # --model-type detfile replay instead of another full model pass. Placed after
    # the branch so it covers every model type; without it, re-deriving one
    # SpotGEOv2 row at a second threshold costs ~3 h of SAM3 inference.
    if getattr(args, "dump_detections", None):
        dump_dir = Path(args.dump_detections)
        dump_dir.mkdir(parents=True, exist_ok=True)
        payload = {"image_size": [int(inf_w), int(inf_h)], "frames": {}}
        for fp, (dboxes, dscores) in zip(frame_files, detections):
            bl = dboxes.detach().cpu().tolist() if hasattr(dboxes, "detach") else list(dboxes)
            sl = dscores.detach().cpu().tolist() if hasattr(dscores, "detach") else list(dscores)
            payload["frames"][fp.stem] = [
                [round(float(v), 6) for v in bb] + [round(float(sc), 6)]
                for bb, sc in zip(bl, sl)
            ]
        with open(dump_dir / f"{clip_name}.json", "w") as fh:
            json.dump(payload, fh)
        if getattr(args, "dump_only", False):
            # --dump-only: stop after the raw dump. The online evaluation tracker + HOTA pass
            # below cost 7-27 min per VISO clip (300-800 dets/frame at score 0.001) against
            # ~7 s of inference; the offline selection replay (pseudo_label_selection.py)
            # only needs the dump. The caller counts a None return as a skipped clip.
            return None

    if args.verbose:
        det_counts = [boxes.shape[0] for boxes, _ in detections]
        total_dets = int(sum(det_counts))
        nonempty_frames = int(sum(c > 0 for c in det_counts))
        all_scores = [scores for _, scores in detections if scores.numel() > 0]
        if all_scores:
            scores_cat = torch.cat(all_scores)
            score_msg = f"[{scores_cat.min().item():.4f}, {scores_cat.max().item():.4f}]"
        else:
            score_msg = "none"
        print(
            f"  Raw detections: total={total_dets}, "
            f"frames_with_dets={nonempty_frames}/{T}, score_range={score_msg}, "
            f"threshold={conf_for_detection:.4f}"
        )

    # Get GT count
    gt_path = annotations_root / args.domain / clip_name / "gt.txt"
    gt_count = get_fish_count_from_mot(
        gt_path, max_frames=args.max_frames, frame_offset=actual_offset,
    )

    # Test-time trajectory re-scoring (testtime_rescore.py; default OFF). Runs AFTER the raw
    # --dump-detections write above and BEFORE the fixed online evaluation tracker, on the same
    # per-frame (boxes, scores) the tracker consumes; recipe R0.
    if getattr(args, "test_time_rescoring", False):
        import testtime_rescore as _ttr
        detections, _ttr_stats = _ttr.apply_to_detections(
            detections, args.image_size, mode=args.ttr_mode,
            k=(None if args.ttr_k < 0 else args.ttr_k), low=args.ttr_low, high=args.ttr_high,
            min_len=args.ttr_min_len, gamma=args.ttr_gamma, backward=not args.ttr_no_backward,
        )
        if getattr(args, "verbose", False):
            print(f"  Test-time re-scoring: {_ttr_stats}")

    # Build tracks
    tracker_type = tracker_params.get('tracker_type', 'kalman')
    if tracker_type == 'sam3-memory':
        if not hasattr(detector, 'model'):
            raise ValueError("--track-type sam3-memory requires a SAM3-based detector")
        if frames is None:
            raise ValueError("--track-type sam3-memory needs frame tensors (not a path-based detector)")
        # The memory tracker draws box->mask prompts on the SQUARE model canvas
        # (args.image_size), so it is fed square-space boxes and frames; track
        # records are rescaled back to original coords after finalize(). (The
        # an earlier predictor passed image_size=inf_w — original width
        # against square frames — distorting prompts on non-square clips.)
        #
        # Frames go back to CPU here: detection is done, and keeping the whole
        # clip staged on GPU (up to ~26 GiB on the biggest AnimalTrack clip)
        # WHILE up to max_live_tracks track_step memory banks accumulate is
        # additive and OOMs a 47 GiB card. update() moves each
        # frame to device itself, so the two peaks become sequential.
        if frames is not None and frames.is_cuda:
            frames = frames.cpu()
            torch.cuda.empty_cache()
        tracker = SAM3MemoryTrackerEval(
            detector.model, tracker_params,
            text_prompt=args.text_prompt,
            image_size=args.image_size,
            anchor_interval=getattr(args, 'sam3_anchor_interval', 5),
            amp=bool(getattr(args, 'amp', False)),
            max_live_tracks=getattr(args, 'sam3_max_live_tracks', 128),
        )
    elif tracker_type == 'sam3':
        if not hasattr(detector, 'model'):
            raise ValueError("--track-type sam3 requires a SAM3-based detector (--model-type sam3 or sam3-lora)")
        tracker = _SAM3TrackerAdapter(detector.model, tracker_params)
    else:
        KalmanBoxTracker.reset_count()
        tracker = TrackManager(
            iou_threshold=tracker_params['iou_threshold'],
            max_age=tracker_params['max_age'],
            min_hits=tracker_params['min_hits'],
            frame_width=inf_w,
            frame_height=inf_h,
            high_thresh=tracker_params['high_thresh'],
            low_thresh=tracker_params['low_thresh'],
            angle_gate_threshold=tracker_params['angle_gate_threshold'],
            tracker_type=tracker_type,
            slds_modes=tracker_params.get('slds_modes'),
            slds_initial_mode=tracker_params.get('slds_initial_mode', 'cruise'),
            kalman_mix_filters=tracker_params.get('kalman_mix_filters'),
            record_gap_rehits=tracker_params.get('record_gap_rehits', False),
        )

    # Process detections through tracker
    for frame_idx in range(T):
        boxes_cxcywh, scores_t = detections[frame_idx]

        if boxes_cxcywh.numel() > 0:
            boxes_xyxy = box_cxcywh_to_xyxy(boxes_cxcywh).cpu().numpy()
            if tracker_type == 'sam3-memory':
                # square canvas coords (see dispatch comment)
                boxes_xyxy = boxes_xyxy * args.image_size
            else:
                boxes_xyxy[:, [0, 2]] *= inf_w
                boxes_xyxy[:, [1, 3]] *= inf_h
            scores = scores_t.cpu().numpy()
        else:
            boxes_xyxy = np.empty((0, 4))
            scores = np.empty((0,))
        if tracker_type == 'sam3-memory':
            # memory propagation must run even on empty-detection frames
            tracker.update(boxes_xyxy, scores, frame_idx, frame=frames[frame_idx])
        elif boxes_xyxy.shape[0] > 0:
            tracker.update(boxes_xyxy, scores, frame_idx)
        else:
            tracker.update(np.empty((0, 4)), np.empty((0,)), frame_idx)

    tracker.finalize()
    if tracker_type == 'sam3-memory':
        # rescale recorded square-space boxes to original coords so downstream
        # (save_tracks_to_mot inference->original transform, metrics vs GT)
        # sees the same contract as every other tracker backend
        _sx, _sy = inf_w / args.image_size, inf_h / args.image_size
        for _trk in list(tracker.tracks) + list(getattr(tracker, 'dead_tracks', [])):
            for _b in _trk.boxes:
                _b[0] *= _sx; _b[2] *= _sx
                _b[1] *= _sy; _b[3] *= _sy
    # Offline association pass. Mirrors detector_adapt_train.py's harvest-side
    # call so the eval tracker can be run under the same protocol the harvest
    # uses. Placed after finalize() and after the sam3-memory rescale, and
    # BEFORE save_tracks_to_mot(), so merged identities reach the MOT output
    # that HOTA is computed from.
    stitch_stats = None
    if getattr(args, 'tracklet_stitching', False):
        # recorded below; a stitched run must leave evidence it stitched
        if hasattr(tracker, 'stitch_tracklets'):
            stitch_stats = tracker.stitch_tracklets(
                max_gap=args.stitch_max_gap,
                dist_ratio=args.stitch_dist_ratio,
                min_component_hits=args.stitch_min_component_hits,
            )
        else:
            raise ValueError(
                f"--tracklet-stitching requested but tracker backend "
                f"'{tracker_type}' has no stitch_tracklets(); refusing to "
                f"silently report an online number as offline."
            )

    if stitch_stats:
        print(f"  [stitch] {stitch_stats.get('n_tracklets_before')} tracklets -> "
              f"{stitch_stats.get('n_tracks_after')} tracks "
              f"({stitch_stats.get('n_merges')} merges)")

    track_detections = tracker.get_track_consistent_detections()
    pred_count = len(track_detections)

    # Save MOT predictions
    pred_file = mot_dir / f"{clip_name}.txt"
    save_tracks_to_mot(tracker, pred_file, inference_size, original_size, frame_offset=actual_offset)

    # Load GT annotations (needed for metrics and diagnostics)
    gt_annotations = None
    if args.compute_metrics or args.diagnostics:
        gt_annotations = load_mot_annotations(gt_path)

        # DEBUG: Print GT and prediction coordinate info
        if args.verbose and gt_annotations:
            # Sample GT box
            sample_frame = next(iter(gt_annotations.keys()))
            sample_gt_box = gt_annotations[sample_frame][0][0]
            orig_w, orig_h = original_size
            print(f"  [DEBUG] Original size: {original_size}, Inference size: {inference_size}")
            print(f"  [DEBUG] GT box (original coords, frame {sample_frame}): {sample_gt_box}")
            print(f"  [DEBUG] mAP computed in original coordinate space for fair comparison")
            # Sample tracker box
            if tracker.tracks or tracker.dead_tracks:
                sample_track = (tracker.tracks + tracker.dead_tracks)[0]
                if sample_track.boxes and sample_track.frame_ids:
                    print(f"  [DEBUG] Tracker box (inference coords, frame {sample_track.frame_ids[0]}): {sample_track.boxes[0]}")

    # Build frame_detections dict (used by diagnostics and metrics)
    frame_detections_dict = {}
    for frame_idx, (boxes_cxcywh, scores_t) in enumerate(detections):
        frame_detections_dict[frame_idx] = (boxes_cxcywh.cpu(), scores_t.cpu())

    # Compute metrics if requested
    # For YOLO, also compute raw detection mAP (not filtered by tracking) to match
    # eval_yolo_checkpoint.py behavior.
    metrics = {}
    if args.compute_metrics and gt_annotations and compute_clip_tracking_metrics is not None:
        # Compute tracking metrics (uses tracked boxes - for MOTA, HOTA, IDF1)
        tracking_metrics = compute_clip_tracking_metrics(
            tracker=tracker,
            gt_annotations=gt_annotations,
            frame_detections=frame_detections_dict,
            frame_offset=actual_offset,
            n_frames=T,
            image_size=inference_size,
            original_size=original_size,
        )

        # Compute raw detection mAP from all detections (not filtered by tracking)
        # This enables fair comparison across all model types (SAM3, SAM3-LoRA, YOLO)
        #
        # IMPORTANT: For fair comparison, compute mAP in ORIGINAL coordinate space.
        # - YOLO: inference_size = original_size, so this is automatic
        # - SAM3: Uses square inference, but normalized [0,1] coords can be directly
        #   scaled to original dimensions (normalization undoes aspect ratio distortion)
        # Build lists for compute_clip_maps (expects xywh format in original coords)
        orig_w, orig_h = original_size

        pred_boxes_list = []
        pred_scores_list = []
        gt_boxes_list = []

        for frame_idx in range(T):
            # Get raw detections (normalized cxcywh in [0,1])
            boxes_cxcywh, scores_t = frame_detections_dict[frame_idx]

            if boxes_cxcywh.numel() > 0:
                # Convert normalized cxcywh to pixel xywh in ORIGINAL coords
                # This works for both YOLO (inf_size = orig_size) and SAM3 (square inference)
                # because normalized coords effectively encode position relative to original
                boxes_np = boxes_cxcywh.cpu().numpy()
                xywh = np.zeros_like(boxes_np)
                xywh[:, 0] = (boxes_np[:, 0] - boxes_np[:, 2] / 2) * orig_w  # x = cx - w/2
                xywh[:, 1] = (boxes_np[:, 1] - boxes_np[:, 3] / 2) * orig_h  # y = cy - h/2
                xywh[:, 2] = boxes_np[:, 2] * orig_w  # w
                xywh[:, 3] = boxes_np[:, 3] * orig_h  # h
                pred_boxes_list.append(xywh)
                pred_scores_list.append(scores_t.cpu().numpy())
            else:
                pred_boxes_list.append(np.empty((0, 4)))
                pred_scores_list.append(np.empty(0))

            # Get GT boxes for this frame (keep in original coords, as xywh)
            gt_frame_idx = frame_idx + actual_offset
            gt_boxes_and_ids = gt_annotations.get(gt_frame_idx, [])
            if gt_boxes_and_ids:
                # GT is xyxy in original coords - convert to xywh (no scaling needed)
                gt_xywh = []
                for box_xyxy, _ in gt_boxes_and_ids:
                    x1, y1, x2, y2 = box_xyxy
                    gt_xywh.append([x1, y1, x2 - x1, y2 - y1])
                gt_boxes_list.append(np.array(gt_xywh))
            else:
                gt_boxes_list.append(np.empty((0, 4)))

        # Compute raw detection mAP
        raw_maps = compute_clip_maps(pred_boxes_list, pred_scores_list, gt_boxes_list)
        raw_detection_mAP50 = raw_maps.get('mAP50', 0)

        metrics = {
            'clip_name': clip_name,
            'gt_tracks': gt_count,
            'pred_tracks': pred_count,
            'count_error': pred_count - gt_count,
            'abs_error': abs(pred_count - gt_count),
            'per_clip_mAP50': raw_detection_mAP50,  # Per-clip mAP (kept for analysis)
            'tracking_mAP50': tracking_metrics.get('mAP50', 0),  # Tracking-filtered mAP for comparison
            'HOTA': tracking_metrics.get('HOTA', 0),
            'MOTA': tracking_metrics.get('MOTA', 0),
            'IDF1': tracking_metrics.get('IDF1', 0),
            'precision': tracking_metrics.get('precision', 0),
            'recall': tracking_metrics.get('recall', 0),
            'TP': tracking_metrics.get('TP', 0),
            'FP': tracking_metrics.get('FP', 0),
            'FN': tracking_metrics.get('FN', 0),
            # association protocol evidence: present and non-null only when the
            # offline stitch actually ran on this clip
            'stitch_merges': (stitch_stats or {}).get('n_merges'),
            'stitch_tracklets_before': (stitch_stats or {}).get('n_tracklets_before'),
            # Raw data for global mAP computation
            '_pred_boxes': pred_boxes_list,
            '_pred_scores': pred_scores_list,
            '_gt_boxes': gt_boxes_list,
        }
    else:
        metrics = {
            'clip_name': clip_name,
            'gt_tracks': gt_count,
            'pred_tracks': pred_count,
            'count_error': pred_count - gt_count,
            'abs_error': abs(pred_count - gt_count),
        }

    if args.verbose:
        print(f"  GT tracks: {gt_count}, Pred tracks: {pred_count}, Error: {pred_count - gt_count:+d}")
        if args.compute_metrics and 'mAP50' in metrics:
            print(f"  mAP@50: {metrics['mAP50']:.4f}, Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}")
            if 'tracking_mAP50' in metrics:
                print(f"  (tracking_mAP50: {metrics['tracking_mAP50']:.4f} - uses filtered tracked boxes)")
            if 'HOTA' in metrics:
                print(f"  HOTA: {metrics['HOTA']:.4f}, MOTA: {metrics['MOTA']:.4f}, IDF1: {metrics['IDF1']:.4f}")

    # --- Generate diagnostics ---
    if args.diagnostics:
        output_dir = Path(args.output_dir).expanduser()
        epoch_label = args.track_config_epoch if args.track_config_epoch is not None else 0

        print(f"  Generating diagnostics for {clip_name}...")

        # Load GT using the retrain script's loader (frame-id keyed, 0-indexed)
        gt_annots_for_diag = load_mot_annotations_retrain(gt_path) if gt_path.exists() else None

        # Save per-frame diagnostic images + GIF
        # For diagnostics, pass the max dimension as image_size for compatibility
        diag_image_size = max(inf_w, inf_h)
        save_diagnostic_clip(
            clip_name=clip_name,
            frames=frames.cpu(),
            tracker=tracker,
            frame_detections=frame_detections_dict,
            output_dir=output_dir,
            epoch=epoch_label,
            image_size=diag_image_size,
            max_frames_to_save=args.diagnostic_max_frames,
            gt_annotations=gt_annots_for_diag,
            frame_offset=actual_offset,
            original_size=original_size,
            create_gif=True,
            gif_fps=args.diagnostic_gif_fps,
            create_sidebyside_gif=not args.no_sidebyside_gif,
            annotations_root=annotations_root,
            domain=args.domain,
            clip_path=clip_dir,
        )

        # Save standalone track angles plot
        save_track_angles_plot(
            clip_name=clip_name,
            epoch=epoch_label,
            tracker=tracker,
            output_dir=output_dir,
            annotations_root=annotations_root,
            domain=args.domain,
            image_size=diag_image_size,
            clip_path=clip_dir,
            max_frames=args.max_frames,
            frame_offset=actual_offset,
        )

        # Feed data into the diagnostic collector for aggregated plots
        if diag_collector is not None and gt_annots_for_diag is not None:
            orig_w, orig_h = original_size
            scale_x = inf_w / orig_w
            scale_y = inf_h / orig_h

            all_scores_for_epoch = []
            for frame_idx in range(T):
                boxes_cxcywh, scores_t = frame_detections_dict[frame_idx]
                if boxes_cxcywh.numel() > 0:
                    pred_xyxy = box_cxcywh_to_xyxy(boxes_cxcywh).numpy()
                    pred_xyxy[:, [0, 2]] *= inf_w
                    pred_xyxy[:, [1, 3]] *= inf_h
                    pred_scores_np = scores_t.numpy()
                else:
                    pred_xyxy = np.empty((0, 4))
                    pred_scores_np = np.empty((0,))

                gt_frame_idx = frame_idx + actual_offset
                gt_boxes_and_ids = gt_annots_for_diag.get(gt_frame_idx, [])
                if gt_boxes_and_ids:
                    gt_xyxy = np.array([
                        [box[0] * scale_x, box[1] * scale_y,
                         box[2] * scale_x, box[3] * scale_y]
                        for box, _ in gt_boxes_and_ids
                    ])
                else:
                    gt_xyxy = np.empty((0, 4))

                diag_collector.add_frame_detections(
                    pred_boxes=pred_xyxy,
                    pred_scores=pred_scores_np,
                    gt_boxes=gt_xyxy,
                    image_size=diag_image_size,
                    frame_idx=frame_idx,
                    clip_name=clip_name,
                    epoch=epoch_label,
                )
                all_scores_for_epoch.extend(pred_scores_np.tolist())

            diag_collector.add_epoch_scores(all_scores_for_epoch, epoch_label)

            # Track fragmentation info
            pred_track_lengths = [
                len(dets) for dets in track_detections.values()
            ]
            gt_track_ids_in_range = set()
            for frame_idx in range(T):
                gt_frame_idx = frame_idx + actual_offset
                for _, tid in gt_annots_for_diag.get(gt_frame_idx, []):
                    gt_track_ids_in_range.add(tid)
            gt_track_lengths = []
            gt_by_track: Dict[int, int] = defaultdict(int)
            for frame_idx in range(T):
                gt_frame_idx = frame_idx + actual_offset
                for _, tid in gt_annots_for_diag.get(gt_frame_idx, []):
                    gt_by_track[tid] += 1
            gt_track_lengths = list(gt_by_track.values())

            diag_collector.add_track_info(
                pred_track_lengths=pred_track_lengths,
                gt_track_lengths=gt_track_lengths,
                n_pred_tracks=pred_count,
                n_gt_tracks=gt_count,
                epoch=epoch_label,
                clip_name=clip_name,
            )

    # Clean up
    if frames is not None:
        del frames
    del detections
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics


# =============================================================================
# Track Config Loading & Interpolation
# =============================================================================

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


def _load_track_config(args) -> str:
    """
    Load tracker params from a training args.json, optionally interpolating
    based on epoch.  Mutates `args` in-place.

    Returns a short description string used for the configuration banner.
    """
    config_path = Path(args.track_config).expanduser()
    if not config_path.exists():
        raise FileNotFoundError(f"Track config not found: {config_path}")

    print(f"\n=== Loading track config from: {config_path} ===")
    with open(config_path, 'r') as f:
        train_args = json.load(f)

    # Strict params (final tracker values)
    args.track_iou_threshold = train_args.get('track_iou_threshold', args.track_iou_threshold)
    args.track_max_age = train_args.get('track_max_age', args.track_max_age)
    args.track_min_hits = train_args.get('track_min_hits', args.track_min_hits)
    args.track_high_thresh = train_args.get('track_high_thresh', args.track_high_thresh)
    args.track_low_thresh = train_args.get('track_low_thresh', args.track_low_thresh)
    args.track_angle_gate = train_args.get('track_angle_gate', args.track_angle_gate)
    args.track_type = train_args.get('tracker_type', getattr(args, 'track_type', 'kalman'))

    # SLDS params from training config
    if 'tracker_slds_modes' in train_args:
        slds_modes = train_args['tracker_slds_modes']
        # Handle both string (from JSON) and list formats
        if isinstance(slds_modes, str):
            args.track_slds_modes = [m.strip() for m in slds_modes.split(',')]
        else:
            args.track_slds_modes = slds_modes
    if 'tracker_slds_initial_mode' in train_args:
        args.track_slds_initial_mode = train_args['tracker_slds_initial_mode']

    # Kalman mixture params from training config
    if 'tracker_kalman_mix_filters' in train_args:
        mix_filters = train_args['tracker_kalman_mix_filters']
        # Handle both string (from JSON) and list formats
        if isinstance(mix_filters, str):
            args.track_kalman_mix_filters = [f.strip() for f in mix_filters.split(',')]
        else:
            args.track_kalman_mix_filters = mix_filters

    # Warmup / interpolation params (needed when --track-config-epoch is used)
    args._warmup_track_max_age = train_args.get('warmup_track_max_age', args.track_max_age)
    args._warmup_track_min_hits = train_args.get('warmup_track_min_hits', args.track_min_hits)
    args._warmup_track_high_thresh = train_args.get('warmup_track_high_thresh', args.track_high_thresh)
    args._warmup_track_low_thresh = train_args.get('warmup_track_low_thresh', args.track_low_thresh)
    args._warmup_epochs = train_args.get('warmup_epochs', 0)
    args._tracker_transition_epochs = train_args.get('tracker_transition_epochs', 5)

    # Load other training params that affect inference
    if 'text_prompt' in train_args and args.text_prompt == "sonarfish":
        args.text_prompt = train_args['text_prompt']
    if 'image_size' in train_args and args.image_size == 1008:
        args.image_size = train_args['image_size']
    if 'score_threshold' in train_args and args.score_threshold == 0.3:
        if train_args['score_threshold'] is not None:
            args.score_threshold = train_args['score_threshold']

    if args.track_config_epoch is not None:
        return f"config interpolated @ epoch {args.track_config_epoch}"
    return f"config from {config_path.name}"


def _normalize_slds_modes(modes):
    """Normalize slds_modes to a list of strings, handling various input formats."""
    if modes is None:
        return None
    if isinstance(modes, str):
        return [m.strip() for m in modes.split(',')]
    if isinstance(modes, list) and len(modes) == 1 and ',' in modes[0]:
        # Handle case where comma-separated string was passed as single CLI arg
        return [m.strip() for m in modes[0].split(',')]
    return modes


def _normalize_kalman_mix_filters(filters):
    """Normalize kalman_mix_filters to a list of strings, handling various input formats."""
    if filters is None:
        return None
    if isinstance(filters, str):
        return [f.strip() for f in filters.split(',')]
    if isinstance(filters, list) and len(filters) == 1 and ',' in filters[0]:
        # Handle case where comma-separated string was passed as single CLI arg
        return [f.strip() for f in filters[0].split(',')]
    return filters


def _build_tracker_params(args) -> Dict[str, Any]:
    """
    Build the tracker_params dict, applying epoch interpolation when both
    --track-config and --track-config-epoch are provided.
    """
    # Strict params (either from CLI or overridden by --track-config)
    strict_params = {
        'iou_threshold': args.track_iou_threshold,
        'max_age': args.track_max_age,
        'min_hits': args.track_min_hits,
        'high_thresh': args.track_high_thresh if args.track_high_thresh is not None else args.score_threshold,
        'low_thresh': args.track_low_thresh if args.track_low_thresh is not None else args.score_threshold * 0.7,
        'angle_gate_threshold': args.track_angle_gate,
        'record_gap_rehits': args.record_gap_rehits,
        'tracker_type': getattr(args, 'track_type', 'kalman'),
        'slds_modes': _normalize_slds_modes(getattr(args, 'track_slds_modes', None)),
        'slds_initial_mode': getattr(args, 'track_slds_initial_mode', 'cruise'),
        'kalman_mix_filters': _normalize_kalman_mix_filters(getattr(args, 'track_kalman_mix_filters', None)),
    }

    if args.track_config and args.track_config_epoch is not None:
        if get_tracker_params_for_epoch is None:
            raise ImportError(
                "--track-config-epoch requires get_tracker_params_for_epoch, "
                "but neither detector_adapt_train nor detector_adapt_train could be imported."
            )
        warmup_params = {
            'iou_threshold': args.track_iou_threshold,
            'max_age': getattr(args, '_warmup_track_max_age', args.track_max_age),
            'min_hits': getattr(args, '_warmup_track_min_hits', args.track_min_hits),
            'high_thresh': getattr(args, '_warmup_track_high_thresh', strict_params['high_thresh']),
            'low_thresh': getattr(args, '_warmup_track_low_thresh', strict_params['low_thresh']),
            'angle_gate_threshold': args.track_angle_gate,
        'record_gap_rehits': args.record_gap_rehits,
            'tracker_type': strict_params['tracker_type'],  # Not interpolated
        }
        warmup_epochs = getattr(args, '_warmup_epochs', 0)
        transition_epochs = getattr(args, '_tracker_transition_epochs', 5)

        tracker_params = get_tracker_params_for_epoch(
            epoch=args.track_config_epoch,
            warmup_epochs=warmup_epochs,
            transition_epochs=transition_epochs,
            warmup_params=warmup_params,
            strict_params=strict_params,
        )
        print(f"  Interpolated tracker params for epoch {args.track_config_epoch} "
              f"(warmup={warmup_epochs}, transition={transition_epochs})")
        return tracker_params

    return strict_params


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Unified fish tracking prediction script")

    # Model arguments
    parser.add_argument("--model-type", required=True,
                        choices=["sam3", "sam3-lora", "yolo", "fasterrcnn", "deformable_detr", "detfile"],
                        help="Model type")
    parser.add_argument("--detections-dir", type=str, default=None,
                        help="For --model-type detfile: directory of per-clip "
                             "precomputed detection JSONs (see DetFileDetector).")
    parser.add_argument("--checkpoint", type=str,
                        help="Model checkpoint path (required for sam3-lora and yolo)")
    parser.add_argument("--yolo-max-det", type=int, default=300,
                        help="Ultralytics max_det per frame for YOLO inference (default 300; raise for dense sets such as VISO)")
    parser.add_argument("--yolo-base-checkpoint", type=str, default=None,
                        help="Base Ultralytics YOLO checkpoint for loading custom "
                             "state_dict checkpoints (e.g., training checkpoint_epoch_XXX.pt). "
                             "If omitted, predict.py tries checkpoint['args']['yolo_checkpoint'].")

    parser.add_argument("--dump-detections", type=str, default=None,
                        help="Write raw per-clip detections to this dir in the "
                             "DetFileDetector schema, so the same inference pass can "
                             "later be replayed at a different score threshold or "
                             "tracker via --model-type detfile --detections-dir. Run "
                             "with a permissive --score-threshold (e.g. 0.001) so the "
                             "dump supports any stricter replay.")

    # Deformable DETR architecture args (auto-loaded from checkpoint when available)
    parser.add_argument("--dump-only", action="store_true",
                        help="With --dump-detections: write the raw per-clip dump and skip the "
                             "evaluation tracker, MOT output and metrics for that clip "
                             "")
    parser.add_argument("--ddetr-backbone", type=str, default=None,
                        choices=["resnet18", "resnet50", "resnet101"],
                        help="DETR backbone (default: from checkpoint or resnet50)")
    parser.add_argument("--ddetr-num-classes", type=int, default=None,
                        help="DETR num classes (default: from checkpoint or 2)")
    parser.add_argument("--ddetr-num-queries", type=int, default=None,
                        help="DETR num queries (default: from checkpoint or 300)")
    parser.add_argument("--ddetr-hidden-dim", type=int, default=None,
                        help="DETR hidden dim (default: from checkpoint or 256)")
    parser.add_argument("--ddetr-num-feature-levels", type=int, default=None,
                        help="DETR multi-scale feature levels (default: from checkpoint or 4)")
    parser.add_argument("--ddetr-target-short-edge", type=int, default=None,
                        help="Override DDT short-edge resize target (default: 800). "
                             "Increase for tiny objects (e.g. 1280 for SpotGEOv2 satellites). "
                             "Must match what was used at training time.")
    parser.add_argument("--ddetr-max-long-edge", type=int, default=None,
                        help="Override DDT long-edge cap (default: 1332). "
                             "Should scale with --ddetr-target-short-edge "
                             "(rule of thumb: ~1.6x).")
    parser.add_argument("--ddetr-hsa-slots", type=int, default=0,
                        help="CGSA-port checkpoints: number of HSA slots fused into the "
                             "decoder (auto-detected from slot_mapper keys; 25 = CGSA)")
    parser.add_argument("--ddetr-hsa-ckpt", type=str, default=None,
                        help="CGSA-port: adapted DINOSAUR state dict (dinosaur_last.pth)")
    parser.add_argument("--ddetr-dino-weights", type=str, default=None,
                        help="CGSA-port: dino_vitbase16_pretrain.pth for the frozen HSA encoder")

    # Data arguments
    parser.add_argument("--domain", required=True,
                        help="Domain name (e.g., kenai-channel)")
    parser.add_argument("--video-root", required=True,
                        help="Root directory with domain/clip structure")
    parser.add_argument("--annotations-root", required=True,
                        help="Root directory with MOT annotations")
    parser.add_argument("--output-dir", required=True,
                        help="Output directory for MOT predictions")

    # Clip selection
    parser.add_argument("--clip-name", type=str,
                        help="Optional: run on single clip only")

    # Cross-validation split arguments
    parser.add_argument("--cv-split-file", type=str, default=None,
                        help="Path to CV split JSON file (from exp_rolling_cv_splits.py). "
                             "Filters clips to those in the selected split.")
    parser.add_argument("--cv-eval-split", type=str, default="test",
                        choices=["train", "val", "test"],
                        help="Which split to evaluate (default: test). Only used with --cv-split-file.")

    # Detection arguments
    parser.add_argument("--text-prompt", default="sonarfish",
                        help="Text prompt for SAM3 (default: sonarfish)")
    parser.add_argument("--score-threshold", type=float, default=0.3,
                        help="Detection confidence threshold (default: 0.3)")
    parser.add_argument("--image-size", type=int, default=1008,
                        help="Image size for inference (default: 1008, must be divisible by 14 for SAM3)")

    # Frame selection
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Maximum number of frames per clip")
    parser.add_argument("--frame-offset", type=int, default=0,
                        help="Frame offset to start from (default: 0)")
    parser.add_argument("--auto-frame-offset", type=int, default=None,
                        help="Auto-position each clip's window to start N frames before the "
                             "first GT track (same semantics as the trainer's "
                             "--auto-frame-offset). Overrides --frame-offset when set.")

    # LoRA arguments
    parser.add_argument("--lora-rank", type=int, default=8,
                        help="LoRA rank (default: 8)")
    parser.add_argument("--lora-alpha", type=int, default=16,
                        help="LoRA alpha (default: 16)")

    # Tracker arguments
    parser.add_argument("--track-iou-threshold", type=float, default=0.3,
                        help="IoU threshold for tracking (default: 0.3)")
    parser.add_argument("--track-max-age", type=int, default=30,
                        help="Max age for tracks (default: 30)")
    parser.add_argument("--track-min-hits", type=int, default=3,
                        help="Min hits for valid tracks (default: 3)")
    parser.add_argument("--track-high-thresh", type=float, default=None,
                        help="High confidence threshold (default: score_threshold)")
    parser.add_argument("--track-low-thresh", type=float, default=None,
                        help="Low confidence threshold (default: score_threshold * 0.7)")
    parser.add_argument("--test-time-rescoring", action="store_true",
                        help="Seq-NMS-style tubelet re-scoring of the detections before the eval tracker "
                             "(testtime_rescore.py; recipe fixed on kenai-val: avg, k 5, low 0.01, min_len 2). "
                             "Default OFF; --dump-detections always writes the RAW detections.")
    parser.add_argument("--ttr-mode", choices=["avg", "boost", "logit"], default="avg")
    parser.add_argument("--ttr-k", type=int, default=5, help="half-window along the tubelet; <0 = whole tubelet")
    parser.add_argument("--ttr-low", type=float, default=0.01, help="linking low gate (pool floor)")
    parser.add_argument("--ttr-high", type=float, default=0.3, help="linking high gate")
    parser.add_argument("--ttr-min-len", type=int, default=2)
    parser.add_argument("--ttr-gamma", type=float, default=1.0, help="multiplier for detections on no tubelet")
    parser.add_argument("--ttr-no-backward", action="store_true")
    parser.add_argument("--record-gap-rehits", action="store_true",
                        help="Eval tracker records the first re-detection after a gap (opt-in; changes HOTA for every row, keep OFF for matched evals)")
    parser.add_argument("--track-angle-gate", type=float, default=180.0,
                        help="Angle gate threshold in degrees (default: 180.0)")
    # --- offline (stitched) evaluation ---------------------------------
    # Flag names match detector_adapt_train.py's, and the ALGORITHM is the same
    # (TrackManager.stitch_tracklets). The GEOMETRY is not identical: the harvest
    # stitches in the square model canvas (both axes scaled by --image-size),
    # while evaluation stitches in aspect-correct original pixels, which is the
    # space GT and HOTA live in. --stitch-dist-ratio is a ratio to the box
    # diagonal, so it is scale-free but not aspect-free; on non-square frames the
    # two sides apply a slightly different gate. Do not describe the two as the
    # identical protocol -- describe eval as the same association run in the
    # evaluation coordinate space.
    parser.add_argument("--tracklet-stitching", action="store_true",
                        help="Offline evaluation: after each clip's causal tracking pass, merge "
                             "fragmented tracklets whose endpoints align under constant-velocity "
                             "extrapolation (TrackManager.stitch_tracklets, Hungarian assignment) "
                             "before metrics are computed. Off by default, which is the causal "
                             "online protocol. No synthetic boxes are created; merging only makes "
                             "surviving tracks longer-lived.")
    parser.add_argument("--stitch-max-gap", type=int, default=30,
                        help="Max temporal gap (frames) between tracklets eligible for stitching (default: 30)")
    parser.add_argument("--stitch-dist-ratio", type=float, default=2.0,
                        help="Max extrapolated-center distance for stitching, as a multiple of the "
                             "earlier tracklet's last box diagonal (default: 2.0)")
    parser.add_argument("--stitch-min-component-hits", type=int, default=2,
                        help="Minimum tracklet `hits` to participate in stitching (default: 2)")
    parser.add_argument("--track-type", type=str, default="kalman",
                        choices=["kalman", "bytetrack", "slds", "kalman_mixture", "sam3", "sam3-memory"],
                        help="Tracker backend: 'kalman' (default, angle-gated), 'bytetrack', 'slds', "
                             "'kalman_mixture', 'sam3' (greedy box-IoU stand-in, no memory), or "
                             "'sam3-memory' (SAM3's REAL memory tracker: track_step propagation with "
                             "periodic detection re-anchoring; exercises tracker.* LoRA if present; "
                             "requires sam3/sam3-lora model)")
    parser.add_argument("--sam3-anchor-interval", type=int, default=5,
                        help="sam3-memory: re-anchor a track's memory on its matched detection "
                             "every N hits (default 5)")
    parser.add_argument("--sam3-max-live-tracks", type=int, default=128,
                        help="sam3-memory: cap on concurrently live tracks (each costs one "
                             "track_step per frame); new seeds are skipped at the cap")
    parser.add_argument("--track-slds-modes", type=str, nargs="+", default=None,
                        help="SLDS dynamics modes (default: all modes). "
                             "Choices: cruise, dart, hover, current_fast, current_slow")
    parser.add_argument("--track-slds-initial-mode", type=str, default="cruise",
                        help="Initial SLDS dynamics mode (default: cruise)")
    parser.add_argument("--track-kalman-mix-filters", type=str, default=None,
                        help="Comma-separated list of Kalman mixture filter configs "
                             "(e.g., 'low_noise,medium_noise,high_noise,directional'). "
                             "Only used when --track-type=kalman_mixture")

    # Track config from training run (overrides individual tracker args)
    parser.add_argument("--track-config", type=str, default=None,
                        help="Path to training args.json to load tracker params from. "
                             "Overrides individual --track-* args with values from the training config. "
                             "Supports epoch-based interpolation when combined with --track-config-epoch.")
    parser.add_argument("--track-config-epoch", type=int, default=None,
                        help="Epoch number for tracker param interpolation when using --track-config. "
                             "Interpolates between warmup and strict params based on the training schedule. "
                             "If not set, uses the strict (final) tracker params.")

    # Diagnostics
    parser.add_argument("--diagnostics", action="store_true",
                        help="Generate training-style diagnostics: per-frame TP/FP/FN visualizations, "
                             "GIFs, side-by-side track angle GIFs, and aggregated analysis plots "
                             "(confidence calibration, spatial heatmaps, score histograms, "
                             "track fragmentation, box quality, FP/FN analysis).")
    parser.add_argument("--diagnostic-max-frames", type=int, default=None,
                        help="Max frames to save per clip for diagnostics (None = all frames)")
    parser.add_argument("--diagnostic-gif-fps", type=int, default=10,
                        help="FPS for diagnostic GIFs (default: 10)")
    parser.add_argument("--no-sidebyside-gif", action="store_true",
                        help="Skip creating side-by-side GIFs with track angle plots")

    # Metrics
    parser.add_argument("--compute-metrics", action="store_true",
                        help="Compute and display metrics")

    # Performance
    parser.add_argument("--amp", action="store_true",
                        help="Use automatic mixed precision")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-clip progress")

    args = parser.parse_args()

    # Load track config from file if provided
    _track_config_source = "CLI args"
    if args.track_config:
        _track_config_source = _load_track_config(args)

    # Validate SAM3 tracker requires SAM3 model
    if (getattr(args, 'track_type', 'kalman') in ('sam3', 'sam3-memory')
            and args.model_type not in ('sam3', 'sam3-lora')):
        parser.error(f"--track-type {args.track_type} requires --model-type sam3 or sam3-lora")
    if getattr(args, 'track_type', 'kalman') == 'sam3-memory' and SAM3MemoryTrackerEval is None:
        parser.error("--track-type sam3-memory: sam3_memory_tracker_eval could not be imported")

    # Setup device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Setup paths
    video_root = Path(args.video_root).expanduser()
    domain_dir = video_root / args.domain
    annotations_root = Path(args.annotations_root).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    ensure_dir(str(output_dir))

    # MOT output directory
    mot_dir = output_dir / args.domain / "preds"
    mot_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Configuration ===")
    print(f"  Model type: {args.model_type}")
    if args.checkpoint:
        print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Domain: {args.domain}")
    print(f"  Video root: {domain_dir}")
    print(f"  Annotations: {annotations_root}")
    print(f"  Output: {mot_dir}")
    print(f"  Score threshold: {args.score_threshold}")
    if args.diagnostics:
        print(f"  Diagnostics: ENABLED")

    # Load clips
    clip_dirs = list_clip_dirs(domain_dir)
    if not clip_dirs:
        print(f"ERROR: No clips found in {domain_dir}")
        return

    # Filter to single clip if specified
    if args.clip_name:
        matching_clips = [d for d in clip_dirs if d.name == args.clip_name]
        if not matching_clips:
            print(f"ERROR: Clip '{args.clip_name}' not found in {domain_dir}")
            print(f"Available clips: {[d.name for d in clip_dirs[:5]]}...")
            return
        clip_dirs = matching_clips
        print(f"\nRunning on single clip: {args.clip_name}")
    elif args.cv_split_file:
        with open(args.cv_split_file, 'r') as f:
            cv_split_data = json.load(f)
        eval_split = args.cv_eval_split
        if eval_split == 'train':
            eval_clips = set(cv_split_data['train_clips'])
        elif eval_split == 'val':
            eval_clips = set(cv_split_data['val_clips'])
        else:
            eval_clips = set(cv_split_data['test_clips'])
        clip_dirs = [d for d in clip_dirs if d.name in eval_clips]
        print(f"\nCV split ({eval_split}): {len(clip_dirs)} clips from {args.cv_split_file}")
    else:
        print(f"\nFound {len(clip_dirs)} clips to process")

    # Load model
    detector = load_model(args, device)

    # Setup tracker parameters
    tracker_params = _build_tracker_params(args)

    print(f"\n=== Tracker Configuration ({_track_config_source}) ===")
    print(f"  Tracker type: {tracker_params.get('tracker_type', 'kalman')}")
    print(f"  IoU threshold: {tracker_params['iou_threshold']}")
    print(f"  Max age: {tracker_params['max_age']}")
    print(f"  Min hits: {tracker_params['min_hits']}")
    print(f"  High thresh: {tracker_params['high_thresh']:.3f}")
    print(f"  Low thresh: {tracker_params['low_thresh']:.3f}")
    print(f"  Angle gate: {tracker_params['angle_gate_threshold']:.1f}°")

    # Initialize diagnostic collector if diagnostics enabled
    if args.diagnostics and not HAS_DIAGNOSTICS:
        print("ERROR: --diagnostics requires detector_adapt_train module (not available in DDT env)")
        print("  Run without --diagnostics, or use the SAM3 conda environment.")
        return
    diag_collector = DiagnosticCollector() if args.diagnostics else None

    # Process clips
    print("\n=== Processing clips ===")
    total_gt_tracks = 0
    total_pred_tracks = 0
    per_clip_metrics = []

    skipped_clips = 0
    for clip_dir in tqdm(clip_dirs, desc="Processing clips"):
        metrics = process_clip(
            clip_dir, detector, args, device,
            tracker_params, mot_dir, annotations_root,
            diag_collector=diag_collector,
        )

        if metrics is None:
            skipped_clips += 1
            continue

        total_gt_tracks += metrics['gt_tracks']
        total_pred_tracks += metrics['pred_tracks']
        per_clip_metrics.append(metrics)

    # Aggregate and display metrics
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)

    # Count metrics
    count_errors = [m['count_error'] for m in per_clip_metrics]
    abs_errors = [m['abs_error'] for m in per_clip_metrics]

    total_count_error = total_pred_tracks - total_gt_tracks
    mae = np.mean(abs_errors) if abs_errors else 0.0
    rmse = np.sqrt(np.mean([e**2 for e in count_errors])) if count_errors else 0.0
    exact_matches = sum(1 for e in count_errors if e == 0)
    within_one = sum(1 for e in abs_errors if e <= 1)

    n_evaluated = len(per_clip_metrics)
    print(f"\n=== Count Metrics ===")
    if skipped_clips:
        print(f"  Skipped clips (no frames): {skipped_clips}")
    print(f"  Evaluated clips:   {n_evaluated}")
    print(f"  Total GT tracks:   {total_gt_tracks}")
    print(f"  Total pred tracks: {total_pred_tracks}")
    print(f"  Total error:       {total_count_error:+d}")
    print(f"  MAE:               {mae:.2f}")
    print(f"  RMSE:              {rmse:.2f}")
    print(f"  Exact matches:     {exact_matches}/{n_evaluated} ({100*exact_matches/max(n_evaluated,1):.1f}%)")
    print(f"  Within 1:          {within_one}/{n_evaluated} ({100*within_one/max(n_evaluated,1):.1f}%)")

    # Detection and tracking metrics (if computed)
    if args.compute_metrics:
        # Compute GLOBAL mAP (Pascal VOC style - pools all predictions across clips)
        clips_data_for_global_map = [
            {
                'pred_boxes': m.get('_pred_boxes', []),
                'pred_scores': m.get('_pred_scores', []),
                'gt_boxes': m.get('_gt_boxes', []),
            }
            for m in per_clip_metrics
            if '_pred_boxes' in m
        ]
        mAP50 = compute_global_map(clips_data_for_global_map, iou_threshold=0.5)

        # Per-clip mAP average (for comparison/analysis)
        per_clip_map50_values = [m.get('per_clip_mAP50', 0) for m in per_clip_metrics]
        per_clip_mAP50_avg = np.mean(per_clip_map50_values) if per_clip_map50_values else 0.0

        precision_values = [m.get('precision', 0) for m in per_clip_metrics]
        recall_values = [m.get('recall', 0) for m in per_clip_metrics]
        tp_values = [m.get('TP', 0) for m in per_clip_metrics]
        fp_values = [m.get('FP', 0) for m in per_clip_metrics]
        fn_values = [m.get('FN', 0) for m in per_clip_metrics]
        hota_values = [m.get('HOTA', 0) for m in per_clip_metrics if 'HOTA' in m]
        mota_values = [m.get('MOTA', 0) for m in per_clip_metrics if 'MOTA' in m]
        idf1_values = [m.get('IDF1', 0) for m in per_clip_metrics if 'IDF1' in m]

        precision = np.mean(precision_values) if precision_values else 0.0
        recall = np.mean(recall_values) if recall_values else 0.0
        total_tp = sum(tp_values)
        total_fp = sum(fp_values)
        total_fn = sum(fn_values)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)

        print(f"\n=== Detection Metrics ===")
        print(f"  mAP@50:    {mAP50:.4f}")
        print(f"  (per_clip_mAP50_avg: {per_clip_mAP50_avg:.4f} - averaged per-clip mAPs)")
        tracking_map50_values = [m.get('tracking_mAP50', 0) for m in per_clip_metrics]
        tracking_mAP50 = np.mean(tracking_map50_values) if tracking_map50_values else 0.0
        print(f"  (tracking_mAP50: {tracking_mAP50:.4f} - uses filtered tracked boxes)")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1:        {f1:.4f}")
        print(f"  TP: {total_tp}, FP: {total_fp}, FN: {total_fn}")

        if hota_values:
            hota = np.mean(hota_values)
            mota = np.mean(mota_values)
            idf1 = np.mean(idf1_values)
            print(f"\n=== Tracking Quality Metrics (averaged across clips) ===")
            print(f"  HOTA: {hota:.4f}")
            print(f"  MOTA: {mota:.4f}")
            print(f"  IDF1: {idf1:.4f}")

    # Clean up raw data from per_clip_metrics before saving (not JSON serializable)
    per_clip_metrics_clean = []
    for m in per_clip_metrics:
        m_clean = {k: v for k, v in m.items() if not k.startswith('_')}
        per_clip_metrics_clean.append(m_clean)

    # Save results
    results = {
        'model_type': args.model_type,
        'checkpoint': str(args.checkpoint) if args.checkpoint else None,
        'domain': args.domain,
        'num_clips': len(clip_dirs),
        'score_threshold': args.score_threshold,
        'tracker_params': tracker_params,
        # association protocol, recorded separately from tracker_params because
        # the epoch-interpolated path interpolates that dict key-by-key
        'association': {
            'tracklet_stitching': bool(getattr(args, 'tracklet_stitching', False)),
            'stitch_max_gap': args.stitch_max_gap if getattr(args, 'tracklet_stitching', False) else None,
            'stitch_dist_ratio': args.stitch_dist_ratio if getattr(args, 'tracklet_stitching', False) else None,
            'stitch_min_component_hits': args.stitch_min_component_hits if getattr(args, 'tracklet_stitching', False) else None,
        },
        'counting': {
            'total_gt_tracks': int(total_gt_tracks),
            'total_pred_tracks': int(total_pred_tracks),
            'total_error': int(total_count_error),
            'mae': float(mae),
            'rmse': float(rmse),
            'exact_matches': int(exact_matches),
            'within_one': int(within_one),
        },
        'per_clip': per_clip_metrics_clean,
    }

    if args.compute_metrics:
        results['detection'] = {
            'mAP50': float(mAP50),  # Global mAP (Pascal VOC style)
            'per_clip_mAP50_avg': float(per_clip_mAP50_avg),  # Average of per-clip mAPs
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'TP': int(total_tp),
            'FP': int(total_fp),
            'FN': int(total_fn),
        }
        if hota_values:
            results['tracking_quality'] = {
                'HOTA': float(hota),
                'MOTA': float(mota),
                'IDF1': float(idf1),
            }

    results_file = output_dir / f"results_{args.domain}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {results_file}")
    print(f"MOT predictions saved to: {mot_dir}")

    # Save aggregated diagnostic plots
    if args.diagnostics and diag_collector is not None:
        print("\n=== Saving aggregated diagnostics ===")
        save_all_diagnostics(diag_collector, output_dir)


if __name__ == "__main__":
    main()
