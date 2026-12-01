#!/usr/bin/env python3
"""
Centralized tracker configuration for consistent tracking across all scripts.

This file provides a single source of truth for the default tracking parameters used by
the trainer, the predictor and tracking_utils.py in this package. The launch scripts override them per dataset.

Modify these values to change tracking behavior globally.
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union


@dataclass
class TrackerConfig:
    """Configuration for multi-object tracking."""

    # IoU threshold for track association
    # Lower values = more permissive matching (easier to continue tracks)
    iou_threshold: float = 0.01

    # Maximum frames without detection before track is terminated
    # Higher values = tracks persist longer through occlusions
    max_age: int = 10

    # Minimum hits (detections) required for a track to be considered valid
    # Higher values = more confident tracks, fewer false positives
    min_hits: int = 11

    # High confidence threshold - only detections >= this can START new tracks
    # This prevents low-confidence false positives from creating tracks
    conf_thres_high: float = 0.002

    # Low confidence threshold - detections >= this can EXTEND existing tracks
    # Allows tracks to continue through brief low-confidence periods
    conf_thres_low: float = 0.001

    # Maximum angle deviation (degrees) for matching detections to tracks
    # Helps reject detections that don't follow the track's motion pattern
    # Set to 0 to disable angle gating
    angle_gate_threshold: float = 30.0

    # Maximum angle velocity (degrees per frame) for track association
    # Prevents ID switches where a track jumps to a different fish
    # Real fish don't make sudden 40+ deg/frame direction changes
    # Set to 0 to disable this constraint
    angle_velocity_threshold: float = 15.0

    # Minimum number of valid tracks required for a clip to be used in training
    # Clips with fewer valid tracks are skipped
    min_valid_tracks: int = 0

    # Tracker backend type:
    # - "kalman": Custom Kalman filter with angle-based gating (fish-specific)
    # - "bytetrack": ByteTrack-style two-stage high/low confidence association
    # - "slds": Switching Linear Dynamical System (multiple dynamics modes)
    # - "kalman_mixture": Mixture of Kalman filters with confidence-based selection
    tracker_type: str = "kalman"

    # SLDS-specific options
    slds_modes: str = "cruise,dart,hover,current_fast,current_slow"  # Comma-separated
    slds_initial_mode: str = "cruise"

    # Kalman mixture options
    kalman_mix_filters: str = "low_noise,medium_noise,high_noise,directional"  # Comma-separated


# Default configuration instance - use this in all scripts
DEFAULT_TRACKER_CONFIG = TrackerConfig()


# Legacy constants for backward compatibility
# These are kept for any code that imports them directly
DEFAULT_IOU_THRESHOLD = DEFAULT_TRACKER_CONFIG.iou_threshold
DEFAULT_MAX_AGE = DEFAULT_TRACKER_CONFIG.max_age
DEFAULT_MIN_HITS = DEFAULT_TRACKER_CONFIG.min_hits
DEFAULT_CONF_THRES_HIGH = DEFAULT_TRACKER_CONFIG.conf_thres_high
DEFAULT_CONF_THRES_LOW = DEFAULT_TRACKER_CONFIG.conf_thres_low
DEFAULT_ANGLE_GATE_THRESHOLD = DEFAULT_TRACKER_CONFIG.angle_gate_threshold
DEFAULT_ANGLE_VELOCITY_THRESHOLD = DEFAULT_TRACKER_CONFIG.angle_velocity_threshold
DEFAULT_MIN_VALID_TRACKS = DEFAULT_TRACKER_CONFIG.min_valid_tracks
DEFAULT_TRACKER_TYPE = DEFAULT_TRACKER_CONFIG.tracker_type
DEFAULT_SLDS_MODES = DEFAULT_TRACKER_CONFIG.slds_modes
DEFAULT_SLDS_INITIAL_MODE = DEFAULT_TRACKER_CONFIG.slds_initial_mode
DEFAULT_KALMAN_MIX_FILTERS = DEFAULT_TRACKER_CONFIG.kalman_mix_filters


def get_tracker_config(
    iou_threshold: Optional[float] = None,
    max_age: Optional[int] = None,
    min_hits: Optional[int] = None,
    high_thresh: Optional[float] = None,
    low_thresh: Optional[float] = None,
    angle_gate_threshold: Optional[float] = None,
    angle_velocity_threshold: Optional[float] = None,
    min_valid_tracks: Optional[int] = None,
    tracker_type: Optional[str] = None,
    slds_modes: Optional[str] = None,
    slds_initial_mode: Optional[str] = None,
    kalman_mix_filters: Optional[str] = None,
) -> TrackerConfig:
    """
    Create a TrackerConfig with optional overrides.

    Any parameter not provided will use the default value.

    Args:
        iou_threshold: IoU threshold for track association
        max_age: Max frames without detection before track dies
        min_hits: Minimum hits for valid track
        high_thresh: High confidence threshold (for starting tracks)
        low_thresh: Low confidence threshold (for extending tracks)
        angle_gate_threshold: Max angle deviation for matching
        angle_velocity_threshold: Max angle change rate (deg/frame)
        min_valid_tracks: Minimum valid tracks required
        tracker_type: "kalman" (default) or "bytetrack"

    Returns:
        TrackerConfig instance with specified values
    """
    return TrackerConfig(
        iou_threshold=iou_threshold if iou_threshold is not None else DEFAULT_IOU_THRESHOLD,
        max_age=max_age if max_age is not None else DEFAULT_MAX_AGE,
        min_hits=min_hits if min_hits is not None else DEFAULT_MIN_HITS,
        conf_thres_high=high_thresh if high_thresh is not None else DEFAULT_CONF_THRES_HIGH,
        conf_thres_low=low_thresh if low_thresh is not None else DEFAULT_CONF_THRES_LOW,
        angle_gate_threshold=angle_gate_threshold if angle_gate_threshold is not None else DEFAULT_ANGLE_GATE_THRESHOLD,
        angle_velocity_threshold=angle_velocity_threshold if angle_velocity_threshold is not None else DEFAULT_ANGLE_VELOCITY_THRESHOLD,
        min_valid_tracks=min_valid_tracks if min_valid_tracks is not None else DEFAULT_MIN_VALID_TRACKS,
        tracker_type=tracker_type if tracker_type is not None else DEFAULT_TRACKER_TYPE,
        slds_modes=slds_modes if slds_modes is not None else DEFAULT_SLDS_MODES,
        slds_initial_mode=slds_initial_mode if slds_initial_mode is not None else DEFAULT_SLDS_INITIAL_MODE,
        kalman_mix_filters=kalman_mix_filters if kalman_mix_filters is not None else DEFAULT_KALMAN_MIX_FILTERS,
    )


def add_tracker_args(parser, prefix: str = "tracker"):
    """
    Add tracker-related arguments to an argparse parser.

    Args:
        parser: argparse.ArgumentParser instance
        prefix: Prefix for argument names (e.g., "tracker" -> "--tracker-min-hits")

    Returns:
        parser with added arguments
    """
    parser.add_argument(
        f"--{prefix}-config", type=str, default=None,
        help="Load tracker config from a saved args.json file (overrides individual tracker args)"
    )
    parser.add_argument(
        f"--{prefix}-min-hits", type=int, default=DEFAULT_MIN_HITS,
        help=f"Minimum hits for valid tracks (default: {DEFAULT_MIN_HITS})"
    )
    parser.add_argument(
        f"--{prefix}-max-age", type=int, default=DEFAULT_MAX_AGE,
        help=f"Maximum frames without detection before track dies (default: {DEFAULT_MAX_AGE})"
    )
    parser.add_argument(
        f"--{prefix}-high-thresh", type=float, default=DEFAULT_CONF_THRES_HIGH,
        help=f"High confidence threshold for tracking (default: {DEFAULT_CONF_THRES_HIGH})"
    )
    parser.add_argument(
        f"--{prefix}-low-thresh", type=float, default=DEFAULT_CONF_THRES_LOW,
        help=f"Low confidence threshold for tracking (default: {DEFAULT_CONF_THRES_LOW})"
    )
    parser.add_argument(
        f"--{prefix}-iou-threshold", type=float, default=DEFAULT_IOU_THRESHOLD,
        help=f"IoU threshold for track association (default: {DEFAULT_IOU_THRESHOLD})"
    )
    parser.add_argument(
        f"--{prefix}-angle-gate", type=float, default=DEFAULT_ANGLE_GATE_THRESHOLD,
        help=f"Max angle deviation (degrees) for matching detections to tracks (default: {DEFAULT_ANGLE_GATE_THRESHOLD}, 0=disable)"
    )
    parser.add_argument(
        f"--{prefix}-angle-velocity", type=float, default=DEFAULT_ANGLE_VELOCITY_THRESHOLD,
        help=f"Max angle velocity (deg/frame) for track association (default: {DEFAULT_ANGLE_VELOCITY_THRESHOLD}, 0=disable)"
    )
    parser.add_argument(
        f"--{prefix}-type", type=str, default=DEFAULT_TRACKER_TYPE,
        choices=["kalman", "bytetrack", "slds", "kalman_mixture"],
        help=f"Tracker backend type (default: {DEFAULT_TRACKER_TYPE})"
    )
    parser.add_argument(
        f"--{prefix}-slds-modes", type=str, default="cruise,dart,hover,current_fast,current_slow",
        help="SLDS dynamics modes (comma-separated)"
    )
    parser.add_argument(
        f"--{prefix}-slds-initial-mode", type=str, default="cruise",
        help="SLDS initial mode"
    )
    parser.add_argument(
        f"--{prefix}-kalman-mix-filters", type=str, default="low_noise,medium_noise,high_noise,directional",
        help="Kalman mixture filter configs (comma-separated)"
    )
    return parser


def tracker_config_from_args(args, prefix: str = "tracker") -> TrackerConfig:
    """
    Create a TrackerConfig from parsed argparse arguments.

    If --tracker-config is provided, loads from that file.
    Otherwise, uses individual tracker arguments.

    Args:
        args: Parsed argparse namespace
        prefix: Prefix used when adding arguments

    Returns:
        TrackerConfig instance
    """
    # Check if a config file was provided
    config_path = getattr(args, f"{prefix}_config", None)
    if config_path:
        print(f"[tracker_config] Loading tracker config from: {config_path}")
        return load_tracker_config_from_file(config_path)

    def get_arg(name):
        attr_name = f"{prefix}_{name}".replace("-", "_")
        return getattr(args, attr_name, None)

    return get_tracker_config(
        iou_threshold=get_arg("iou_threshold"),
        max_age=get_arg("max_age"),
        min_hits=get_arg("min_hits"),
        high_thresh=get_arg("high_thresh"),
        low_thresh=get_arg("low_thresh"),
        angle_gate_threshold=get_arg("angle_gate"),
        angle_velocity_threshold=get_arg("angle_velocity"),
        min_valid_tracks=getattr(args, "min_valid_tracks", None),
        tracker_type=get_arg("type"),
        slds_modes=get_arg("slds_modes"),
        slds_initial_mode=get_arg("slds_initial_mode"),
        kalman_mix_filters=get_arg("kalman_mix_filters"),
    )


def print_tracker_config(config: TrackerConfig, title: str = "Tracker Configuration"):
    """Print tracker configuration in a formatted way."""
    print(f"\n=== {title} ===")
    print(f"  tracker_type:            {config.tracker_type}")
    print(f"  iou_threshold:           {config.iou_threshold}")
    print(f"  max_age:                 {config.max_age}")
    print(f"  min_hits:                {config.min_hits}")
    print(f"  conf_thres_high:         {config.conf_thres_high}")
    print(f"  conf_thres_low:          {config.conf_thres_low}")
    print(f"  angle_gate_threshold:    {config.angle_gate_threshold}")
    print(f"  angle_velocity_threshold: {config.angle_velocity_threshold}")
    print(f"  min_valid_tracks:        {config.min_valid_tracks}")
    if config.tracker_type == "slds":
        print(f"  slds_modes:              {config.slds_modes}")
        print(f"  slds_initial_mode:       {config.slds_initial_mode}")
    if config.tracker_type == "kalman_mixture":
        print(f"  kalman_mix_filters:      {config.kalman_mix_filters}")


def load_tracker_config_from_file(config_path: Union[str, Path]) -> TrackerConfig:
    """
    Load tracker configuration from a saved args.json file.

    Supports the format used by train_uda_TS_yolo_sam_with_tracks.py which saves
    tracking parameters with 'track_' prefix (e.g., track_iou_threshold, track_max_age).

    Args:
        config_path: Path to JSON config file (e.g., args.json from a training run)

    Returns:
        TrackerConfig instance with values from the file

    Example:
        config = load_tracker_config_from_file(
            "/path/to/uda-TS-yolo-sam-with-tracks-cfc++/kenai-channel/args.json"
        )
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        data = json.load(f)

    # Map from args.json keys to TrackerConfig fields
    # The training script uses 'track_' prefix for tracking params
    return TrackerConfig(
        iou_threshold=data.get("track_iou_threshold", DEFAULT_IOU_THRESHOLD),
        max_age=data.get("track_max_age", DEFAULT_MAX_AGE),
        min_hits=data.get("track_min_hits", DEFAULT_MIN_HITS),
        conf_thres_high=data.get("track_high_thresh", DEFAULT_CONF_THRES_HIGH),
        conf_thres_low=data.get("track_low_thresh", DEFAULT_CONF_THRES_LOW),
        angle_gate_threshold=data.get("track_angle_gate", DEFAULT_ANGLE_GATE_THRESHOLD),
        angle_velocity_threshold=data.get("track_angle_velocity", DEFAULT_ANGLE_VELOCITY_THRESHOLD),
        min_valid_tracks=data.get("min_valid_tracks", DEFAULT_MIN_VALID_TRACKS),
        tracker_type=data.get("tracker_type", DEFAULT_TRACKER_TYPE),
        slds_modes=data.get("tracker_slds_modes", DEFAULT_SLDS_MODES),
        slds_initial_mode=data.get("tracker_slds_initial_mode", DEFAULT_SLDS_INITIAL_MODE),
        kalman_mix_filters=data.get("tracker_kalman_mix_filters", DEFAULT_KALMAN_MIX_FILTERS),
    )
