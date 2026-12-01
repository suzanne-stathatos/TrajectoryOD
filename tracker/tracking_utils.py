#!/usr/bin/env python3
"""
Shared tracking utilities for multi-object tracking (MOT).

This module contains:
- KalmanBoxTracker: Kalman filter-based tracker for single objects
- TrackManager: Multi-object tracker with IoU-based assignment
- MOT file I/O utilities

TrackManager supports two tracker backends:
- "kalman" (default): Custom Kalman filter with angle-based gating for fish tracking
- "bytetrack": ByteTrack-style two-stage association (high/low confidence)

These classes can be used across different evaluation and training scripts.
"""
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Literal

import numpy as np

# Import centralized tracker configuration
from .config import (
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_MAX_AGE,
    DEFAULT_MIN_HITS,
    DEFAULT_CONF_THRES_HIGH,
    DEFAULT_CONF_THRES_LOW,
    DEFAULT_ANGLE_GATE_THRESHOLD,
    DEFAULT_ANGLE_VELOCITY_THRESHOLD,
)

# ByteTrack imports are deferred to avoid dependency issues
# They're only needed when tracker_type="bytetrack" is used
ByteTrackAssociate = None
ByteTrackKalmanBoxTracker = None

# SLDS and Kalman Mixture imports are deferred similarly
SLDSTrackManager = None
KalmanMixtureTrackManager = None


def _get_bytetrack_classes():
    """Lazy import of ByteTrack classes to avoid filterpy dependency when not needed."""
    global ByteTrackAssociate, ByteTrackKalmanBoxTracker
    if ByteTrackAssociate is None:
        from .bytetrack import Associate as _Associate, KalmanBoxTracker as _KalmanBoxTracker
        ByteTrackAssociate = _Associate
        ByteTrackKalmanBoxTracker = _KalmanBoxTracker
    return ByteTrackAssociate, ByteTrackKalmanBoxTracker


def _get_slds_tracker_class():
    """Lazy import of SLDS tracker class."""
    global SLDSTrackManager
    if SLDSTrackManager is None:
        from .slds import SLDSTrackManager as _SLDSTrackManager
        SLDSTrackManager = _SLDSTrackManager
    return SLDSTrackManager


def _get_kalman_mixture_tracker_class():
    """Lazy import of Kalman Mixture tracker class."""
    global KalmanMixtureTrackManager
    if KalmanMixtureTrackManager is None:
        from .kalman_mixture import KalmanMixtureTrackManager as _KalmanMixtureTrackManager
        KalmanMixtureTrackManager = _KalmanMixtureTrackManager
    return KalmanMixtureTrackManager


class KalmanBoxTracker:
    """
    Kalman Filter based tracker for a single object with angle tracking.
    
    State: [x_center, y_center, area, aspect_ratio, angle, vx, vy, va, v_angle]
    Measurement: [x_center, y_center, area, aspect_ratio, angle]
    
    The angle is computed from the box's x-position relative to frame center,
    mapped to [-90, 90] degrees. This helps track fish that move consistently
    across the frame.
    """
    count = 0
    
    def __init__(self, bbox: np.ndarray, score: float, frame_id: int, frame_width: int = 512, frame_height: int = 512):
        """Initialize tracker with bounding box [x1, y1, x2, y2]."""
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.kf = self._create_kalman_filter()
        self.kf['x'][:5] = self._bbox_to_z(bbox)

        self.track_id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1

        self.hits = 1
        self.hit_streak = 1
        self.age = 0
        self.time_since_update = 0

        self.boxes: List[np.ndarray] = [bbox.copy()]
        self.scores: List[float] = [score]
        self.frame_ids: List[int] = [frame_id]
        self.angles: List[float] = [self._compute_angle(bbox)]

        # Kalman-predicted positions for frames where this track was not matched
        self.predicted_positions: Dict[int, np.ndarray] = {}

        self.state = 'tentative'

    @classmethod
    def reset_count(cls):
        """Reset the global track ID counter."""
        cls.count = 0

    def _compute_angle(self, bbox: np.ndarray) -> float:
        """
        Compute angle from bottom center of frame (transducer position).

        Convention:
          0° = directly above transducer (vertical)
          +90° = right edge
          -90° = left edge
        """
        if not np.isfinite(bbox).all():
            return 0.0
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2

        # Vector from bottom center to box center
        dx = center_x - self.frame_width / 2
        dy = self.frame_height - center_y  # Positive = upward

        # atan2(dx, dy) gives angle from vertical axis
        angle = math.degrees(math.atan2(dx, dy))
        return max(-90, min(90, angle))
    
    def _create_kalman_filter(self) -> Dict:
        """Create Kalman filter matrices with angle tracking.
        
        State: [cx, cy, area, aspect, angle, vx, vy, va, v_angle]
        Index:  0   1    2      3      4     5   6   7    8
        """
        dim_x = 9  # Extended state with angle and angular velocity
        dim_z = 5  # Measurement includes angle
        
        # State transition matrix F
        F = np.eye(dim_x)
        F[0, 5] = 1  # cx += vx
        F[1, 6] = 1  # cy += vy
        F[2, 7] = 1  # area += va
        F[4, 8] = 1  # angle += v_angle
        
        # Measurement matrix H
        H = np.zeros((dim_z, dim_x))
        H[:5, :5] = np.eye(5)
        
        # Process noise Q - increased velocity noise for fast-moving objects
        Q = np.eye(dim_x)
        Q[5, 5] = 1.0   # vx can change
        Q[6, 6] = 1.0   # vy can change significantly
        Q[7, 7] = 0.1   # va (area velocity)
        Q[4, 4] = 0.5   # angle
        Q[8, 8] = 0.1   # v_angle
        
        # Measurement noise R
        R = np.eye(dim_z) * 10
        R[4, 4] = 5  # Angle measurement is reasonably accurate
        
        # Initial state covariance P
        P = np.eye(dim_x) * 100
        P[5:, 5:] *= 1000  # High uncertainty for initial velocities
        
        x = np.zeros(dim_x)
        
        return {'F': F, 'H': H, 'Q': Q, 'R': R, 'P': P, 'x': x}
    
    def _bbox_to_z(self, bbox: np.ndarray) -> np.ndarray:
        """Convert [x1, y1, x2, y2] to [cx, cy, area, aspect_ratio, angle]."""
        w = max(bbox[2] - bbox[0], 1e-4)
        h = max(bbox[3] - bbox[1], 1e-4)
        cx = bbox[0] + w / 2
        cy = bbox[1] + h / 2
        area = w * h
        aspect = w / (h + 1e-6)
        angle = self._compute_angle(bbox)
        return np.array([cx, cy, area, aspect, angle])
    
    def _z_to_bbox(self, z: np.ndarray) -> np.ndarray:
        """Convert [cx, cy, area, aspect_ratio, angle] to [x1, y1, x2, y2]."""
        cx, cy, area, aspect = z[:4]
        area = max(area, 1)
        w = np.sqrt(area * aspect)
        h = area / (w + 1e-6)
        return np.array([cx - w/2, cy - h/2, cx + w/2, cy + h/2])
    
    def predict(self, target_frame_id: Optional[int] = None) -> np.ndarray:
        """Predict next state and return predicted bbox."""
        kf = self.kf
        kf['x'] = kf['F'] @ kf['x']
        kf['P'] = kf['F'] @ kf['P'] @ kf['F'].T + kf['Q']
        
        MAX_COORD = 1e6
        kf['x'][0] = np.clip(kf['x'][0], -MAX_COORD, MAX_COORD)   # cx
        kf['x'][1] = np.clip(kf['x'][1], -MAX_COORD, MAX_COORD)   # cy
        kf['x'][2] = np.clip(kf['x'][2], 1e-4, 1e10)              # area
        kf['x'][3] = np.clip(kf['x'][3], 1e-4, 1e4)               # aspect ratio
        kf['x'][4] = np.clip(kf['x'][4], -90, 90)                  # angle
        
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        
        return self._z_to_bbox(kf['x'][:5])
    
    def get_predicted_angle(self) -> float:
        """Get the Kalman-predicted angle for the next frame."""
        return self.kf['x'][4]
    
    def get_angular_velocity(self) -> float:
        """Get the estimated angular velocity (degrees per frame)."""
        return self.kf['x'][8]
    
    def update(self, bbox: np.ndarray, score: float, frame_id: int):
        """Update state with new measurement."""
        kf = self.kf
        z = self._bbox_to_z(bbox)
        
        y = z - kf['H'] @ kf['x']
        S = kf['H'] @ kf['P'] @ kf['H'].T + kf['R']
        K = kf['P'] @ kf['H'].T @ np.linalg.inv(S)
        
        kf['x'] = kf['x'] + K @ y
        kf['P'] = (np.eye(9) - K @ kf['H']) @ kf['P']
        
        kf['x'][4] = np.clip(kf['x'][4], -90, 90)
        
        self.time_since_update = 0
        self.age = 0
        self.hits += 1
        self.hit_streak += 1
        
        if frame_id in self.frame_ids:
            idx = self.frame_ids.index(frame_id)
            if score > self.scores[idx]:
                self.boxes[idx] = bbox.copy()
                self.scores[idx] = score
                self.angles[idx] = z[4]
        else:
            self.boxes.append(bbox.copy())
            self.scores.append(score)
            self.frame_ids.append(frame_id)
            self.angles.append(z[4])
        
        if self.state == 'tentative' and self.hits >= 2:
            self.state = 'confirmed'
    
    def is_confirmed(self, min_hits: int, frame_count: int) -> bool:
        """Check if track is confirmed based on hit streak."""
        return (self.time_since_update < 1 and 
                (self.hit_streak >= min_hits or frame_count <= min_hits))
    
    def get_state(self) -> np.ndarray:
        """Get current state as bbox."""
        return self._z_to_bbox(self.kf['x'][:4])
    
    def get_velocity(self) -> Tuple[float, float]:
        """Get current velocity estimate (vx, vy) in pixels per frame."""
        vx = self.kf['x'][5]
        vy = self.kf['x'][6]
        return float(vx), float(vy)
    
    def __repr__(self) -> str:
        vx, vy = self.get_velocity()
        return (f"Track(id={self.track_id}, hits={self.hits}, hit_streak={self.hit_streak}, "
                f"age={self.age}, frames={len(self.frame_ids)}, state={self.state}, "
                f"vel=({vx:.1f}, {vy:.1f}))")


# Alias for backward compatibility
Track = KalmanBoxTracker


class TrackManager:
    """
    Manages tracks across frames with IoU-based assignment.
    Uses two-stage association (high confidence first, then low confidence).

    Supports tracker backends:
    - "kalman" (default): Custom Kalman filter with angle-based gating for fish tracking
    - "bytetrack": ByteTrack-style two-stage association (high/low confidence)
    - "slds": SLDS-style switching dynamical system tracker
    - "kalman_mixture": Kalman mixture tracker with multiple Kalman filters
    - "sam3": SAM3-style native tracker (uses memory-based tracking)
    """

    def __init__(
        self,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        max_age: int = DEFAULT_MAX_AGE,
        min_hits: int = DEFAULT_MIN_HITS,
        frame_width: int = 512,
        frame_height: int = 512,
        high_thresh: float = DEFAULT_CONF_THRES_HIGH,
        low_thresh: float = DEFAULT_CONF_THRES_LOW,
        use_expanded_iou: bool = True,
        box_expand_ratio: float = 0.5,
        angle_gate_threshold: float = DEFAULT_ANGLE_GATE_THRESHOLD,
        angle_velocity_threshold: float = DEFAULT_ANGLE_VELOCITY_THRESHOLD,
        min_valid_tracks: int = 0,
        tracker_type: Literal["kalman", "bytetrack", "slds", "kalman_mixture", "sam3"] = "kalman",
        # SLDS-specific options
        slds_modes: Optional[List[str]] = None,
        slds_initial_mode: str = "cruise",
        record_gap_rehits: bool = False,
        # Kalman mixture options
        kalman_mix_filters: Optional[List[str]] = None,
    ):
        self.iou_threshold = iou_threshold
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.max_age = max_age
        self.min_hits = min_hits
        self.min_valid_tracks = min_valid_tracks
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.use_expanded_iou = use_expanded_iou
        self.box_expand_ratio = box_expand_ratio
        self.angle_gate_threshold = angle_gate_threshold
        self.angle_velocity_threshold = angle_velocity_threshold
        self.tracker_type = tracker_type

        # SLDS / Kalman mixture options
        self.slds_modes = slds_modes
        self.slds_initial_mode = slds_initial_mode
        # ByteTrack backend only. ByteTrack.update returns only tracks with
        # hit_streak >= min_hits, and a missed frame resets hit_streak, so the
        # FIRST re-detection after every gap is never in det_to_track and never
        # enters the track history (18% of CFC22 interior-hole boxes, measured)
        # Opt-in so that reported harvests/evals stay reproducible.
        self.record_gap_rehits = record_gap_rehits
        self.kalman_mix_filters = kalman_mix_filters

        self.tracks: List[KalmanBoxTracker] = []
        self.dead_tracks: List[KalmanBoxTracker] = []  # Archive of tracks that died (exceeded max_age)
        self.next_id = 1
        self.frame_count = 0
        self.frame_detections: Dict[int, List[Tuple[np.ndarray, float, Optional[int]]]] = {}

        # ByteTrack backend (if used)
        self._bytetrack: Optional[ByteTrackAssociate] = None
        self._bytetrack_id_to_track: Dict[int, KalmanBoxTracker] = {}  # Map ByteTrack IDs to our track objects

        # SLDS / Kalman mixture backends (if used)
        self._slds_tracker = None
        self._kalman_mix_tracker = None

        if tracker_type == "bytetrack":
            # Lazy import ByteTrack classes
            Associate, BTKalmanBoxTracker = _get_bytetrack_classes()
            # Reset ByteTrack's global counter
            BTKalmanBoxTracker.count = 0
            self._bytetrack = Associate(
                max_age=max_age,
                min_hits=min_hits,
                iou_threshold=iou_threshold,
            )
        elif tracker_type == "slds":
            # Lazy import SLDS tracker
            _SLDSTrackManager = _get_slds_tracker_class()
            from .slds import SLDSBoxTracker
            SLDSBoxTracker.reset_count()
            self._slds_tracker = _SLDSTrackManager(
                iou_threshold=iou_threshold,
                max_age=max_age,
                min_hits=min_hits,
                frame_width=frame_width,
                frame_height=frame_height,
                high_thresh=high_thresh,
                low_thresh=low_thresh,
                angle_gate_threshold=angle_gate_threshold,
                dynamics_modes=slds_modes,
                initial_mode=slds_initial_mode,
            )
        elif tracker_type == "kalman_mixture":
            # Lazy import Kalman Mixture tracker
            _KalmanMixtureTrackManager = _get_kalman_mixture_tracker_class()
            from .kalman_mixture import KalmanMixtureBoxTracker
            KalmanMixtureBoxTracker.reset_count()
            self._kalman_mix_tracker = _KalmanMixtureTrackManager(
                iou_threshold=iou_threshold,
                max_age=max_age,
                min_hits=min_hits,
                frame_width=frame_width,
                frame_height=frame_height,
                high_thresh=high_thresh,
                low_thresh=low_thresh,
                angle_gate_threshold=angle_gate_threshold,
                filter_configs=kalman_mix_filters,
            )

    def _iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """Calculate IoU between two boxes [x1, y1, x2, y2]."""
        if not (np.isfinite(box1).all() and np.isfinite(box2).all()):
            return 0.0
        _C = 1e6
        b1 = np.clip(box1[:4], -_C, _C)
        b2 = np.clip(box2[:4], -_C, _C)
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
        area2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
        union = area1 + area2 - inter
        
        return inter / union if union > 0 else 0
    
    def _center_distance(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """Calculate normalized center distance between two boxes."""
        cx1 = (box1[0] + box1[2]) / 2
        cy1 = (box1[1] + box1[3]) / 2
        cx2 = (box2[0] + box2[2]) / 2
        cy2 = (box2[1] + box2[3]) / 2
        
        dist = np.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)
        diagonal = np.sqrt(self.frame_width ** 2 + self.frame_height ** 2)
        return dist / diagonal if diagonal > 0 else dist
    
    def _expanded_iou(self, box1: np.ndarray, box2: np.ndarray, expand_ratio: float = 0.5) -> float:
        """Calculate IoU with expanded boxes."""
        w1, h1 = box1[2] - box1[0], box1[3] - box1[1]
        exp_box1 = np.array([
            box1[0] - w1 * expand_ratio / 2,
            box1[1] - h1 * expand_ratio / 2,
            box1[2] + w1 * expand_ratio / 2,
            box1[3] + h1 * expand_ratio / 2
        ])
        
        w2, h2 = box2[2] - box2[0], box2[3] - box2[1]
        exp_box2 = np.array([
            box2[0] - w2 * expand_ratio / 2,
            box2[1] - h2 * expand_ratio / 2,
            box2[2] + w2 * expand_ratio / 2,
            box2[3] + h2 * expand_ratio / 2
        ])
        
        return self._iou(exp_box1, exp_box2)
    
    def _compute_angle(self, box: np.ndarray) -> float:
        """
        Compute angle from bottom center of frame (transducer position).

        Convention:
          0° = directly above transducer (vertical)
          +90° = right edge
          -90° = left edge
        """
        center_x = (box[0] + box[2]) / 2
        center_y = (box[1] + box[3]) / 2

        # Vector from bottom center to box center
        dx = center_x - self.frame_width / 2
        dy = self.frame_height - center_y  # Positive = upward

        # atan2(dx, dy) gives angle from vertical axis
        angle = math.degrees(math.atan2(dx, dy))
        return max(-90, min(90, angle))

    def _get_track_angle_velocity(self, track: KalmanBoxTracker, n_frames: int = 5) -> float:
        """
        Compute average angular velocity (degrees per frame) from recent history.

        Returns average angle change per frame over the last n_frames.
        Returns 0 if not enough history.
        """
        if len(track.angles) < 2:
            return 0.0

        # Use last n_frames of history
        recent_angles = track.angles[-n_frames:]
        recent_frames = track.frame_ids[-n_frames:]

        if len(recent_angles) < 2:
            return 0.0

        # Compute angle changes per frame
        angle_velocities = []
        for i in range(1, len(recent_angles)):
            angle_diff = recent_angles[i] - recent_angles[i-1]
            frame_diff = max(1, recent_frames[i] - recent_frames[i-1])
            angle_velocities.append(angle_diff / frame_diff)

        return np.mean(angle_velocities) if angle_velocities else 0.0

    def _check_angle_velocity_constraint(
        self,
        track: KalmanBoxTracker,
        det_angle: float,
        frame_gap: int = 1
    ) -> bool:
        """
        Check if associating detection with track would violate angle velocity constraint.

        Real fish don't make sudden direction changes. If the implied angle change
        is too large, reject the association.

        Returns True if association is OK, False if it violates constraint.
        """
        if self.angle_velocity_threshold <= 0:
            return True  # Constraint disabled

        if len(track.angles) < 2:
            return True  # Not enough history

        # Get track's recent angle and velocity
        last_angle = track.angles[-1]
        avg_velocity = self._get_track_angle_velocity(track)

        # Predicted angle based on velocity
        predicted_angle = last_angle + avg_velocity * frame_gap

        # Actual angle change per frame
        implied_velocity = (det_angle - last_angle) / max(1, frame_gap)

        # Check if implied velocity is too different from expected
        # Allow some deviation but reject extreme changes
        max_velocity = self.angle_velocity_threshold

        if abs(implied_velocity) > max_velocity:
            # Sudden direction change - suspicious
            return False

        # Also check if direction reversal
        if len(track.angles) >= 3:
            # Track was moving in one direction, detection implies opposite
            if avg_velocity > 2 and implied_velocity < -max_velocity * 0.5:
                return False
            if avg_velocity < -2 and implied_velocity > max_velocity * 0.5:
                return False

        return True

    def update(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        frame_id: int,
        debug: bool = False,
    ) -> Dict[int, int]:
        """
        Update tracker with new detections using two-stage association.

        Args:
            boxes: [N, 4] array of boxes in xyxy format
            scores: [N] array of confidence scores
            frame_id: Current frame index
            debug: Print detailed matching info

        Returns:
            Dict mapping detection index to track ID
        """
        # Enforce minimum box dimensions to prevent NaN in Kalman filters.
        # An untrained detector can produce zero-area boxes, causing division
        # by zero (aspect ratio r = w/h) that cascades into NaN tracker states.
        if len(boxes) > 0:
            MIN_BOX_DIM = 1.0
            widths = boxes[:, 2] - boxes[:, 0]
            heights = boxes[:, 3] - boxes[:, 1]
            degenerate = (widths < MIN_BOX_DIM) | (heights < MIN_BOX_DIM)
            if degenerate.any():
                cx = (boxes[:, 0] + boxes[:, 2]) / 2
                cy = (boxes[:, 1] + boxes[:, 3]) / 2
                widths = np.maximum(widths, MIN_BOX_DIM)
                heights = np.maximum(heights, MIN_BOX_DIM)
                boxes[:, 0] = cx - widths / 2
                boxes[:, 1] = cy - heights / 2
                boxes[:, 2] = cx + widths / 2
                boxes[:, 3] = cy + heights / 2

        # Delegate to alternative backends if specified
        if self.tracker_type == "bytetrack":
            return self._update_bytetrack(boxes, scores, frame_id, debug)
        elif self.tracker_type == "slds":
            return self._update_slds(boxes, scores, frame_id, debug)
        elif self.tracker_type == "kalman_mixture":
            return self._update_kalman_mixture(boxes, scores, frame_id, debug)

        self.frame_count += 1
        high_thresh = self.high_thresh
        det_to_track = {}
        
        # if debug:
        #     print(f"\n  [TRACKER DEBUG] Frame {frame_id}: {len(boxes)} detections, {len(self.tracks)} active tracks")
        #     for i, (box, score) in enumerate(zip(boxes, scores)):
        #         conf_type = "HIGH" if score >= high_thresh else "LOW"
        #         cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        #         print(f"    Det {i}: score={score:.3f} ({conf_type}), center=({cx:.1f}, {cy:.1f})")
        #     for t in self.tracks:
        #         print(f"    Track {t.track_id}: hits={t.hits}, age={t.age}, time_since_update={t.time_since_update}")
        
        if len(boxes) == 0:
            for track in self.tracks:
                pred = track.predict()
                track.predicted_positions[frame_id] = pred.copy()
            # Archive and remove old tracks
            for t in self.tracks:
                if t.time_since_update > self.max_age:
                    self.dead_tracks.append(t)
            self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
            self.frame_detections[frame_id] = []
            return det_to_track
        
        # Predict all tracks
        track_predictions = []
        for track in self.tracks:
            pred = track.predict()
            track_predictions.append(pred)
        
        # Separate by confidence
        high_conf_indices = [i for i in range(len(scores)) if scores[i] >= high_thresh]
        low_conf_indices = [i for i in range(len(scores)) if self.low_thresh <= scores[i] < high_thresh]
        
        if debug and (len(high_conf_indices) > 0 or len(low_conf_indices) > 0):
            print(f"  Frame {frame_id}: {len(high_conf_indices)} high-conf, {len(low_conf_indices)} low-conf detections")
        
        matched_dets = set()
        matched_tracks = set()
        
        # Stage 1: Match high confidence detections
        for det_idx in high_conf_indices:
            det_box = boxes[det_idx]
            det_angle = self._compute_angle(det_box)
            best_score = 0
            best_track_idx = -1
            
            for track_idx, track in enumerate(self.tracks):
                if track_idx in matched_tracks:
                    continue
                pred = track_predictions[track_idx]
                
                # Angle gating
                if self.angle_gate_threshold > 0 and track.hits >= 3:
                    pred_angle = track.get_predicted_angle()
                    angle_diff = abs(det_angle - pred_angle)
                    if angle_diff > self.angle_gate_threshold:
                        continue

                # Angle velocity constraint: reject if implied angle change is too rapid
                # This prevents ID switches where a track jumps to a different fish
                if self.angle_velocity_threshold > 0 and track.hits >= 3:
                    frame_gap = frame_id - track.frame_ids[-1] if track.frame_ids else 1
                    if not self._check_angle_velocity_constraint(track, det_angle, frame_gap):
                        continue

                # Try standard IoU
                iou = self._iou(det_box, pred)
                if iou >= self.iou_threshold:
                    if iou > best_score:
                        best_score = iou
                        best_track_idx = track_idx
                    continue
                
                # Try expanded IoU
                if self.use_expanded_iou:
                    exp_iou = self._expanded_iou(det_box, pred, self.box_expand_ratio)
                    if exp_iou >= self.iou_threshold:
                        score = exp_iou * 0.9
                        if score > best_score:
                            best_score = score
                            best_track_idx = track_idx
                        continue
                
                # Distance-based fallback
                dist = self._center_distance(det_box, pred)
                if dist < 0.15:
                    score = (1.0 - dist) * 0.5
                    if score > best_score:
                        best_score = score
                        best_track_idx = track_idx
            
            if best_track_idx >= 0:
                if debug:
                    pred_angle = self.tracks[best_track_idx].get_predicted_angle()
                    print(f"    HIGH Det {det_idx} → Track {self.tracks[best_track_idx].track_id} (score={best_score:.3f}, det_angle={det_angle:.1f}°, pred_angle={pred_angle:.1f}°)")
                self.tracks[best_track_idx].update(boxes[det_idx], scores[det_idx], frame_id)
                det_to_track[det_idx] = self.tracks[best_track_idx].track_id
                matched_dets.add(det_idx)
                matched_tracks.add(best_track_idx)
        
        # Stage 2: Match low confidence detections
        for det_idx in low_conf_indices:
            if det_idx in matched_dets:
                continue
            det_box = boxes[det_idx]
            det_angle = self._compute_angle(det_box)
            best_score = 0
            best_track_idx = -1
            
            for track_idx, track in enumerate(self.tracks):
                if track_idx in matched_tracks:
                    continue
                pred = track_predictions[track_idx]
                
                # Angle gating (more permissive for low-confidence)
                if self.angle_gate_threshold > 0 and track.hits >= 3:
                    pred_angle = track.get_predicted_angle()
                    angle_diff = abs(det_angle - pred_angle)
                    if angle_diff > self.angle_gate_threshold * 1.5:
                        continue

                # Angle velocity constraint (slightly more permissive for low-conf)
                if self.angle_velocity_threshold > 0 and track.hits >= 3:
                    frame_gap = frame_id - track.frame_ids[-1] if track.frame_ids else 1
                    if not self._check_angle_velocity_constraint(track, det_angle, frame_gap):
                        continue

                low_conf_iou_thresh = self.iou_threshold * 0.5
                
                iou = self._iou(det_box, pred)
                if iou >= low_conf_iou_thresh:
                    if iou > best_score:
                        best_score = iou
                        best_track_idx = track_idx
                    continue
                
                if self.use_expanded_iou:
                    exp_iou = self._expanded_iou(det_box, pred, self.box_expand_ratio)
                    if exp_iou >= low_conf_iou_thresh:
                        score = exp_iou * 0.9
                        if score > best_score:
                            best_score = score
                            best_track_idx = track_idx
                        continue
                
                # Distance-based fallback
                dist = self._center_distance(det_box, pred)
                if dist < 0.2:
                    score = (1.0 - dist) * 0.4
                    if score > best_score:
                        best_score = score
                        best_track_idx = track_idx
            
            if best_track_idx >= 0:
                if debug:
                    pred_angle = self.tracks[best_track_idx].get_predicted_angle()
                    print(f"    LOW Det {det_idx} → Track {self.tracks[best_track_idx].track_id} (score={best_score:.3f}, det_angle={det_angle:.1f}°, pred_angle={pred_angle:.1f}°)")
                self.tracks[best_track_idx].update(boxes[det_idx], scores[det_idx], frame_id)
                det_to_track[det_idx] = self.tracks[best_track_idx].track_id
                matched_dets.add(det_idx)
                matched_tracks.add(best_track_idx)
        
        # Create new tracks for unmatched high-confidence detections
        new_tracks_created = 0
        for det_idx in high_conf_indices:
            if det_idx not in matched_dets:
                if debug:
                    print(f"    HIGH Det {det_idx} → NEW Track {self.next_id}")
                try:
                    new_track = KalmanBoxTracker(
                        bbox=boxes[det_idx],
                        score=scores[det_idx],
                        frame_id=frame_id,
                        frame_width=self.frame_width,
                        frame_height=self.frame_height,
                    )
                    new_track.track_id = self.next_id
                    self.tracks.append(new_track)
                    det_to_track[det_idx] = self.next_id
                    self.next_id += 1
                    new_tracks_created += 1
                except Exception as e:
                    print(f"[ERROR] Failed to create track: {e}")
                    print(f"  box={boxes[det_idx]}, score={scores[det_idx]}, frame={frame_id}, frame_width={self.frame_width}")
        
        # Store Kalman predictions for unmatched tracks (for trajectory proposals)
        for track_idx, track in enumerate(self.tracks):
            if track_idx not in matched_tracks and track.time_since_update > 0:
                track.predicted_positions[frame_id] = track_predictions[track_idx].copy()

        # Archive and remove old tracks
        for t in self.tracks:
            if t.time_since_update > self.max_age:
                self.dead_tracks.append(t)  # Archive before removing
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        
        # Store frame detections
        self.frame_detections[frame_id] = [
            (boxes[i], scores[i], det_to_track.get(i, -1))
            for i in range(len(boxes))
        ]
        
        if debug:
            print(f"    Summary: {len(det_to_track)} detections matched/created, {len(self.tracks)} tracks active")

        return det_to_track

    def _update_bytetrack(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        frame_id: int,
        debug: bool = False,
    ) -> Dict[int, int]:
        """
        Update tracker using ByteTrack backend.

        Converts detections to ByteTrack format, runs association, and
        converts results back to TrackManager's expected format.
        """
        self.frame_count += 1
        det_to_track: Dict[int, int] = {}

        if self._bytetrack is None:
            raise RuntimeError("ByteTrack backend not initialized")

        # Handle empty detections
        if len(boxes) == 0:
            # Still need to call update to age tracks
            self._bytetrack.update((np.empty((0, 5)), np.empty((0, 5))))
            self.frame_detections[frame_id] = []
            self._sync_bytetrack_tracks(frame_id)
            return det_to_track

        # Split detections into high/low confidence
        # ByteTrack format: [x1, y1, x2, y2, score]
        high_mask = scores >= self.high_thresh
        low_mask = (scores >= self.low_thresh) & (scores < self.high_thresh)

        high_dets = np.column_stack([boxes[high_mask], scores[high_mask]]) if high_mask.any() else np.empty((0, 5))
        low_dets = np.column_stack([boxes[low_mask], scores[low_mask]]) if low_mask.any() else np.empty((0, 5))

        if debug:
            print(f"  Frame {frame_id}: {len(high_dets)} high-conf, {len(low_dets)} low-conf detections (ByteTrack)")

        # Run ByteTrack association
        # ByteTrack returns [x1, y1, x2, y2, track_id] for confirmed tracks
        track_results = self._bytetrack.update((low_dets, high_dets))

        # Build detection-to-track mapping
        # We need to match the returned boxes back to input detection indices
        for result in track_results:
            if len(result) < 5:
                continue
            result_box = result[:4]
            track_id = int(result[4])

            # Find the closest matching detection in the input
            best_det_idx = -1
            best_iou = 0.0
            for det_idx in range(len(boxes)):
                iou = self._iou(boxes[det_idx], result_box)
                if iou > best_iou:
                    best_iou = iou
                    best_det_idx = det_idx

            if best_det_idx >= 0 and best_iou > 0.5:
                det_to_track[best_det_idx] = track_id

        # Sync ByteTrack's internal trackers to our track objects
        self._sync_bytetrack_tracks(frame_id, boxes, scores, det_to_track)

        # Store frame detections
        self.frame_detections[frame_id] = [
            (boxes[i], scores[i], det_to_track.get(i, -1))
            for i in range(len(boxes))
        ]

        if debug:
            print(f"    Summary: {len(det_to_track)} detections matched, {len(self.tracks)} tracks active (ByteTrack)")

        return det_to_track

    def _sync_bytetrack_tracks(
        self,
        frame_id: int,
        boxes: Optional[np.ndarray] = None,
        scores: Optional[np.ndarray] = None,
        det_to_track: Optional[Dict[int, int]] = None,
    ):
        """
        Sync ByteTrack's internal tracker state to our KalmanBoxTracker objects.

        This ensures get_valid_tracks() and get_track_consistent_detections() work
        with ByteTrack backend.
        """
        if self._bytetrack is None:
            return

        # Get all ByteTrack trackers (active)
        active_bt_ids = set()
        for bt_tracker in self._bytetrack.trackers:
            bt_id = bt_tracker.id + 1  # ByteTrack uses 0-indexed IDs, we add 1
            active_bt_ids.add(bt_id)

            if bt_id not in self._bytetrack_id_to_track:
                # Create a new KalmanBoxTracker to store this track's history
                # We use a lightweight version that just stores the history.
                # Recover the real initiating detection (box + true confidence)
                # by IoU-matching the birth KF state against this frame's input
                # detections; storing a placeholder score of 1.0 instead
                # inflates avg-confidence track ranking (most for short
                # tracks), which biases count-guided top-K pseudo-label
                # selection toward short fragments.
                initial_box = bt_tracker.get_state()[0]
                initial_score = 1.0
                if boxes is not None and scores is not None and len(boxes) > 0:
                    best_det_idx = -1
                    best_iou = 0.0
                    for det_idx in range(len(boxes)):
                        iou = self._iou(boxes[det_idx], initial_box)
                        if iou > best_iou:
                            best_iou = iou
                            best_det_idx = det_idx
                    if best_det_idx >= 0 and best_iou > 0.5:
                        initial_box = boxes[best_det_idx]
                        initial_score = float(scores[best_det_idx])
                new_track = KalmanBoxTracker(
                    bbox=initial_box,
                    score=initial_score,
                    frame_id=frame_id,
                    frame_width=self.frame_width,
                    frame_height=self.frame_height,
                )
                new_track.track_id = bt_id
                new_track.hits = bt_tracker.hits
                new_track.hit_streak = bt_tracker.hit_streak
                new_track.age = bt_tracker.age
                new_track.time_since_update = bt_tracker.time_since_update
                self._bytetrack_id_to_track[bt_id] = new_track
                self.tracks.append(new_track)
            else:
                # Update existing track
                track = self._bytetrack_id_to_track[bt_id]
                track.hits = bt_tracker.hits
                track.hit_streak = bt_tracker.hit_streak
                track.age = bt_tracker.age
                track.time_since_update = bt_tracker.time_since_update

                # Add detection to history if we have it
                if det_to_track is not None and boxes is not None and scores is not None:
                    for det_idx, assigned_track_id in det_to_track.items():
                        if assigned_track_id == bt_id:
                            if frame_id not in track.frame_ids:
                                track.boxes.append(boxes[det_idx].copy())
                                track.scores.append(float(scores[det_idx]))
                                track.frame_ids.append(frame_id)
                            break
                    # Gap re-hit recovery (opt-in): the track WAS updated this
                    # frame (time_since_update == 0) but ByteTrack did not return
                    # it (hit_streak < min_hits after a gap), so det_to_track has
                    # no entry for it. Recover the detection the same way the
                    # new-track branch does: IoU-match the posterior state
                    # against this frame's input detections.
                    if (self.record_gap_rehits and frame_id not in track.frame_ids
                            and bt_tracker.time_since_update == 0 and len(boxes) > 0):
                        state_box = bt_tracker.get_state()[0]
                        best_det_idx, best_iou = -1, 0.0
                        for det_idx in range(len(boxes)):
                            if det_idx in det_to_track:
                                continue
                            iou = self._iou(boxes[det_idx], state_box)
                            if iou > best_iou:
                                best_iou, best_det_idx = iou, det_idx
                        if best_det_idx >= 0 and best_iou > 0.5:
                            track.boxes.append(boxes[best_det_idx].copy())
                            track.scores.append(float(scores[best_det_idx]))
                            track.frame_ids.append(frame_id)
                            det_to_track[best_det_idx] = bt_id

        # Move dead tracks to dead_tracks list
        dead_ids = set(self._bytetrack_id_to_track.keys()) - active_bt_ids
        for dead_id in dead_ids:
            if dead_id in self._bytetrack_id_to_track:
                dead_track = self._bytetrack_id_to_track[dead_id]
                if dead_track not in self.dead_tracks:
                    self.dead_tracks.append(dead_track)
                if dead_track in self.tracks:
                    self.tracks.remove(dead_track)
                del self._bytetrack_id_to_track[dead_id]

    def _update_slds(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        frame_id: int,
        debug: bool = False,
    ) -> Dict[int, int]:
        """Update tracker using SLDS backend."""
        self.frame_count += 1

        if self._slds_tracker is None:
            raise RuntimeError("SLDS backend not initialized")

        det_to_track = self._slds_tracker.update(boxes, scores, frame_id, debug)

        # Sync internal state
        self.tracks = list(self._slds_tracker.tracks)
        self.dead_tracks = list(self._slds_tracker.dead_tracks)
        self.frame_detections = self._slds_tracker.frame_detections

        return det_to_track

    def _update_kalman_mixture(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        frame_id: int,
        debug: bool = False,
    ) -> Dict[int, int]:
        """Update tracker using Kalman Mixture backend."""
        self.frame_count += 1

        if self._kalman_mix_tracker is None:
            raise RuntimeError("Kalman Mixture backend not initialized")

        det_to_track = self._kalman_mix_tracker.update(boxes, scores, frame_id, debug)

        # Sync internal state
        self.tracks = list(self._kalman_mix_tracker.tracks)
        self.dead_tracks = list(self._kalman_mix_tracker.dead_tracks)
        self.frame_detections = self._kalman_mix_tracker.frame_detections

        return det_to_track

    def finalize(self):
        """Finalize tracking."""
        pass
    
    def get_valid_tracks(self, min_valid_tracks: int = 0) -> Dict[int, KalmanBoxTracker]:
        """Get tracks that meet minimum hit requirements (including dead/archived tracks)."""
        valid = {}
        # Check active tracks
        for t in self.tracks:
            if t.hits >= self.min_hits:
                valid[t.track_id] = t
        # Also check dead/archived tracks
        for t in self.dead_tracks:
            if t.hits >= self.min_hits:
                valid[t.track_id] = t
        return valid
    
    def get_track_consistent_detections(self) -> Dict[int, List[Tuple[int, np.ndarray, float]]]:
        """Get detections for each valid track: track_id -> [(frame_id, box, score), ...]"""
        valid_tracks = self.get_valid_tracks()
        result = {}
        for track_id, track in valid_tracks.items():
            result[track_id] = list(zip(track.frame_ids, track.boxes, track.scores))
        return result
    
    def get_untracked_detections(self) -> Dict[int, List[Tuple[np.ndarray, float]]]:
        """Get untracked detections: frame_id -> [(box, score), ...]"""
        valid_track_ids = set(self.get_valid_tracks().keys())
        result = defaultdict(list)
        for frame_id, detections in self.frame_detections.items():
            for box, score, track_id in detections:
                if track_id not in valid_track_ids:
                    result[frame_id].append((box, score))
        return dict(result)

    def stitch_tracklets(
        self,
        max_gap: int = 30,
        dist_ratio: float = 2.0,
        min_component_hits: int = 2,
    ) -> Dict[str, int]:
        """Offline tracklet association: merge fragmented tracklets post-hoc.

        Called after the whole clip has been tracked (post `finalize()`), so it
        may use future information the causal association could not. For every
        ordered pair (A, B) with A ending before B starts:
          - temporal gap = B.first_frame - A.last_frame must be in [1, max_gap]
          - A's tail is extrapolated at constant velocity to B's first frame;
            the extrapolated center must lie within dist_ratio x diag(A's last
            box) of B's first center.
        Admissible pairs are matched one-to-one by Hungarian assignment on
        cost = normalized distance + small gap penalty; matched chains
        (A->B->C) are merged into the earliest tracklet, which keeps its
        track_id and accumulates the members' boxes/scores/frame_ids/hits.
        No synthetic boxes are created for gap frames -- merging only makes the
        surviving track longer-lived (so fragments can jointly pass min-hits /
        length gates) and re-labels the members' detections in
        `frame_detections` so they are not double-counted as untracked.

        Returns {'n_tracklets_before', 'n_tracks_after', 'n_merges'}.
        """
        candidates = [
            t for t in (self.tracks + self.dead_tracks)
            if getattr(t, "hits", 0) >= min_component_hits
            and len(getattr(t, "frame_ids", [])) > 0
        ]
        n_before = len(candidates)
        stats = {"n_tracklets_before": n_before, "n_tracks_after": n_before, "n_merges": 0}
        if n_before < 2:
            return stats

        def _center(box):
            return np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0])

        def _tail_velocity(track, window: int = 3):
            if len(track.frame_ids) < 2:
                return np.zeros(2)
            k = min(window, len(track.frame_ids))
            df = track.frame_ids[-1] - track.frame_ids[-k]
            if df <= 0:
                return np.zeros(2)
            return (_center(track.boxes[-1]) - _center(track.boxes[-k])) / df

        BIG = 1e6
        n = len(candidates)
        cost = np.full((n, n), BIG)
        for i, a in enumerate(candidates):
            a_last = a.frame_ids[-1]
            a_box = a.boxes[-1]
            diag = float(np.hypot(a_box[2] - a_box[0], a_box[3] - a_box[1]))
            if diag <= 0:
                continue
            vel = _tail_velocity(a)
            for j, b in enumerate(candidates):
                if i == j:
                    continue
                gap = b.frame_ids[0] - a_last
                if gap < 1 or gap > max_gap:
                    continue
                pred_center = _center(a_box) + vel * gap
                dist = float(np.linalg.norm(pred_center - _center(b.boxes[0])))
                if dist <= dist_ratio * diag:
                    cost[i, j] = dist / diag + 0.01 * gap

        try:
            from scipy.optimize import linear_sum_assignment
            rows, cols = linear_sum_assignment(cost)
            pairs = [(i, j) for i, j in zip(rows, cols) if cost[i, j] < BIG]
        except ImportError:
            # Greedy fallback: cheapest admissible pairs first
            pairs, used_r, used_c = [], set(), set()
            order = np.argsort(cost, axis=None)
            for flat in order:
                i, j = divmod(int(flat), n)
                if cost[i, j] >= BIG:
                    break
                if i not in used_r and j not in used_c:
                    pairs.append((i, j))
                    used_r.add(i)
                    used_c.add(j)

        if not pairs:
            return stats

        # Each tracklet has at most one successor and one predecessor, so the
        # matched pairs form simple chains; merge each chain into its head.
        successor = {i: j for i, j in pairs}
        has_pred = {j for _, j in pairs}
        id_remap: Dict[int, int] = {}
        merged_members = set()
        for i in range(n):
            if i in has_pred or i not in successor:
                continue
            head = candidates[i]
            j = successor.get(i)
            while j is not None:
                member = candidates[j]
                head.boxes.extend(member.boxes)
                head.scores.extend(member.scores)
                head.frame_ids.extend(member.frame_ids)
                if hasattr(head, "angles") and hasattr(member, "angles"):
                    head.angles.extend(member.angles)
                head.hits = getattr(head, "hits", 0) + getattr(member, "hits", 0)
                id_remap[member.track_id] = head.track_id
                merged_members.add(id(member))
                stats["n_merges"] += 1
                j = successor.get(j)

        if id_remap:
            self.tracks = [t for t in self.tracks if id(t) not in merged_members]
            self.dead_tracks = [t for t in self.dead_tracks if id(t) not in merged_members]
            for frame_id, dets in self.frame_detections.items():
                self.frame_detections[frame_id] = [
                    (box, score, id_remap.get(tid, tid)) for box, score, tid in dets
                ]
        stats["n_tracks_after"] = n_before - stats["n_merges"]
        return stats

    def get_trajectory_proposals(
        self,
        min_track_hits: int = 5,
        max_extrapolation_gap: int = 3,
        interp_confidence: float = 0.7,
        extrap_confidence: float = 0.5,
        extrap_decay: float = 2.0,
    ) -> Dict[int, List[Tuple[np.ndarray, float, int]]]:
        """Get trajectory proposals for frames where valid tracks had no detection.

        For each valid track, identifies gap frames and generates proposals via:
        - Linear interpolation for interior gaps (between two matched detections)
        - Kalman extrapolation for exterior gaps (after last matched detection)

        Args:
            min_track_hits: Minimum hits before a track is trusted for proposals
            max_extrapolation_gap: Max frames to extrapolate beyond last detection
            interp_confidence: Soft target confidence for interpolated proposals
            extrap_confidence: Base soft target confidence for extrapolated proposals
            extrap_decay: Exponential decay constant for extrapolation confidence

        Returns:
            frame_id -> [(box_xyxy, confidence, track_id), ...]
        """
        valid_tracks = self.get_valid_tracks()
        result: Dict[int, List[Tuple[np.ndarray, float, int]]] = defaultdict(list)

        for track_id, track in valid_tracks.items():
            if track.hits < min_track_hits:
                continue

            sorted_frame_ids = sorted(track.frame_ids)
            if len(sorted_frame_ids) < 2:
                continue

            frame_id_set = set(sorted_frame_ids)
            frame_to_box = dict(zip(track.frame_ids, track.boxes))

            # Interior gaps: interpolate between flanking detections
            for i in range(len(sorted_frame_ids) - 1):
                f_start = sorted_frame_ids[i]
                f_end = sorted_frame_ids[i + 1]
                gap = f_end - f_start
                if gap <= 1:
                    continue

                box_start = frame_to_box[f_start]
                box_end = frame_to_box[f_end]

                for f in range(f_start + 1, f_end):
                    alpha = (f - f_start) / gap
                    interp_box = box_start * (1 - alpha) + box_end * alpha
                    result[f].append((interp_box.copy(), interp_confidence, track_id))

            # Exterior gaps: Kalman extrapolation after last detection
            last_frame = sorted_frame_ids[-1]
            for gap_offset in range(1, max_extrapolation_gap + 1):
                extrap_frame = last_frame + gap_offset
                if extrap_frame in frame_id_set:
                    continue

                if extrap_frame in track.predicted_positions:
                    decay_factor = math.exp(-gap_offset / extrap_decay)
                    conf = extrap_confidence * decay_factor
                    result[extrap_frame].append((
                        track.predicted_positions[extrap_frame].copy(),
                        conf,
                        track_id,
                    ))

        return dict(result)


# =============================================================================
# MOT File I/O
# =============================================================================

def save_tracks_to_mot(
    tracker: TrackManager,
    output_path: Path,
    image_size: Union[int, Tuple[int, int]],
    original_size: Tuple[int, int],
    frame_offset: int = 0,
):
    """
    Save tracked detections to MOT format file.

    Args:
        tracker: TrackManager instance with completed tracking
        output_path: Path to save MOT file
        image_size: Image size used during inference. Can be int (square) or (width, height) tuple.
                   Pass original_size to skip scaling (when boxes are already in original coords).
        original_size: Original image size (width, height)
        frame_offset: Offset to add to frame indices to match GT annotations (default: 0)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    track_detections = tracker.get_track_consistent_detections()
    orig_w, orig_h = original_size

    # Handle both int and tuple for image_size
    if isinstance(image_size, tuple):
        inf_w, inf_h = image_size
    else:
        inf_w, inf_h = image_size, image_size

    scale_x = orig_w / inf_w
    scale_y = orig_h / inf_h

    # Renumber tracks consecutively starting from 1
    old_to_new_id = {old_id: new_id for new_id, old_id in enumerate(sorted(track_detections.keys()), start=1)}

    with open(output_path, 'w') as f:
        for track_id, detections in track_detections.items():
            new_track_id = old_to_new_id[track_id]
            for frame_idx, box_xyxy, score in detections:
                x1, y1, x2, y2 = box_xyxy
                x = x1 * scale_x
                y = y1 * scale_y
                w = (x2 - x1) * scale_x
                h = (y2 - y1) * scale_y
                # MOT format: frame,id,x,y,w,h,conf,class,visibility,extra (1-indexed frames)
                # Add frame_offset to match GT annotation frame numbering
                f.write(f"{frame_idx + frame_offset + 1},{new_track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{score:.4f},-1,-1,-1\n")


def load_tracks_from_mot(
    mot_path: Path,
) -> Dict[int, List[Tuple[int, np.ndarray, float]]]:
    """
    Load tracks from MOT format file.
    
    Args:
        mot_path: Path to MOT file
    
    Returns:
        Dict mapping track_id -> [(frame_idx, box_xywh, score), ...]
    """
    tracks: Dict[int, List[Tuple[int, np.ndarray, float]]] = defaultdict(list)
    
    if not mot_path.exists():
        return dict(tracks)
    
    with open(mot_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 7:
                frame_idx = int(parts[0]) - 1  # Convert to 0-indexed
                track_id = int(parts[1])
                x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                score = float(parts[6])
                tracks[track_id].append((frame_idx, np.array([x, y, w, h]), score))
    
    return dict(tracks)


def count_tracks_from_mot(mot_path: Path) -> int:
    """Count unique track IDs in a MOT file."""
    track_ids = set()
    if not mot_path.exists():
        return 0
    with open(mot_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 2:
                try:
                    track_ids.add(int(parts[1]))
                except ValueError:
                    continue
    return len(track_ids)


def run_tracking_on_detections(
    detections_per_frame: Dict[int, Tuple[np.ndarray, np.ndarray]],
    image_size: Union[int, Tuple[int, int]],
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    max_age: int = DEFAULT_MAX_AGE,
    min_hits: int = DEFAULT_MIN_HITS,
    high_thresh: float = DEFAULT_CONF_THRES_HIGH,
    low_thresh: float = DEFAULT_CONF_THRES_LOW,
    angle_gate_threshold: float = 30.0,
    debug: bool = False,
    tracker_type: Literal["kalman", "bytetrack", "slds", "kalman_mixture"] = "kalman",
    # SLDS-specific options
    slds_modes: Optional[List[str]] = None,
    slds_initial_mode: str = "cruise",
    # Kalman mixture options
    kalman_mix_filters: Optional[List[str]] = None,
) -> TrackManager:
    """
    Run tracking on pre-computed detections.

    Args:
        detections_per_frame: Dict mapping frame_idx to (boxes_xyxy, scores)
        image_size: Image size for tracker initialization. Can be:
            - int: Square image (e.g., 896 for 896x896)
            - tuple: (width, height) for non-square images
        iou_threshold: IoU threshold for matching
        max_age: Max frames without detection before track dies
        min_hits: Minimum hits for valid track
        high_thresh: High confidence threshold
        low_thresh: Low confidence threshold
        angle_gate_threshold: Max angle deviation in degrees for track matching (0=disable)
        tracker_type: "kalman", "bytetrack", "slds", or "kalman_mixture"
        slds_modes: List of SLDS dynamics modes (for tracker_type="slds")
        slds_initial_mode: Initial SLDS mode (for tracker_type="slds")
        kalman_mix_filters: List of filter configs (for tracker_type="kalman_mixture")

    Returns:
        TrackManager with completed tracking
    """
    # Reset track ID counter
    KalmanBoxTracker.reset_count()

    # Handle image_size as int or tuple
    if isinstance(image_size, tuple):
        frame_width, frame_height = image_size
    else:
        frame_width = frame_height = image_size

    tracker = TrackManager(
        iou_threshold=iou_threshold,
        max_age=max_age,
        min_hits=min_hits,
        frame_width=frame_width,
        frame_height=frame_height,
        high_thresh=high_thresh,
        low_thresh=low_thresh,
        angle_gate_threshold=angle_gate_threshold,
        tracker_type=tracker_type,
        slds_modes=slds_modes,
        slds_initial_mode=slds_initial_mode,
        kalman_mix_filters=kalman_mix_filters,
    )
    
    # Get frame range
    if not detections_per_frame:
        return tracker
    
    max_frame = max(detections_per_frame.keys())
    
    # Debug: track creation events
    tracks_created_log = []
    
    for frame_idx in range(max_frame + 1):
        prev_track_count = len(tracker.tracks)
        
        if frame_idx in detections_per_frame:
            boxes, scores = detections_per_frame[frame_idx]
            if len(boxes) > 0:
                tracker.update(boxes, scores, frame_idx, debug=debug)
            else:
                tracker.update(np.empty((0, 4)), np.empty((0,)), frame_idx, debug=debug)
        else:
            tracker.update(np.empty((0, 4)), np.empty((0,)), frame_idx, debug=debug)
        
        # Log track creation/deletion
        new_track_count = len(tracker.tracks)
        if new_track_count != prev_track_count:
            tracks_created_log.append((frame_idx, prev_track_count, new_track_count))
    
    # Print debug summary if tracks were created/deleted
    if tracks_created_log:
        print(f"[tracker debug] Track changes during processing:")
        # for frame_idx, prev, new in tracks_created_log[:20]:  # First 20 events
        #     if new > prev:
        #         print(f"  Frame {frame_idx}: +{new - prev} tracks (total: {new})")
        #     else:
        #         print(f"  Frame {frame_idx}: -{prev - new} tracks (total: {new})")
        # if len(tracks_created_log) > 20:
        #     print(f"  ... and {len(tracks_created_log) - 20} more changes")
    else:
        print(f"[tracker debug] WARNING: No tracks were ever created during {max_frame + 1} frames!")
    
    tracker.finalize()
    tracker.frame_count = max_frame + 1
    
    return tracker
