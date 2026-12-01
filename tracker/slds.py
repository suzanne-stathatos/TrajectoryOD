#!/usr/bin/env python3
"""
Switching Linear Dynamical System (SLDS) tracker for multi-object tracking.

Key concept: Instead of a single Kalman filter with fixed dynamics, SLDS maintains
multiple "modes" (dynamics regimes) and switches between them based on observations.
This is useful for:
- Different river/current conditions (fish in fast vs slow water)
- Different fish behaviors (cruising vs darting vs stationary)
- Different depth strata with different flow properties

Components:
1. SLDSBoxTracker: Single-object tracker with multiple dynamics modes
2. SLDSTrackManager: Multi-object tracker using SLDS for state estimation
3. LearnableSLDSParams: Learnable transition matrices and mode probabilities
"""

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_MAX_AGE,
    DEFAULT_MIN_HITS,
    DEFAULT_CONF_THRES_HIGH,
    DEFAULT_CONF_THRES_LOW,
    DEFAULT_ANGLE_GATE_THRESHOLD,
)


@dataclass
class DynamicsMode:
    """A single dynamics mode for the SLDS."""
    name: str
    process_noise_scale: float = 1.0
    expected_velocity: float = 0.0
    velocity_variance: float = 1.0
    angular_stability: float = 1.0
    drift_bias: Tuple[float, float] = (0.0, 0.0)


DYNAMICS_MODES = {
    'cruise': DynamicsMode(
        name='cruise',
        process_noise_scale=1.0,
        expected_velocity=5.0,
        velocity_variance=2.0,
        angular_stability=0.8,
    ),
    'dart': DynamicsMode(
        name='dart',
        process_noise_scale=3.0,
        expected_velocity=15.0,
        velocity_variance=10.0,
        angular_stability=0.5,
    ),
    'hover': DynamicsMode(
        name='hover',
        process_noise_scale=0.3,
        expected_velocity=1.0,
        velocity_variance=0.5,
        angular_stability=0.95,
    ),
    'current_fast': DynamicsMode(
        name='current_fast',
        process_noise_scale=1.5,
        expected_velocity=8.0,
        velocity_variance=3.0,
        angular_stability=0.7,
        drift_bias=(0.0, 5.0),
    ),
    'current_slow': DynamicsMode(
        name='current_slow',
        process_noise_scale=0.8,
        expected_velocity=3.0,
        velocity_variance=1.5,
        angular_stability=0.85,
        drift_bias=(0.0, 2.0),
    ),
}


class SLDSBoxTracker:
    """Kalman Filter tracker with Switching Linear Dynamics."""
    count = 0

    def __init__(
        self,
        bbox: np.ndarray,
        score: float,
        frame_id: int,
        frame_width: int = 512,
        frame_height: int = 512,
        modes: Optional[List[str]] = None,
        initial_mode: str = 'cruise',
    ):
        self.frame_width = frame_width
        self.frame_height = frame_height

        if modes is None:
            modes = list(DYNAMICS_MODES.keys())
        self.mode_names = modes
        self.modes = [DYNAMICS_MODES[m] for m in modes]
        self.n_modes = len(self.modes)

        self.mode_probs = np.ones(self.n_modes) / self.n_modes
        if initial_mode in modes:
            idx = modes.index(initial_mode)
            self.mode_probs = np.ones(self.n_modes) * 0.1 / (self.n_modes - 1)
            self.mode_probs[idx] = 0.9

        self.transition_matrix = self._create_transition_matrix()
        self.kalman_filters = [self._create_kalman_filter(mode) for mode in self.modes]

        z0 = self._bbox_to_z(bbox)
        for kf in self.kalman_filters:
            kf['x'][:5] = z0

        self.track_id = SLDSBoxTracker.count
        SLDSBoxTracker.count += 1

        self.hits = 1
        self.hit_streak = 1
        self.age = 0
        self.time_since_update = 0

        self.boxes: List[np.ndarray] = [bbox.copy()]
        self.scores: List[float] = [score]
        self.frame_ids: List[int] = [frame_id]
        self.angles: List[float] = [self._compute_angle(bbox)]
        self.mode_history: List[str] = [self.current_mode]

        self.state = 'tentative'

    @classmethod
    def reset_count(cls):
        cls.count = 0

    @property
    def current_mode(self) -> str:
        return self.mode_names[np.argmax(self.mode_probs)]

    def _create_transition_matrix(self) -> np.ndarray:
        n = self.n_modes
        self_prob = 0.8
        other_prob = (1 - self_prob) / (n - 1) if n > 1 else 0
        trans = np.ones((n, n)) * other_prob
        np.fill_diagonal(trans, self_prob)
        return trans

    def _compute_angle(self, bbox: np.ndarray) -> float:
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        dx = center_x - self.frame_width / 2
        dy = self.frame_height - center_y
        angle = math.degrees(math.atan2(dx, dy))
        return max(-90, min(90, angle))

    def _create_kalman_filter(self, mode: DynamicsMode) -> Dict:
        dim_x = 9
        dim_z = 5

        F = np.eye(dim_x)
        F[0, 5] = 1
        F[1, 6] = 1
        F[2, 7] = 1
        F[4, 8] = 1

        H = np.zeros((dim_z, dim_x))
        H[:5, :5] = np.eye(5)

        Q = np.eye(dim_x) * mode.process_noise_scale
        Q[5, 5] = 1.0 * mode.velocity_variance
        Q[6, 6] = 1.0 * mode.velocity_variance
        Q[7, 7] = 0.1 * mode.process_noise_scale
        Q[4, 4] = 0.5 * (1.0 / mode.angular_stability)
        Q[8, 8] = 0.1 * (1.0 / mode.angular_stability)

        R = np.eye(dim_z) * 10
        R[4, 4] = 5

        P = np.eye(dim_x) * 100
        P[5:, 5:] *= 1000

        x = np.zeros(dim_x)
        drift_x, drift_y = mode.drift_bias
        x[5] = drift_x
        x[6] = drift_y

        return {'F': F, 'H': H, 'Q': Q, 'R': R, 'P': P, 'x': x, 'mode': mode}

    def _bbox_to_z(self, bbox: np.ndarray) -> np.ndarray:
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        cx = bbox[0] + w / 2
        cy = bbox[1] + h / 2
        area = w * h
        aspect = w / (h + 1e-6)
        angle = self._compute_angle(bbox)
        return np.array([cx, cy, area, aspect, angle])

    def _z_to_bbox(self, z: np.ndarray) -> np.ndarray:
        cx, cy, area, aspect = z[:4]
        area = max(area, 1)
        w = np.sqrt(area * aspect)
        h = area / (w + 1e-6)
        return np.array([cx - w/2, cy - h/2, cx + w/2, cy + h/2])

    def _compute_mode_likelihood(self, kf: Dict, z: np.ndarray) -> float:
        y = z - kf['H'] @ kf['x']
        S = kf['H'] @ kf['P'] @ kf['H'].T + kf['R']
        try:
            S_inv = np.linalg.inv(S)
            log_det = np.log(np.linalg.det(S) + 1e-10)
            mahal = y.T @ S_inv @ y
            log_lik = -0.5 * (mahal + log_det + len(z) * np.log(2 * np.pi))
            return np.exp(log_lik)
        except np.linalg.LinAlgError:
            return 1e-10

    def predict(self, target_frame_id: Optional[int] = None) -> np.ndarray:
        self.mode_probs = self.transition_matrix.T @ self.mode_probs
        prob_sum = self.mode_probs.sum()
        if prob_sum < 1e-10 or not np.isfinite(prob_sum):
            # Reset to uniform if probabilities collapsed
            self.mode_probs = np.ones(self.n_modes) / self.n_modes
        else:
            self.mode_probs /= prob_sum

        predictions = []
        for kf in self.kalman_filters:
            kf['x'] = kf['F'] @ kf['x']
            kf['P'] = kf['F'] @ kf['P'] @ kf['F'].T + kf['Q']
            kf['x'][4] = np.clip(kf['x'][4], -90, 90)
            predictions.append(self._z_to_bbox(kf['x'][:5]))

        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1

        weighted_pred = np.zeros(4)
        for i, pred in enumerate(predictions):
            weighted_pred += self.mode_probs[i] * pred
        return weighted_pred

    def get_predicted_angle(self) -> float:
        angle = 0.0
        for i, kf in enumerate(self.kalman_filters):
            angle += self.mode_probs[i] * kf['x'][4]
        return angle

    def get_angular_velocity(self) -> float:
        v_angle = 0.0
        for i, kf in enumerate(self.kalman_filters):
            v_angle += self.mode_probs[i] * kf['x'][8]
        return v_angle

    def update(self, bbox: np.ndarray, score: float, frame_id: int):
        z = self._bbox_to_z(bbox)

        likelihoods = np.array([
            self._compute_mode_likelihood(kf, z) for kf in self.kalman_filters
        ])
        self.mode_probs = likelihoods * self.mode_probs
        prob_sum = self.mode_probs.sum()
        if prob_sum < 1e-10 or not np.isfinite(prob_sum):
            # Reset to uniform if probabilities collapsed
            self.mode_probs = np.ones(self.n_modes) / self.n_modes
        else:
            self.mode_probs /= prob_sum

        for kf in self.kalman_filters:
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
            self.mode_history.append(self.current_mode)

        if self.state == 'tentative' and self.hits >= 2:
            self.state = 'confirmed'

    def is_confirmed(self, min_hits: int, frame_count: int) -> bool:
        return (self.time_since_update < 1 and
                (self.hit_streak >= min_hits or frame_count <= min_hits))

    def get_state(self) -> np.ndarray:
        weighted_state = np.zeros(5)
        for i, kf in enumerate(self.kalman_filters):
            weighted_state += self.mode_probs[i] * kf['x'][:5]
        return self._z_to_bbox(weighted_state)

    def get_velocity(self) -> Tuple[float, float]:
        vx = sum(self.mode_probs[i] * kf['x'][5] for i, kf in enumerate(self.kalman_filters))
        vy = sum(self.mode_probs[i] * kf['x'][6] for i, kf in enumerate(self.kalman_filters))
        return float(vx), float(vy)

    def get_mode_distribution(self) -> Dict[str, float]:
        return {name: prob for name, prob in zip(self.mode_names, self.mode_probs)}


class SLDSTrackManager:
    """Multi-object tracker using SLDS for state estimation."""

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
        dynamics_modes: Optional[List[str]] = None,
        initial_mode: str = 'cruise',
    ):
        self.iou_threshold = iou_threshold
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.max_age = max_age
        self.min_hits = min_hits
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.use_expanded_iou = use_expanded_iou
        self.box_expand_ratio = box_expand_ratio
        self.angle_gate_threshold = angle_gate_threshold
        self.dynamics_modes = dynamics_modes if dynamics_modes else list(DYNAMICS_MODES.keys())
        self.initial_mode = initial_mode

        self.tracks: List[SLDSBoxTracker] = []
        self.dead_tracks: List[SLDSBoxTracker] = []
        self.next_id = 1
        self.frame_count = 0
        self.frame_detections: Dict[int, List[Tuple[np.ndarray, float, Optional[int]]]] = {}

    def _iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter
        return inter / union if union > 0 else 0

    def _center_distance(self, box1: np.ndarray, box2: np.ndarray) -> float:
        cx1 = (box1[0] + box1[2]) / 2
        cy1 = (box1[1] + box1[3]) / 2
        cx2 = (box2[0] + box2[2]) / 2
        cy2 = (box2[1] + box2[3]) / 2
        dist = np.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)
        diagonal = np.sqrt(self.frame_width ** 2 + self.frame_height ** 2)
        return dist / diagonal if diagonal > 0 else dist

    def _expanded_iou(self, box1: np.ndarray, box2: np.ndarray, expand_ratio: float = 0.5) -> float:
        w1, h1 = box1[2] - box1[0], box1[3] - box1[1]
        exp_box1 = np.array([
            box1[0] - w1 * expand_ratio / 2, box1[1] - h1 * expand_ratio / 2,
            box1[2] + w1 * expand_ratio / 2, box1[3] + h1 * expand_ratio / 2
        ])
        w2, h2 = box2[2] - box2[0], box2[3] - box2[1]
        exp_box2 = np.array([
            box2[0] - w2 * expand_ratio / 2, box2[1] - h2 * expand_ratio / 2,
            box2[2] + w2 * expand_ratio / 2, box2[3] + h2 * expand_ratio / 2
        ])
        return self._iou(exp_box1, exp_box2)

    def _compute_angle(self, box: np.ndarray) -> float:
        center_x = (box[0] + box[2]) / 2
        center_y = (box[1] + box[3]) / 2
        dx = center_x - self.frame_width / 2
        dy = self.frame_height - center_y
        angle = math.degrees(math.atan2(dx, dy))
        return max(-90, min(90, angle))

    def update(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        frame_id: int,
        debug: bool = False,
    ) -> Dict[int, int]:
        self.frame_count += 1
        det_to_track = {}

        if len(boxes) == 0:
            for track in self.tracks:
                track.predict()
            for t in self.tracks:
                if t.time_since_update > self.max_age:
                    self.dead_tracks.append(t)
            self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
            self.frame_detections[frame_id] = []
            return det_to_track

        track_predictions = []
        for track in self.tracks:
            pred = track.predict()
            track_predictions.append(pred)

        high_conf_indices = [i for i in range(len(scores)) if scores[i] >= self.high_thresh]
        low_conf_indices = [i for i in range(len(scores)) if self.low_thresh <= scores[i] < self.high_thresh]

        matched_dets = set()
        matched_tracks = set()

        # Stage 1: High confidence
        for det_idx in high_conf_indices:
            det_box = boxes[det_idx]
            det_angle = self._compute_angle(det_box)
            best_score = 0
            best_track_idx = -1

            for track_idx, track in enumerate(self.tracks):
                if track_idx in matched_tracks:
                    continue
                pred = track_predictions[track_idx]

                if self.angle_gate_threshold > 0 and track.hits >= 3:
                    pred_angle = track.get_predicted_angle()
                    if abs(det_angle - pred_angle) > self.angle_gate_threshold:
                        continue

                iou = self._iou(det_box, pred)
                if iou >= self.iou_threshold and iou > best_score:
                    best_score = iou
                    best_track_idx = track_idx
                    continue

                if self.use_expanded_iou:
                    exp_iou = self._expanded_iou(det_box, pred, self.box_expand_ratio)
                    if exp_iou >= self.iou_threshold:
                        score = exp_iou * 0.9
                        if score > best_score:
                            best_score = score
                            best_track_idx = track_idx
                        continue

                dist = self._center_distance(det_box, pred)
                if dist < 0.15:
                    score = (1.0 - dist) * 0.5
                    if score > best_score:
                        best_score = score
                        best_track_idx = track_idx

            if best_track_idx >= 0:
                self.tracks[best_track_idx].update(boxes[det_idx], scores[det_idx], frame_id)
                det_to_track[det_idx] = self.tracks[best_track_idx].track_id
                matched_dets.add(det_idx)
                matched_tracks.add(best_track_idx)

        # Stage 2: Low confidence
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

                if self.angle_gate_threshold > 0 and track.hits >= 3:
                    pred_angle = track.get_predicted_angle()
                    if abs(det_angle - pred_angle) > self.angle_gate_threshold * 1.5:
                        continue

                low_conf_iou_thresh = self.iou_threshold * 0.5
                iou = self._iou(det_box, pred)
                if iou >= low_conf_iou_thresh and iou > best_score:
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

                dist = self._center_distance(det_box, pred)
                if dist < 0.2:
                    score = (1.0 - dist) * 0.4
                    if score > best_score:
                        best_score = score
                        best_track_idx = track_idx

            if best_track_idx >= 0:
                self.tracks[best_track_idx].update(boxes[det_idx], scores[det_idx], frame_id)
                det_to_track[det_idx] = self.tracks[best_track_idx].track_id
                matched_dets.add(det_idx)
                matched_tracks.add(best_track_idx)

        # Create new tracks
        for det_idx in high_conf_indices:
            if det_idx not in matched_dets:
                new_track = SLDSBoxTracker(
                    bbox=boxes[det_idx],
                    score=scores[det_idx],
                    frame_id=frame_id,
                    frame_width=self.frame_width,
                    frame_height=self.frame_height,
                    modes=self.dynamics_modes,
                    initial_mode=self.initial_mode,
                )
                new_track.track_id = self.next_id
                self.tracks.append(new_track)
                det_to_track[det_idx] = self.next_id
                self.next_id += 1

        # Archive old tracks
        for t in self.tracks:
            if t.time_since_update > self.max_age:
                self.dead_tracks.append(t)
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        self.frame_detections[frame_id] = [
            (boxes[i], scores[i], det_to_track.get(i, -1))
            for i in range(len(boxes))
        ]

        return det_to_track

    def finalize(self):
        pass

    def get_valid_tracks(self) -> Dict[int, SLDSBoxTracker]:
        valid = {}
        for t in self.tracks + self.dead_tracks:
            if t.hits >= self.min_hits:
                valid[t.track_id] = t
        return valid

    def get_track_consistent_detections(self) -> Dict[int, List[Tuple[int, np.ndarray, float]]]:
        valid_tracks = self.get_valid_tracks()
        return {tid: list(zip(t.frame_ids, t.boxes, t.scores)) for tid, t in valid_tracks.items()}

    def get_mode_statistics(self) -> Dict[str, int]:
        mode_counts = defaultdict(int)
        for t in self.tracks + self.dead_tracks:
            for mode in t.mode_history:
                mode_counts[mode] += 1
        return dict(mode_counts)


class LearnableSLDSParams(nn.Module):
    """Learnable SLDS parameters for domain adaptation."""

    def __init__(self, n_modes: int = 5, mode_names: Optional[List[str]] = None):
        super().__init__()
        self.n_modes = n_modes
        self.mode_names = mode_names or list(DYNAMICS_MODES.keys())[:n_modes]

        init_trans = torch.zeros(n_modes, n_modes)
        init_trans.fill_diagonal_(2.0)
        self.raw_transition = nn.Parameter(init_trans)
        self.raw_process_noise = nn.Parameter(torch.zeros(n_modes))
        self.raw_velocity_mean = nn.Parameter(torch.zeros(n_modes))
        self.raw_velocity_std = nn.Parameter(torch.zeros(n_modes))

    @property
    def transition_matrix(self) -> torch.Tensor:
        return F.softmax(self.raw_transition, dim=1)

    @property
    def process_noise_scales(self) -> torch.Tensor:
        return torch.exp(self.raw_process_noise)

    def get_params_dict(self) -> Dict[str, np.ndarray]:
        return {
            'transition_matrix': self.transition_matrix.detach().cpu().numpy(),
            'process_noise_scales': self.process_noise_scales.detach().cpu().numpy(),
        }


def run_slds_tracking_on_detections(
    detections_per_frame: Dict[int, Tuple[np.ndarray, np.ndarray]],
    image_size: Union[int, Tuple[int, int]],
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    max_age: int = DEFAULT_MAX_AGE,
    min_hits: int = DEFAULT_MIN_HITS,
    high_thresh: float = DEFAULT_CONF_THRES_HIGH,
    low_thresh: float = DEFAULT_CONF_THRES_LOW,
    angle_gate_threshold: float = 30.0,
    dynamics_modes: Optional[List[str]] = None,
    initial_mode: str = 'cruise',
    debug: bool = False,
) -> SLDSTrackManager:
    """Run SLDS tracking on pre-computed detections."""
    SLDSBoxTracker.reset_count()

    if isinstance(image_size, tuple):
        frame_width, frame_height = image_size
    else:
        frame_width = frame_height = image_size

    tracker = SLDSTrackManager(
        iou_threshold=iou_threshold,
        max_age=max_age,
        min_hits=min_hits,
        frame_width=frame_width,
        frame_height=frame_height,
        high_thresh=high_thresh,
        low_thresh=low_thresh,
        angle_gate_threshold=angle_gate_threshold,
        dynamics_modes=dynamics_modes,
        initial_mode=initial_mode,
    )

    if not detections_per_frame:
        return tracker

    max_frame = max(detections_per_frame.keys())

    for frame_idx in range(max_frame + 1):
        if frame_idx in detections_per_frame:
            boxes, scores = detections_per_frame[frame_idx]
            if len(boxes) > 0:
                tracker.update(boxes, scores, frame_idx, debug=debug)
            else:
                tracker.update(np.empty((0, 4)), np.empty((0,)), frame_idx)
        else:
            tracker.update(np.empty((0, 4)), np.empty((0,)), frame_idx)

    tracker.finalize()
    tracker.frame_count = max_frame + 1

    if debug:
        print(f"[SLDS] Mode statistics: {tracker.get_mode_statistics()}")

    return tracker
