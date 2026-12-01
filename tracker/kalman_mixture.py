#!/usr/bin/env python3
"""
Mixture of Kalman Filters tracker for multi-object tracking.

Key concept: Instead of a single Kalman filter, maintain a bank of Kalman filters
with different process noise assumptions. Select the best filter based on
innovation likelihood (confidence in predictions).

This is simpler than full SLDS (no mode switching dynamics) but captures the
idea of having multiple hypotheses for object motion.

Filters in the mixture:
1. LOW_NOISE: For stable, predictable motion (hovering fish)
2. MEDIUM_NOISE: Standard motion model
3. HIGH_NOISE: For erratic, unpredictable motion (darting fish)
4. DIRECTIONAL: Strong velocity prior (fish in current)

The filter with highest confidence (lowest innovation) is used for prediction.
"""

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .config import (
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_MAX_AGE,
    DEFAULT_MIN_HITS,
    DEFAULT_CONF_THRES_HIGH,
    DEFAULT_CONF_THRES_LOW,
    DEFAULT_ANGLE_GATE_THRESHOLD,
)


@dataclass
class KalmanFilterConfig:
    """Configuration for a single Kalman filter in the mixture."""
    name: str
    process_noise_scale: float = 1.0  # Scale factor for Q matrix
    velocity_noise_scale: float = 1.0  # Scale factor for velocity components
    measurement_noise_scale: float = 1.0  # Scale factor for R matrix
    velocity_damping: float = 1.0  # Damping factor for velocity (< 1 means velocity decays)


# Predefined filter configurations for the mixture
FILTER_CONFIGS = {
    'low_noise': KalmanFilterConfig(
        name='low_noise',
        process_noise_scale=0.3,
        velocity_noise_scale=0.2,
        measurement_noise_scale=1.0,
        velocity_damping=0.98,  # Slight velocity decay
    ),
    'medium_noise': KalmanFilterConfig(
        name='medium_noise',
        process_noise_scale=1.0,
        velocity_noise_scale=1.0,
        measurement_noise_scale=1.0,
        velocity_damping=1.0,
    ),
    'high_noise': KalmanFilterConfig(
        name='high_noise',
        process_noise_scale=3.0,
        velocity_noise_scale=5.0,
        measurement_noise_scale=0.8,  # Trust measurements more
        velocity_damping=0.9,  # Velocity not as reliable
    ),
    'directional': KalmanFilterConfig(
        name='directional',
        process_noise_scale=0.5,
        velocity_noise_scale=0.3,  # Low velocity noise - strong velocity prior
        measurement_noise_scale=1.5,  # Less trust in measurements
        velocity_damping=1.0,
    ),
}


class KalmanMixtureBoxTracker:
    """
    Single-object tracker using a mixture of Kalman filters.

    Maintains multiple KFs with different noise assumptions and selects
    the best one based on prediction confidence.
    """
    count = 0

    def __init__(
        self,
        bbox: np.ndarray,
        score: float,
        frame_id: int,
        frame_width: int = 512,
        frame_height: int = 512,
        filter_configs: Optional[List[str]] = None,
    ):
        self.frame_width = frame_width
        self.frame_height = frame_height

        # Setup filter bank
        if filter_configs is None:
            filter_configs = list(FILTER_CONFIGS.keys())
        self.config_names = filter_configs
        self.configs = [FILTER_CONFIGS[name] for name in filter_configs]
        self.n_filters = len(self.configs)

        # Create Kalman filter for each configuration
        self.kalman_filters = [self._create_kalman_filter(cfg) for cfg in self.configs]

        # Filter weights (based on recent performance)
        self.filter_weights = np.ones(self.n_filters) / self.n_filters

        # Track which filter was best recently
        self.best_filter_idx = 1  # Start with medium_noise
        self.best_filter_history: List[int] = []

        # Initialize all filters with same state
        z0 = self._bbox_to_z(bbox)
        for kf in self.kalman_filters:
            kf['x'][:5] = z0

        # Track metadata
        self.track_id = KalmanMixtureBoxTracker.count
        KalmanMixtureBoxTracker.count += 1

        self.hits = 1
        self.hit_streak = 1
        self.age = 0
        self.time_since_update = 0

        self.boxes: List[np.ndarray] = [bbox.copy()]
        self.scores: List[float] = [score]
        self.frame_ids: List[int] = [frame_id]
        self.angles: List[float] = [self._compute_angle(bbox)]

        self.state = 'tentative'

    @classmethod
    def reset_count(cls):
        cls.count = 0

    @property
    def best_filter_name(self) -> str:
        return self.config_names[self.best_filter_idx]

    def _compute_angle(self, bbox: np.ndarray) -> float:
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        dx = center_x - self.frame_width / 2
        dy = self.frame_height - center_y
        angle = math.degrees(math.atan2(dx, dy))
        return max(-90, min(90, angle))

    def _create_kalman_filter(self, config: KalmanFilterConfig) -> Dict:
        """Create Kalman filter with specific noise configuration."""
        dim_x = 9  # [cx, cy, area, aspect, angle, vx, vy, va, v_angle]
        dim_z = 5

        # State transition matrix F
        F = np.eye(dim_x)
        F[0, 5] = 1  # cx += vx
        F[1, 6] = 1  # cy += vy
        F[2, 7] = 1  # area += va
        F[4, 8] = 1  # angle += v_angle

        # Apply velocity damping
        F[5, 5] = config.velocity_damping
        F[6, 6] = config.velocity_damping
        F[7, 7] = config.velocity_damping
        F[8, 8] = config.velocity_damping

        # Measurement matrix H
        H = np.zeros((dim_z, dim_x))
        H[:5, :5] = np.eye(5)

        # Process noise Q - scaled by config
        Q = np.eye(dim_x) * config.process_noise_scale
        Q[5, 5] = 1.0 * config.velocity_noise_scale
        Q[6, 6] = 1.0 * config.velocity_noise_scale
        Q[7, 7] = 0.1 * config.process_noise_scale
        Q[4, 4] = 0.5 * config.process_noise_scale
        Q[8, 8] = 0.1 * config.process_noise_scale

        # Measurement noise R - scaled by config
        R = np.eye(dim_z) * 10 * config.measurement_noise_scale
        R[4, 4] = 5 * config.measurement_noise_scale

        # Initial state covariance P
        P = np.eye(dim_x) * 100
        P[5:, 5:] *= 1000

        x = np.zeros(dim_x)

        return {'F': F, 'H': H, 'Q': Q, 'R': R, 'P': P, 'x': x, 'config': config}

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

    def _compute_innovation_likelihood(self, kf: Dict, z: np.ndarray) -> float:
        """
        Compute likelihood of observation given filter's prediction.

        Higher likelihood = filter predicted well = more confident.
        """
        # Predicted measurement
        z_pred = kf['H'] @ kf['x']
        # Innovation (residual)
        y = z - z_pred
        # Innovation covariance
        S = kf['H'] @ kf['P'] @ kf['H'].T + kf['R']

        try:
            S_inv = np.linalg.inv(S)
            # Mahalanobis distance
            mahal = y.T @ S_inv @ y
            # Log likelihood (ignoring constant terms)
            log_det = np.log(np.linalg.det(S) + 1e-10)
            log_lik = -0.5 * (mahal + log_det)
            return np.exp(log_lik)
        except np.linalg.LinAlgError:
            return 1e-10

    def _select_best_filter(self, z: np.ndarray) -> int:
        """Select the filter with highest likelihood for the observation."""
        likelihoods = np.array([
            self._compute_innovation_likelihood(kf, z) for kf in self.kalman_filters
        ])

        # Update weights using exponential moving average
        alpha = 0.3  # Learning rate for weight update
        self.filter_weights = (1 - alpha) * self.filter_weights + alpha * likelihoods
        self.filter_weights /= self.filter_weights.sum() + 1e-10

        return np.argmax(likelihoods)

    def predict(self, target_frame_id: Optional[int] = None) -> np.ndarray:
        """Predict using the best filter from the mixture."""
        # Predict with all filters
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

        # Return prediction from best filter (or weighted combination)
        # Option 1: Use best filter only
        # return predictions[self.best_filter_idx]

        # Option 2: Weighted combination
        weighted_pred = np.zeros(4)
        for i, pred in enumerate(predictions):
            weighted_pred += self.filter_weights[i] * pred
        return weighted_pred

    def get_predicted_angle(self) -> float:
        """Get weighted predicted angle."""
        angle = 0.0
        for i, kf in enumerate(self.kalman_filters):
            angle += self.filter_weights[i] * kf['x'][4]
        return angle

    def get_angular_velocity(self) -> float:
        """Get weighted angular velocity."""
        v_angle = 0.0
        for i, kf in enumerate(self.kalman_filters):
            v_angle += self.filter_weights[i] * kf['x'][8]
        return v_angle

    def update(self, bbox: np.ndarray, score: float, frame_id: int):
        """Update all filters and select the best one."""
        z = self._bbox_to_z(bbox)

        # Select best filter before update (based on prediction accuracy)
        self.best_filter_idx = self._select_best_filter(z)
        self.best_filter_history.append(self.best_filter_idx)

        # Update ALL filters with the observation
        for kf in self.kalman_filters:
            y = z - kf['H'] @ kf['x']
            S = kf['H'] @ kf['P'] @ kf['H'].T + kf['R']
            try:
                K = kf['P'] @ kf['H'].T @ np.linalg.inv(S)
                kf['x'] = kf['x'] + K @ y
                kf['P'] = (np.eye(9) - K @ kf['H']) @ kf['P']
                kf['x'][4] = np.clip(kf['x'][4], -90, 90)
            except np.linalg.LinAlgError:
                pass  # Keep previous state if update fails

        # Track metadata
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
        return (self.time_since_update < 1 and
                (self.hit_streak >= min_hits or frame_count <= min_hits))

    def get_state(self) -> np.ndarray:
        """Get weighted state from mixture."""
        weighted_state = np.zeros(5)
        for i, kf in enumerate(self.kalman_filters):
            weighted_state += self.filter_weights[i] * kf['x'][:5]
        return self._z_to_bbox(weighted_state)

    def get_velocity(self) -> Tuple[float, float]:
        vx = sum(self.filter_weights[i] * kf['x'][5] for i, kf in enumerate(self.kalman_filters))
        vy = sum(self.filter_weights[i] * kf['x'][6] for i, kf in enumerate(self.kalman_filters))
        return float(vx), float(vy)

    def get_filter_weights(self) -> Dict[str, float]:
        return {name: w for name, w in zip(self.config_names, self.filter_weights)}

    def get_dominant_filter(self) -> str:
        """Get the filter that has been best most often."""
        if not self.best_filter_history:
            return self.config_names[self.best_filter_idx]
        # Count occurrences
        counts = defaultdict(int)
        for idx in self.best_filter_history[-20:]:  # Last 20 frames
            counts[idx] += 1
        dominant_idx = max(counts, key=counts.get)
        return self.config_names[dominant_idx]


class KalmanMixtureTrackManager:
    """Multi-object tracker using Kalman filter mixtures."""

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
        filter_configs: Optional[List[str]] = None,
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
        self.filter_configs = filter_configs if filter_configs else list(FILTER_CONFIGS.keys())

        self.tracks: List[KalmanMixtureBoxTracker] = []
        self.dead_tracks: List[KalmanMixtureBoxTracker] = []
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
                new_track = KalmanMixtureBoxTracker(
                    bbox=boxes[det_idx],
                    score=scores[det_idx],
                    frame_id=frame_id,
                    frame_width=self.frame_width,
                    frame_height=self.frame_height,
                    filter_configs=self.filter_configs,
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

    def get_valid_tracks(self) -> Dict[int, KalmanMixtureBoxTracker]:
        valid = {}
        for t in self.tracks + self.dead_tracks:
            if t.hits >= self.min_hits:
                valid[t.track_id] = t
        return valid

    def get_track_consistent_detections(self) -> Dict[int, List[Tuple[int, np.ndarray, float]]]:
        valid_tracks = self.get_valid_tracks()
        return {tid: list(zip(t.frame_ids, t.boxes, t.scores)) for tid, t in valid_tracks.items()}

    def get_filter_usage_statistics(self) -> Dict[str, Dict[str, float]]:
        """Get statistics on which filters are being used across tracks."""
        stats = {}
        all_tracks = self.tracks + self.dead_tracks
        for t in all_tracks:
            if t.hits >= self.min_hits:
                stats[f"track_{t.track_id}"] = {
                    'dominant_filter': t.get_dominant_filter(),
                    'weights': t.get_filter_weights(),
                }
        return stats


def run_kalman_mixture_tracking_on_detections(
    detections_per_frame: Dict[int, Tuple[np.ndarray, np.ndarray]],
    image_size: Union[int, Tuple[int, int]],
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    max_age: int = DEFAULT_MAX_AGE,
    min_hits: int = DEFAULT_MIN_HITS,
    high_thresh: float = DEFAULT_CONF_THRES_HIGH,
    low_thresh: float = DEFAULT_CONF_THRES_LOW,
    angle_gate_threshold: float = 30.0,
    filter_configs: Optional[List[str]] = None,
    debug: bool = False,
) -> KalmanMixtureTrackManager:
    """Run Kalman mixture tracking on pre-computed detections."""
    KalmanMixtureBoxTracker.reset_count()

    if isinstance(image_size, tuple):
        frame_width, frame_height = image_size
    else:
        frame_width = frame_height = image_size

    tracker = KalmanMixtureTrackManager(
        iou_threshold=iou_threshold,
        max_age=max_age,
        min_hits=min_hits,
        frame_width=frame_width,
        frame_height=frame_height,
        high_thresh=high_thresh,
        low_thresh=low_thresh,
        angle_gate_threshold=angle_gate_threshold,
        filter_configs=filter_configs,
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
        stats = tracker.get_filter_usage_statistics()
        print(f"[KalmanMix] Filter usage: {len(stats)} valid tracks")
        for tid, info in list(stats.items())[:5]:
            print(f"  {tid}: dominant={info['dominant_filter']}")

    return tracker


if __name__ == "__main__":
    print("Testing Kalman Mixture Tracker...")

    np.random.seed(42)
    detections = {}

    # Simulate fish with varying motion
    for f in range(50):
        x = 100 + f * 5 + np.random.randn() * (2 if f < 25 else 8)  # More noise later
        y = 200 + np.sin(f * 0.1) * 20
        boxes = np.array([[x, y, x + 30, y + 15]])
        scores = np.array([0.8])
        detections[f] = (boxes, scores)

    tracker = run_kalman_mixture_tracking_on_detections(
        detections,
        image_size=512,
        debug=True,
    )

    valid_tracks = tracker.get_valid_tracks()
    print(f"\nValid tracks: {len(valid_tracks)}")

    for tid, track in valid_tracks.items():
        print(f"  Track {tid}: hits={track.hits}")
        print(f"    Dominant filter: {track.get_dominant_filter()}")
        print(f"    Filter weights: {track.get_filter_weights()}")
