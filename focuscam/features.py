"""Feature extraction utilities for FocusCam."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import numpy as np


# MediaPipe face mesh indices for the iris-refined mesh.
LEFT_EYE_LANDMARKS = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_LANDMARKS = [362, 385, 387, 263, 373, 380]
LEFT_IRIS_LANDMARKS = [468, 469, 470, 471]
RIGHT_IRIS_LANDMARKS = [473, 474, 475, 476]
MOUTH_UPPER = 13
MOUTH_LOWER = 14


def pairwise_distance(points: np.ndarray, a: int, b: int) -> float:
  """Return Euclidean distance between two indices in a point array."""
  return float(np.linalg.norm(points[a] - points[b]))


def eye_aspect_ratio(landmarks: Iterable[Tuple[float, float]]) -> float:
  """Compute eye aspect ratio from a set of 6 2D eye landmarks."""
  points = np.array(list(landmarks), dtype=np.float32)
  if points.shape != (6, 2):
    raise ValueError("EAR expects 6 2D landmarks")
  vertical = pairwise_distance(points, 1, 5) + pairwise_distance(points, 2, 4)
  horizontal = 2.0 * pairwise_distance(points, 0, 3)
  if horizontal == 0.0:
    return 0.0
  return float(vertical / horizontal)


@dataclass
class RollingWindow:
  """Maintain a fixed-length window of float samples with helper stats."""

  maxlen: int
  buffer: Deque[float] = field(default_factory=deque, init=False)

  def __post_init__(self) -> None:
    self.buffer = deque(maxlen=self.maxlen)

  def append(self, value: float) -> None:
    self.buffer.append(float(value))

  def to_array(self) -> np.ndarray:
    if not self.buffer:
      return np.empty(0, dtype=np.float32)
    return np.fromiter(self.buffer, dtype=np.float32)

  def mean(self) -> float:
    arr = self.to_array()
    return float(arr.mean()) if arr.size else 0.0

  def count_below(self, threshold: float) -> int:
    arr = self.to_array()
    if arr.size == 0:
      return 0
    return int(np.sum(arr < threshold))


@dataclass
class FrameObservation:
  """Per-frame measurements derived from landmarks."""

  ear: float
  gaze_point: Optional[Tuple[float, float]] = None
  head_center: Optional[Tuple[float, float]] = None
  mouth_ratio: Optional[float] = None


@dataclass
class FocusMetrics:
  """Aggregated metrics computed over the rolling window."""

  perclos: float = 0.0
  perclos_short: float = 0.0
  blink_rate: float = 0.0
  blinks: int = 0
  ear_average: float = 0.0
  ear_smoothed: float = 0.0
  gaze_std: float = 0.0
  head_motion: float = 0.0
  mouth_activity: float = 0.0


class FeatureAggregator:
  """Compute time-windowed focus metrics from frame-wise landmarks."""

  def __init__(
    self,
    window_frames: int,
    ear_threshold: float = 0.21,
    min_blink_interval_ms: int = 200,
    target_fps: float = 30.0,
    ear_smoothing_alpha: float = 0.2,
    short_window_frames: Optional[int] = None,
  ) -> None:
    self.ears = RollingWindow(window_frames)
    self.ear_threshold = ear_threshold
    self.target_fps = target_fps
    self.min_blink_frames = max(1, int((min_blink_interval_ms / 1000.0) * target_fps))
    self.blink_frames: Deque[int] = deque(maxlen=window_frames)
    self.frame_index = 0
    default_short = max(1, int(target_fps * 12))
    self.short_window_frames = short_window_frames or default_short
    self.short_ears = RollingWindow(self.short_window_frames)
    self.gaze_x = RollingWindow(window_frames)
    self.gaze_y = RollingWindow(window_frames)
    self.head_x = RollingWindow(window_frames)
    self.head_y = RollingWindow(window_frames)
    self.mouth_ratios = RollingWindow(window_frames)
    self._smoothed_ear: Optional[float] = None
    self.ear_smoothing_alpha = np.clip(ear_smoothing_alpha, 0.0, 1.0)

  def update(self, obs: FrameObservation) -> FocusMetrics:
    """Update buffers with the latest frame observation."""
    ear_value = obs.ear
    self.ears.append(ear_value)
    self._smooth_ear(ear_value)
    self._detect_blink(ear_value)
    self.short_ears.append(ear_value)
    if obs.gaze_point:
      self.gaze_x.append(obs.gaze_point[0])
      self.gaze_y.append(obs.gaze_point[1])
    if obs.head_center:
      self.head_x.append(obs.head_center[0])
      self.head_y.append(obs.head_center[1])
    if obs.mouth_ratio is not None:
      self.mouth_ratios.append(obs.mouth_ratio)
    self.frame_index += 1
    return self.compute_metrics()

  def _smooth_ear(self, ear_value: float) -> None:
    if self._smoothed_ear is None:
      self._smoothed_ear = ear_value
      return
    alpha = self.ear_smoothing_alpha
    self._smoothed_ear = (1 - alpha) * self._smoothed_ear + alpha * ear_value

  def _detect_blink(self, ear_value: float) -> None:
    """Very lightweight blink detector using threshold crossing."""
    if ear_value < self.ear_threshold:
      if not self.blink_frames or (self.frame_index - self.blink_frames[-1]) > self.min_blink_frames:
        self.blink_frames.append(self.frame_index)

  def compute_metrics(self) -> FocusMetrics:
    """Return aggregated metrics over the current window."""
    arr = self.ears.to_array()
    metrics = FocusMetrics()
    if arr.size == 0:
      return metrics

    metrics.ear_average = float(arr.mean())
    metrics.ear_smoothed = float(self._smoothed_ear if self._smoothed_ear is not None else metrics.ear_average)
    perclos = float(np.sum(arr < self.ear_threshold)) / float(arr.size)
    metrics.perclos = perclos
    arr_short = self.short_ears.to_array()
    metrics.perclos_short = (
      float(np.sum(arr_short < self.ear_threshold)) / float(arr_short.size)
      if arr_short.size
      else perclos
    )

    blinks_in_window = [
      frame for frame in self.blink_frames if frame >= (self.frame_index - self.ears.maxlen)
    ]
    metrics.blinks = len(blinks_in_window)
    window_seconds = max(1.0, arr.size / self.target_fps)
    metrics.blink_rate = metrics.blinks / window_seconds * 60.0

    metrics.gaze_std = self._combine_std(self.gaze_x, self.gaze_y)
    metrics.head_motion = self._combine_std(self.head_x, self.head_y)
    metrics.mouth_activity = self.mouth_ratios.mean()

    return metrics

  def set_ear_threshold(self, threshold: float) -> None:
    self.ear_threshold = float(max(0.01, threshold))

  @staticmethod
  def _combine_std(window_x: RollingWindow, window_y: RollingWindow) -> float:
    arr_x = window_x.to_array()
    arr_y = window_y.to_array()
    if arr_x.size < 2 or arr_y.size < 2:
      return 0.0
    var = float(np.var(arr_x) + np.var(arr_y))
    return float(np.sqrt(var))


def extract_eye_landmarks(landmark_list, indices: List[int]) -> List[Tuple[float, float]]:
  """Project MediaPipe landmarks to normalized 2D coordinates."""
  return [(landmark_list[i].x, landmark_list[i].y) for i in indices]


def compute_ear_from_landmarks(landmarks) -> float:
  """Compute average EAR from MediaPipe face mesh landmarks."""
  eye_left = extract_eye_landmarks(landmarks, LEFT_EYE_LANDMARKS)
  eye_right = extract_eye_landmarks(landmarks, RIGHT_EYE_LANDMARKS)
  ear_left = eye_aspect_ratio(eye_left)
  ear_right = eye_aspect_ratio(eye_right)
  return (ear_left + ear_right) / 2.0


def compute_frame_observation(landmarks) -> FrameObservation:
  """Extract per-frame observation values from landmarks."""
  coords = np.array([(lm.x, lm.y) for lm in landmarks], dtype=np.float32)
  ear = compute_ear_from_landmarks(landmarks)
  xs = coords[:, 0]
  ys = coords[:, 1]
  face_height = max(float(ys.max() - ys.min()), 1e-4)
  head_center = (float(xs.mean()), float(ys.mean()))

  try:
    gaze_left = coords[LEFT_IRIS_LANDMARKS].mean(axis=0)
    gaze_right = coords[RIGHT_IRIS_LANDMARKS].mean(axis=0)
  except IndexError:
    gaze_left = np.array(extract_eye_landmarks(landmarks, LEFT_EYE_LANDMARKS)).mean(axis=0)
    gaze_right = np.array(extract_eye_landmarks(landmarks, RIGHT_EYE_LANDMARKS)).mean(axis=0)
  gaze_point = tuple(((gaze_left + gaze_right) / 2.0).tolist())

  mouth_ratio = float(abs(coords[MOUTH_UPPER, 1] - coords[MOUTH_LOWER, 1]) / face_height)

  return FrameObservation(
    ear=ear,
    gaze_point=(float(gaze_point[0]), float(gaze_point[1])),
    head_center=head_center,
    mouth_ratio=mouth_ratio,
  )


def metrics_to_dict(metrics: FocusMetrics) -> Dict[str, float]:
  """Convert FocusMetrics to a plain dictionary for serialization."""
  return {
    "perclos": metrics.perclos,
    "perclos_short": metrics.perclos_short,
    "blink_rate": metrics.blink_rate,
    "blinks": float(metrics.blinks),
    "ear_average": metrics.ear_average,
    "ear_smoothed": metrics.ear_smoothed,
    "gaze_std": metrics.gaze_std,
    "head_motion": metrics.head_motion,
    "mouth_activity": metrics.mouth_activity,
  }
