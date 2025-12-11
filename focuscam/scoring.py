"""Rule-based focus scoring utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

try:
  from .features import FocusMetrics
except ImportError:
  from features import FocusMetrics


@dataclass
class ScoreWeights:
  perclos: float = 0.4
  blink_rate: float = 0.2
  gaze_stability: float = 0.2
  head_stability: float = 0.1
  mouth_activity: float = -0.05
  posture: float = -0.05


def clamp(value: float, min_value: float = 0.0, max_value: float = 100.0) -> float:
  return float(max(min_value, min(max_value, value)))


def compute_focus_score(
  metrics: FocusMetrics, weights: Dict[str, float], tuning: Optional[Dict[str, Dict]] = None
) -> Dict[str, float]:
  """Compute a composite focus score given aggregated metrics."""
  tuning = tuning or {}
  perclos_cfg = tuning.get("perclos", {})

  perclos_component = weights.get("perclos", 0.4) * perclos_score(
    metrics,
    baseline=perclos_cfg.get("baseline", 0.22),
    tolerance=perclos_cfg.get("tolerance", 0.35),
    recovery_bias=perclos_cfg.get("recovery_bias", 0.5),
  )
  blink_rate_component = weights.get("blink_rate", 0.2) * normalize_blink_rate(metrics.blink_rate)
  gaze_component = weights.get("gaze_stability", 0.2) * stability_score(metrics.gaze_std, reference=0.01)
  head_component = weights.get("head_stability", 0.1) * stability_score(metrics.head_motion, reference=0.015)
  mouth_component = weights.get("mouth_activity", -0.05) * mouth_penalty(metrics.mouth_activity)

  score_raw = (perclos_component + blink_rate_component + gaze_component + head_component + mouth_component) * 100.0
  clamped = clamp(score_raw)
  return {
    "raw_score": clamped,
    "score": clamped,
    "details": {
      "perclos_component": perclos_component,
      "blink_rate_component": blink_rate_component,
      "gaze_component": gaze_component,
      "head_component": head_component,
      "mouth_component": mouth_component,
      "perclos": metrics.perclos,
      "perclos_short": metrics.perclos_short,
      "blink_rate": metrics.blink_rate,
      "gaze_std": metrics.gaze_std,
      "head_motion": metrics.head_motion,
      "mouth_activity": metrics.mouth_activity,
      "blinks": metrics.blinks,
    },
  }


def perclos_score(metrics: FocusMetrics, baseline: float, tolerance: float, recovery_bias: float) -> float:
  baseline = max(0.0, min(1.0, baseline))
  tolerance = max(0.05, tolerance)
  recovery_bias = max(0.0, min(1.0, recovery_bias))

  fatigue = max(0.0, metrics.perclos - baseline)
  fatigue_ratio = min(1.0, fatigue / tolerance)

  recent = max(0.0, 1.0 - metrics.perclos_short)
  recovery = min(1.0, recent / max(1e-3, 1.0 - baseline))

  adjusted = 1.0 - fatigue_ratio * (1.0 - recovery_bias * recovery)
  return float(max(0.0, min(1.0, adjusted)))


def normalize_blink_rate(blink_rate: float, target: float = 18.0, tolerance: float = 12.0) -> float:
  """Return a normalized blink rate score (0-1) around target blinks/min."""
  if blink_rate <= 0:
    return 0.0
  lower = max(0.0, target - tolerance)
  upper = target + tolerance
  if blink_rate < lower:
    return blink_rate / lower if lower else 0.0
  if blink_rate > upper:
    return max(0.0, 1.0 - (blink_rate - upper) / upper)
  return 1.0


def stability_score(std_value: float, reference: float, max_multiplier: float = 4.0) -> float:
  """Convert positional standard deviation into stability score (1 is best)."""
  reference = max(reference, 1e-4)
  if std_value <= reference:
    return 1.0
  max_std = reference * max_multiplier
  if std_value >= max_std:
    return 0.0
  return float(1.0 - (std_value - reference) / (max_std - reference))


def mouth_penalty(ratio: float, baseline: float = 0.08, max_ratio: float = 0.3) -> float:
  """Return penalty magnitude (0-1) for mouth opening."""
  ratio = max(0.0, ratio)
  if ratio <= baseline:
    return 0.0
  return float(min(1.0, (ratio - baseline) / max(1e-4, max_ratio - baseline)))


class ScoreSmoother:
  """Separate rise/fall smoothing for focus scores."""

  def __init__(self, rise_alpha: float = 0.3, fall_alpha: float = 0.1):
    self.rise_alpha = float(max(0.0, min(1.0, rise_alpha)))
    self.fall_alpha = float(max(0.0, min(1.0, fall_alpha)))
    self._value: Optional[float] = None

  def update(self, score: float) -> float:
    score = float(score)
    if self._value is None:
      self._value = score
      return score
    alpha = self.rise_alpha if score >= self._value else self.fall_alpha
    self._value = self._value + alpha * (score - self._value)
    return float(self._value)

  def reset(self) -> None:
    self._value = None
