"""Runtime EAR calibration utilities."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class CalibrationResult:
  open_median: float
  closed_median: float

  @property
  def threshold(self) -> float:
    return (self.open_median + self.closed_median) / 2.0


class EarCalibrationSession:
  """Gather open/closed-eye EAR samples and compute a threshold."""

  def __init__(self, fps: float = 30.0) -> None:
    self.fps = max(1.0, fps)
    self.samples_open: List[float] = []
    self.samples_closed: List[float] = []
    self._mode: Optional[str] = None
    self._target_frames: int = 0
    self._frames_remaining: int = 0
    self._buffer: List[float] = []

  def start(self, mode: str, seconds: float) -> None:
    if mode not in {"open", "closed"}:
      raise ValueError("mode must be 'open' or 'closed'")
    frames = max(1, int(self.fps * max(0.5, seconds)))
    self._mode = mode
    self._target_frames = frames
    self._frames_remaining = frames
    self._buffer = []

  def is_running(self) -> bool:
    return self._mode is not None and self._frames_remaining > 0

  def remaining_ratio(self) -> float:
    if not self.is_running():
      return 0.0
    return self._frames_remaining / float(self._target_frames)

  def update(self, ear_value: float) -> None:
    if not self.is_running():
      return
    self._buffer.append(float(ear_value))
    self._frames_remaining -= 1
    if self._frames_remaining <= 0:
      if self._mode == "open":
        self.samples_open.extend(self._buffer)
      else:
        self.samples_closed.extend(self._buffer)
      self._mode = None
      self._target_frames = 0
      self._buffer = []

  def has_open(self) -> bool:
    return len(self.samples_open) > 0

  def has_closed(self) -> bool:
    return len(self.samples_closed) > 0

  def reset(self) -> None:
    self.samples_open.clear()
    self.samples_closed.clear()
    self._mode = None
    self._target_frames = 0
    self._frames_remaining = 0
    self._buffer = []

  def summary(self) -> Optional[CalibrationResult]:
    if not (self.samples_open and self.samples_closed):
      return None
    open_median = statistics.median(self.samples_open)
    closed_median = statistics.median(self.samples_closed)
    return CalibrationResult(open_median=open_median, closed_median=closed_median)

  def to_dict(self) -> Optional[Dict[str, float]]:
    summary = self.summary()
    if not summary:
      return None
    return {
      "open_median": round(summary.open_median, 4),
      "closed_median": round(summary.closed_median, 4),
      "threshold": round(summary.threshold, 4),
    }
