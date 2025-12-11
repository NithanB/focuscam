"""Camera capture helpers using OpenCV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, Tuple

import cv2


@dataclass
class CameraConfig:
  index: int = 0
  frame_width: int = 640
  frame_height: int = 480
  fps: int = 30


class CameraStream:
  """Context manager that yields frames from the configured camera."""

  def __init__(self, cfg: CameraConfig) -> None:
    self.cfg = cfg
    self.capture: Optional[cv2.VideoCapture] = None

  def __enter__(self):
    self.capture = cv2.VideoCapture(self.cfg.index)
    if not self.capture.isOpened():
      raise RuntimeError("Failed to open camera.")
    self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.frame_width)
    self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.frame_height)
    self.capture.set(cv2.CAP_PROP_FPS, self.cfg.fps)
    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    if self.capture:
      self.capture.release()
      self.capture = None

  def frames(self) -> Iterator[Tuple[bool, Optional[object]]]:
    if not self.capture:
      raise RuntimeError("CameraStream must be entered before use.")
    while True:
      ok, frame = self.capture.read()
      yield ok, frame
      if not ok:
        break
