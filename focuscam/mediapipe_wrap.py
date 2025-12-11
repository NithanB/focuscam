"""Wrapper utilities around MediaPipe Face Mesh for FocusCam."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Generator, Optional

import cv2

try:
  import mediapipe as mp
except ImportError:
  mp = None  # type: ignore


class FaceMeshDetector:
  """Manage MediaPipe FaceMesh lifecycle."""

  def __init__(self, max_faces: int = 1) -> None:
    if mp is None:
      raise RuntimeError(
        "MediaPipe is not installed. This is likely because your Python version (3.13) "
        "is not yet supported by MediaPipe. Please use Python 3.10 or 3.11."
      )
    self._config = dict(
      static_image_mode=False,
      max_num_faces=max_faces,
      refine_landmarks=True,
      min_detection_confidence=0.5,
      min_tracking_confidence=0.5,
    )
    self._mesh: Optional[mp.solutions.face_mesh.FaceMesh] = None

  def __enter__(self):
    self._mesh = mp.solutions.face_mesh.FaceMesh(**self._config)
    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    if self._mesh:
      self._mesh.close()
      self._mesh = None

  def process(self, frame_bgr):
    if not self._mesh:
      raise RuntimeError("FaceMeshDetector must be used as a context manager.")
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return self._mesh.process(frame_rgb)


@contextmanager
def face_mesh_detector(max_faces: int = 1) -> Generator[FaceMeshDetector, None, None]:
  """Convenience context manager around FaceMeshDetector."""
  detector = FaceMeshDetector(max_faces=max_faces)
  try:
    detector.__enter__()
    yield detector
  finally:
    detector.__exit__(None, None, None)
