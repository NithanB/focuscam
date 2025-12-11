"""Minimal runnable prototype using OpenCV window."""

from __future__ import annotations

import argparse
import time
from typing import Optional

import cv2
import numpy as np
import yaml

from .capture import CameraConfig, CameraStream
from .device_bridge import create_command_sender
from .features import FeatureAggregator, compute_frame_observation
from .logger import MetricsLogger
from .mediapipe_wrap import face_mesh_detector
from .scoring import ScoreSmoother, compute_focus_score


def load_config(path: Optional[str]) -> dict:
  if not path:
    from . import get_config_path

    path = get_config_path()
  with open(path, "r", encoding="utf-8") as fh:
    return yaml.safe_load(fh)


def main() -> None:
  parser = argparse.ArgumentParser(description="FocusCam MVP (OpenCV GUI)")
  parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
  args = parser.parse_args()

  config = load_config(args.config)
  camera_cfg = CameraConfig(**config["camera"])

  window_frames = int(config["window"]["seconds"] * config["window"]["target_fps"])
  short_frames = int(config["window"].get("short_seconds", 12) * config["window"]["target_fps"])
  feature_agg = FeatureAggregator(
    window_frames=window_frames,
    ear_threshold=config["ear"]["threshold"],
    min_blink_interval_ms=config["ear"]["min_blink_interval_ms"],
    target_fps=config["window"]["target_fps"],
    ear_smoothing_alpha=config.get("smoothing", {}).get("ear_alpha", 0.2),
    short_window_frames=short_frames,
  )

  weights = config.get("scoring", {}).get("weights", {})
  score_tuning = config.get("scoring", {})
  smoothing_cfg = score_tuning.get("smoothing", {})
  score_smoother = ScoreSmoother(
    rise_alpha=smoothing_cfg.get("rise_alpha", 0.3),
    fall_alpha=smoothing_cfg.get("fall_alpha", 0.1),
  )
  metrics_logger = MetricsLogger(config.get("logging", {}))
  command_sender = create_command_sender(config.get("serial"), config.get("ble"))

  with CameraStream(camera_cfg) as stream, face_mesh_detector() as detector:
    frame_time = time.time()
    for ok, frame in stream.frames():
      if not ok:
        break

      results = detector.process(frame)
      debug_text = "No face detected"
      if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        obs = compute_frame_observation(landmarks)
        metrics = feature_agg.update(obs)
        score_info = compute_focus_score(metrics, weights, tuning=score_tuning)
        focus_score = score_smoother.update(score_info["raw_score"])
        score_info["score"] = focus_score
        metrics_logger.log(metrics, score_info)
        command_sender.send_focus_score(focus_score)

        debug_text = (
          f"Focus:{int(focus_score):3d}  EAR:{obs.ear:.3f} "
          f"PERCLOS:{metrics.perclos:.2f}  GazeSTD:{metrics.gaze_std:.3f}"
        )

        draw_focus_overlay(frame, focus_score, metrics, score_info["details"])
      draw_fps(frame, frame_time)
      frame_time = time.time()
      cv2.putText(
        frame,
        debug_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
      )

      cv2.imshow("FocusCam MVP", frame)
      key = cv2.waitKey(1) & 0xFF
      if key == 27 or key == ord("q"):
        break

  cv2.destroyAllWindows()
  metrics_logger.close()
  command_sender.shutdown()


def draw_focus_overlay(frame: np.ndarray, score: float, metrics, details) -> None:
  """Render a simple HUD with score."""
  bar_width = 30
  bar_height = 200
  origin = (20, 80)
  cv2.rectangle(
    frame,
    origin,
    (origin[0] + bar_width, origin[1] + bar_height),
    (255, 255, 255),
    2,
  )
  filled_height = int(bar_height * (score / 100.0))
  cv2.rectangle(
    frame,
    (origin[0], origin[1] + bar_height - filled_height),
    (origin[0] + bar_width, origin[1] + bar_height),
    (0, 200, 255),
    thickness=-1,
  )
  cv2.putText(
    frame,
    f"{int(score):3d}",
    (origin[0] - 5, origin[1] + bar_height + 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.2,
    (0, 200, 255),
    3,
  )
  cv2.putText(
    frame,
    f"Blinks/min: {metrics.blink_rate:.1f}",
    (origin[0] + 60, origin[1] + 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.6,
    (255, 255, 255),
    2,
  )
  cv2.putText(
    frame,
    f"PERCLOS: {metrics.perclos:.2f}",
    (origin[0] + 60, origin[1] + 70),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.6,
    (0, 255, 0),
    2,
  )
  cv2.putText(
    frame,
    f"Short PERCLOS: {metrics.perclos_short:.2f}",
    (origin[0] + 60, origin[1] + 90),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.5,
    (180, 255, 180),
    2,
  )
  cv2.putText(
    frame,
    f"Gaze std: {metrics.gaze_std:.3f}",
    (origin[0] + 60, origin[1] + 120),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.6,
    (0, 200, 255),
    2,
  )
  cv2.putText(
    frame,
    f"Mouth: {metrics.mouth_activity:.3f}",
    (origin[0] + 60, origin[1] + 150),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.6,
    (255, 200, 0),
    2,
  )


def draw_fps(frame: np.ndarray, prev_time: float) -> None:
  fps = 1.0 / max(1e-5, time.time() - prev_time)
  cv2.putText(
    frame,
    f"FPS: {fps:5.1f}",
    (frame.shape[1] - 150, 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (255, 255, 0),
    2,
  )


if __name__ == "__main__":
  main()
