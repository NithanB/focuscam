"""Interactive EAR calibration utility."""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import yaml

from .capture import CameraConfig, CameraStream
from .features import compute_ear_from_landmarks
from .mediapipe_wrap import face_mesh_detector


CALIBRATION_STEPS = [
  ("eyes_open", 6.0, "目を自然に開け、正面を注視してください。"),
  ("eyes_closed", 4.0, "軽く目を閉じたままキープしてください。"),
]


def load_config(path: Optional[str]) -> tuple[Dict, str]:
  try:
    from . import get_config_path  # type: ignore

    default_path = get_config_path()
  except ImportError:
    default_path = str(Path(__file__).with_name("config.yaml"))

  resolved = path or default_path
  with open(resolved, "r", encoding="utf-8") as fh:
    return yaml.safe_load(fh), resolved


def save_config(cfg: Dict, path: str) -> None:
  with open(path, "w", encoding="utf-8") as fh:
    yaml.safe_dump(cfg, fh, allow_unicode=True, sort_keys=False)


def calibrate(cfg: Dict, source_path: str, output: Optional[str], dry_run: bool = False) -> None:
  camera_cfg = CameraConfig(**cfg["camera"])
  samples: Dict[str, List[float]] = {key: [] for key, *_ in CALIBRATION_STEPS}

  print("FocusCam EAR キャリブレーションを開始します。ESC または Q で中断。", flush=True)

  try:
    with CameraStream(camera_cfg) as stream, face_mesh_detector() as detector:
      start_time = time.time()
      step_index = 0
      phase_start = start_time

      for ok, frame in stream.frames():
        if not ok:
          print("カメラから映像を取得できませんでした。", file=sys.stderr)
          break

        now = time.time()
        elapsed = now - phase_start

        step_key, duration, instruction = CALIBRATION_STEPS[step_index]
        remaining = max(0.0, duration - elapsed)

        results = detector.process(frame)
        status_text = "顔が検出されていません"
        if results.multi_face_landmarks:
          landmarks = results.multi_face_landmarks[0].landmark
          ear = compute_ear_from_landmarks(landmarks)
          samples[step_key].append(ear)
          status_text = f"EAR: {ear:.3f}"

        overlay_calibration(frame, instruction, status_text, remaining, step_index)

        cv2.imshow("FocusCam Calibration", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
          print("ユーザーにより中断されました。")
          break

        if remaining <= 0.0:
          step_index += 1
          if step_index >= len(CALIBRATION_STEPS):
            break
          phase_start = now
  finally:
    cv2.destroyAllWindows()

  if any(not vals for vals in samples.values()):
    print("十分なサンプルが取得できませんでした。再度実行してください。", file=sys.stderr)
    return

  open_med = statistics.median(samples["eyes_open"])
  closed_med = statistics.median(samples["eyes_closed"])
  recommended_threshold = round((open_med + closed_med) / 2.0, 4)

  print("--- キャリブレーション結果 ---")
  print(f"開眼 EAR 中央値: {open_med:.4f}")
  print(f"閉眼 EAR 中央値: {closed_med:.4f}")
  print(f"推奨 EAR 閾値: {recommended_threshold:.4f}")

  if dry_run:
    print("ドライランのため、設定ファイルは更新しません。")
    return

  cfg["ear"]["threshold"] = recommended_threshold
  cfg.setdefault("calibration", {})
  cfg["calibration"]["open_median"] = round(open_med, 4)
  cfg["calibration"]["closed_median"] = round(closed_med, 4)
  cfg["calibration"]["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

  output_path = output or source_path
  save_config(cfg, output_path)
  print(f"設定ファイルを更新しました: {output_path}")


def overlay_calibration(frame, instruction: str, status: str, remaining: float, step_index: int) -> None:
  height, width = frame.shape[:2]
  panel_h = 120
  overlay = frame.copy()
  cv2.rectangle(overlay, (0, height - panel_h), (width, height), (0, 0, 0), thickness=-1)
  alpha = 0.6
  cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

  cv2.putText(
    frame,
    f"STEP {step_index + 1}/{len(CALIBRATION_STEPS)}",
    (20, height - panel_h + 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 255, 255),
    2,
  )
  cv2.putText(
    frame,
    instruction,
    (20, height - panel_h + 65),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (255, 255, 255),
    2,
  )
  cv2.putText(
    frame,
    f"残り時間: {remaining:4.1f} 秒",
    (20, height - panel_h + 100),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 255, 0),
    2,
  )
  cv2.putText(
    frame,
    status,
    (width - 250, height - panel_h + 95),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.6,
    (255, 255, 0),
    2,
  )


def main() -> None:
  parser = argparse.ArgumentParser(description="FocusCam EAR キャリブレーション")
  parser.add_argument("--config", type=str, default=None, help="キャリブレーション対象の YAML パス")
  parser.add_argument("--output", type=str, default=None, help="更新後の設定ファイル出力先")
  parser.add_argument("--dry-run", action="store_true", help="結果のみ表示し設定ファイルを書き換えない")
  args = parser.parse_args()

  cfg, source_path = load_config(args.config)
  calibrate(cfg, source_path, args.output, dry_run=args.dry_run)


if __name__ == "__main__":
  main()
