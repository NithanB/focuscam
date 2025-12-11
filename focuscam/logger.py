"""CSV logging utilities for FocusCam metrics."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Optional

try:
  from .features import FocusMetrics, metrics_to_dict
except ImportError:
  from features import FocusMetrics, metrics_to_dict


@dataclass
class LoggingConfig:
  enabled: bool = True
  interval_sec: float = 1.0
  file_template: str = "logs/session_{timestamp}.csv"

  @classmethod
  def from_dict(cls, config: Optional[Dict] = None) -> "LoggingConfig":
    if not config:
      return cls()
    return cls(
      enabled=config.get("enabled", True),
      interval_sec=float(config.get("interval_sec", 1.0)),
      file_template=config.get("file", "logs/session_{timestamp}.csv"),
    )


class MetricsLogger:
    """Append aggregated metrics to a CSV file at a fixed cadence."""

    def __init__(self, config: Optional[Dict] = None) -> None:
        cfg = LoggingConfig.from_dict(config)
        self.enabled = cfg.enabled
        self.interval = max(0.1, cfg.interval_sec)
        self.last_logged = 0.0
        self.writer: Optional[csv.DictWriter] = None
        self.file_handle = None
        if not self.enabled:
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        resolved_path = Path(cfg.file_template.format(timestamp=timestamp))
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        self.file_handle = resolved_path.open("w", newline="", encoding="utf-8")
        fieldnames = [
            "timestamp",
            "app_name",
            "window_title",
            "score",
            "raw_score",
            "perclos",
            "perclos_short",
            "blink_rate",
            "blinks",
            "ear_average",
            "ear_smoothed",
            "gaze_std",
            "head_motion",
            "mouth_activity",
            "component_perclos",
            "component_blink_rate",
            "component_gaze",
            "component_head",
            "component_mouth",
        ]
        self.writer = csv.DictWriter(self.file_handle, fieldnames=fieldnames)
        self.writer.writeheader()

    def log(
        self,
        metrics: FocusMetrics,
        score_info: Dict[str, Dict],
        timestamp: Optional[datetime] = None,
        now: Optional[float] = None,
        app_name: Optional[str] = None,
        window_title: Optional[str] = None,
    ) -> None:
        if not self.enabled or not self.writer:
            return
        import time

        current_time = now if now is not None else time.time()
        if current_time - self.last_logged < self.interval:
            return
        self.last_logged = current_time

        ts = timestamp or datetime.fromtimestamp(current_time)
        metrics_dict = metrics_to_dict(metrics)
        details = score_info.get("details", {})
        row = {
            "timestamp": ts.isoformat(),
            "app_name": app_name or "",
            "window_title": window_title or "",
            "score": score_info.get("score", 0.0),
            "raw_score": score_info.get("raw_score", score_info.get("score", 0.0)),
            "perclos": metrics_dict.get("perclos", 0.0),
            "perclos_short": metrics_dict.get("perclos_short", 0.0),
            "blink_rate": metrics_dict.get("blink_rate", 0.0),
            "blinks": metrics_dict.get("blinks", 0.0),
            "ear_average": metrics_dict.get("ear_average", 0.0),
            "ear_smoothed": metrics_dict.get("ear_smoothed", 0.0),
            "gaze_std": metrics_dict.get("gaze_std", 0.0),
            "head_motion": metrics_dict.get("head_motion", 0.0),
            "mouth_activity": metrics_dict.get("mouth_activity", 0.0),
            "component_perclos": details.get("perclos_component", 0.0),
            "component_blink_rate": details.get("blink_rate_component", 0.0),
            "component_gaze": details.get("gaze_component", 0.0),
            "component_head": details.get("head_component", 0.0),
            "component_mouth": details.get("mouth_component", 0.0),
        }
        self.writer.writerow(row)
        self.file_handle.flush()

    def close(self) -> None:
        if self.file_handle:
            self.file_handle.close()
            self.file_handle = None
            self.writer = None
