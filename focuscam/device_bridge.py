"""Unified command sender for device control via Serial or BLE."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

LOGGER = logging.getLogger(__name__)

try:
  import serial  # type: ignore
except Exception:  # pragma: no cover
  serial = None  # type: ignore

try:
  from .ble_bridge import BleCommandSender, BleConfig
except ImportError:
  from ble_bridge import BleCommandSender, BleConfig  # type: ignore


class CommandSender:
  def send_focus_score(self, score: float) -> None:
    raise NotImplementedError

  def shutdown(self) -> None:
    raise NotImplementedError


class NullCommandSender(CommandSender):
  def send_focus_score(self, score: float) -> None:  # pragma: no cover - noop
    return

  def shutdown(self) -> None:  # pragma: no cover - noop
    return


@dataclass
class SerialConfig:
  enabled: bool = False
  port: str = ""
  baudrate: int = 115200
  scale_min: int = 1
  scale_max: int = 10
  format: str = "ascii"  # "ascii" or "raw"
  min_step: int = 1
  min_hold_sec: float = 1.5

  @classmethod
  def from_dict(cls, cfg: Optional[dict]) -> "SerialConfig":
    if not cfg:
      return cls()
    return cls(
      enabled=bool(cfg.get("enabled", False)),
      port=str(cfg.get("port", "")),
      baudrate=int(cfg.get("baudrate", 115200)),
      scale_min=int(cfg.get("scale_min", 1)),
      scale_max=int(cfg.get("scale_max", 10)),
      format=str(cfg.get("format", "ascii")).lower(),
      min_step=int(cfg.get("min_step", 1)),
      min_hold_sec=float(cfg.get("min_hold_sec", 1.5)),
    )


class SerialCommandSender(CommandSender):
  """Send scaled focus scores over a USB serial connection."""

  def __init__(self, config: SerialConfig) -> None:
    self.config = config
    self._serial = None
    self._last_sent_value: Optional[int] = None
    self._previous_command_time: float = 0.0

    if not config.enabled:
      LOGGER.info("Serial sending disabled via configuration.")
      return
    if serial is None:
      LOGGER.warning("pyserial is not installed; serial sending disabled.")
      self.config.enabled = False
      return
    if not config.port:
      LOGGER.warning("Serial port not configured; serial sending disabled.")
      self.config.enabled = False
      return

    try:
      self._serial = serial.Serial(config.port, config.baudrate, timeout=1)
      LOGGER.info("Opened serial port %s @ %s baud", config.port, config.baudrate)
    except Exception as exc:  # pragma: no cover
      LOGGER.error("Failed to open serial port %s: %s", config.port, exc)
      self.config.enabled = False

  def send_focus_score(self, score: float) -> None:
    if not self.config.enabled or self._serial is None:
      return
    scaled = self._scale_score(score)
    now = time.time()
    if self._last_sent_value is not None:
      delta = abs(scaled - self._last_sent_value)
      if delta < max(1, self.config.min_step):
        return
      if (now - self._previous_command_time) < self.config.min_hold_sec:
        return
    try:
      payload = self._build_payload(scaled)
      self._serial.write(payload)
      self._serial.flush()
      LOGGER.debug("Sent serial value %s", scaled)
      self._last_sent_value = scaled
      self._previous_command_time = now
    except Exception as exc:  # pragma: no cover
      LOGGER.warning("Failed to send serial value: %s", exc)
      self.shutdown()

  def _scale_score(self, score: float) -> int:
    clamped = max(0.0, min(100.0, score))
    span = max(1, self.config.scale_max - self.config.scale_min)
    scaled = int(round((clamped / 100.0) * span)) + self.config.scale_min
    return max(self.config.scale_min, min(self.config.scale_max, scaled))

  def _build_payload(self, value: int) -> bytes:
    fmt = self.config.format
    if fmt == "raw":
      return bytes([value])
    # default ascii with newline for Serial.parseInt compatibility
    return f"{value}\n".encode("ascii")

  def shutdown(self) -> None:
    if self._serial:
      try:
        self._serial.close()
      except Exception:  # pragma: no cover
        pass
    self._serial = None


def create_command_sender(serial_cfg_dict: Optional[dict], ble_cfg_dict: Optional[dict]) -> CommandSender:
  serial_cfg = SerialConfig.from_dict(serial_cfg_dict)
  if serial_cfg.enabled:
    sender = SerialCommandSender(serial_cfg)
    if sender.config.enabled:
      return sender
  ble_cfg = BleConfig.from_dict(ble_cfg_dict)
  if ble_cfg.enabled:
    return BleCommandSender(ble_cfg)
  return NullCommandSender()
