"""BLE command sender for communicating focus levels to ESP32."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from threading import Thread
from typing import Optional

try:
  from bleak import BleakClient  # type: ignore
except Exception:  # pragma: no cover
  BleakClient = None  # type: ignore


LOGGER = logging.getLogger(__name__)


@dataclass
class BleConfig:
  enabled: bool = False
  address: str = ""
  characteristic_uuid: str = ""
  send_interval_sec: float = 1.0
  scale_min: int = 1
  scale_max: int = 10

  @classmethod
  def from_dict(cls, cfg: Optional[dict]) -> "BleConfig":
    if not cfg:
      return cls()
    return cls(
      enabled=bool(cfg.get("enabled", False)),
      address=str(cfg.get("address", "")),
      characteristic_uuid=str(cfg.get("characteristic_uuid", "")),
      send_interval_sec=float(cfg.get("send_interval_sec", 1.0)),
      scale_min=int(cfg.get("scale_min", 1)),
      scale_max=int(cfg.get("scale_max", 10)),
    )


class BleCommandSender:
  """Send scaled focus scores to BLE device over a background event loop."""

  def __init__(self, config: BleConfig) -> None:
    self.config = config
    self._client: Optional["BleakClient"] = None
    self._loop: Optional[asyncio.AbstractEventLoop] = None
    self._thread: Optional[Thread] = None
    self._last_sent_value: Optional[int] = None
    self._last_sent_time: float = 0.0

    if not config.enabled:
      LOGGER.info("BLE sending disabled via configuration.")
      return
    if BleakClient is None:
      LOGGER.warning("bleak is not installed; BLE sending disabled.")
      self.config.enabled = False
      return
    if not config.address or not config.characteristic_uuid:
      LOGGER.warning("BLE address or characteristic UUID not configured; disabling BLE sender.")
      self.config.enabled = False
      return

    self._loop = asyncio.new_event_loop()
    self._thread = Thread(target=self._run_loop, name="BleCommandLoop", daemon=True)
    self._thread.start()

  def _run_loop(self) -> None:
    assert self._loop is not None
    asyncio.set_event_loop(self._loop)
    self._loop.run_forever()

  def shutdown(self) -> None:
    if not self.config.enabled:
      return
    if self._loop and self._loop.is_running():
      if self._client and self._client.is_connected:
        future = asyncio.run_coroutine_threadsafe(self._disconnect(), self._loop)
        try:
          future.result(timeout=2.0)
        except Exception as exc:  # pragma: no cover
          LOGGER.debug("BLE disconnect during shutdown raised: %s", exc)
      self._loop.call_soon_threadsafe(self._loop.stop)
    if self._thread:
      self._thread.join(timeout=1.0)

  def send_focus_score(self, score: float) -> None:
    """Scale 0-100 score to [scale_min, scale_max] and send if changed."""
    if not self.config.enabled or self._loop is None:
      return
    scaled = self._scale_score(score)
    now = time.time()
    if (
      self._last_sent_value == scaled
      and (now - self._last_sent_time) < self.config.send_interval_sec
    ):
      return
    self._last_sent_value = scaled
    self._last_sent_time = now
    future = asyncio.run_coroutine_threadsafe(self._send_value(scaled), self._loop)
    future.add_done_callback(self._log_future_error)

  def _scale_score(self, score: float) -> int:
    clamped = max(0.0, min(100.0, score))
    span = max(1, self.config.scale_max - self.config.scale_min)
    scaled = int(round((clamped / 100.0) * span)) + self.config.scale_min
    return max(self.config.scale_min, min(self.config.scale_max, scaled))

  async def _send_value(self, value: int) -> None:
    assert self._loop is not None
    try:
      client = await self._ensure_client()
      payload = value.to_bytes(1, byteorder="little", signed=False)
      await client.write_gatt_char(self.config.characteristic_uuid, payload, response=False)
      LOGGER.debug("Sent BLE value %s to %s", value, self.config.characteristic_uuid)
    except Exception as exc:  # pragma: no cover
      LOGGER.warning("Failed to send BLE value: %s", exc)
      await self._disconnect()

  async def _ensure_client(self) -> "BleakClient":
    assert BleakClient is not None
    if self._client and self._client.is_connected:
      return self._client
    self._client = BleakClient(self.config.address)
    await self._client.connect()
    LOGGER.info("Connected to BLE device %s", self.config.address)
    return self._client

  async def _disconnect(self) -> None:
    if self._client and self._client.is_connected:
      try:
        await self._client.disconnect()
      finally:
        LOGGER.info("Disconnected BLE device %s", self.config.address)
    self._client = None

  @staticmethod
  def _log_future_error(future: "asyncio.Future[None]") -> None:
    if future.cancelled():
      return
    exc = future.exception()
    if exc:
      LOGGER.warning("BLE send task failed: %s", exc)
