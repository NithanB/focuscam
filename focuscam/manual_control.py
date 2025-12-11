"""Manual command sender for testing device integration."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Optional

import yaml

from .device_bridge import create_command_sender


def load_config(path: Optional[str]) -> dict:
  if not path:
    from . import get_config_path

    path = get_config_path()
  with open(path, "r", encoding="utf-8") as fh:
    return yaml.safe_load(fh)


def main() -> None:
  parser = argparse.ArgumentParser(description="Manual motor command sender")
  parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
  parser.add_argument(
    "--mode",
    choices=["serial", "ble", "auto"],
    default="auto",
    help="Command transport to use",
  )
  args = parser.parse_args()

  cfg = load_config(args.config)
  serial_cfg = cfg.get("serial")
  ble_cfg = cfg.get("ble")
  if args.mode == "serial":
    serial_cfg = {**(serial_cfg or {}), "enabled": True}
    ble_cfg = {**(ble_cfg or {}), "enabled": False}
  elif args.mode == "ble":
    ble_cfg = {**(ble_cfg or {}), "enabled": True}
    serial_cfg = {**(serial_cfg or {}), "enabled": False}

  sender = create_command_sender(serial_cfg, ble_cfg)
  sender_cls = sender.__class__.__name__
  if sender_cls == "NullCommandSender":
    print("No transport is configured. Check config.yaml (serial/ble settings).", file=sys.stderr)
    return
  if sender_cls == "SerialCommandSender" and hasattr(sender, "config"):
    cfg = sender.config
    print(f"Using SERIAL port {cfg.port} @ {cfg.baudrate} baud", file=sys.stderr)
  elif sender_cls == "BleCommandSender" and hasattr(sender, "config"):
    cfg = sender.config
    print(f"Using BLE device {cfg.address} (char {cfg.characteristic_uuid})", file=sys.stderr)
  else:
    print(f"Using transport: {sender_cls}", file=sys.stderr)
  serial_cfg_dict = serial_cfg if isinstance(serial_cfg, dict) else {}
  fmt = serial_cfg_dict.get("format", "ascii")
  print(f"Enter numbers 1-10 (send format: {fmt}) or 'q' to quit.", file=sys.stderr)
  try:
    while True:
      raw = input("value> ").strip()
      if raw.lower() in {"q", "quit", "exit"}:
        break
      if not raw:
        continue
      try:
        value = float(raw)
      except ValueError:
        print("Please enter a numeric value.", file=sys.stderr)
        continue
      sender.send_focus_score((value - 1) / 9 * 100.0)
      time.sleep(0.1)
  finally:
    sender.shutdown()


if __name__ == "__main__":
  main()
