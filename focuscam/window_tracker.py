"""
Utility to get the active window title on Windows.
"""
from __future__ import annotations
import ctypes
from typing import Optional

def get_active_window_title() -> Optional[str]:
    """Returns the title of the currently active window, or None on failure."""
    try:
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        if not hwnd:
            return None
            
        length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return None
            
        buff = ctypes.create_unicode_buffer(length + 1)
        ctypes.windll.user32.GetWindowTextW(hwnd, buff, length + 1)
        return buff.value
    except Exception:
        return None
