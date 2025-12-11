"""
Utility to get the active window title and process name on Windows.
"""

from __future__ import annotations
import ctypes
from ctypes import wintypes
from typing import Optional, Tuple

# Try to import psutil for process name lookup
try:
    import psutil

    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False


def _get_process_name_from_hwnd(hwnd: int) -> Optional[str]:
    """Get the process name from a window handle."""
    if not PSUTIL_AVAILABLE:
        return None

    try:
        # Get the process ID from the window handle
        pid = wintypes.DWORD()
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))

        if pid.value:
            process = psutil.Process(pid.value)
            return process.name()
    except Exception:
        pass

    return None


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


def get_active_window_info() -> Tuple[Optional[str], Optional[str]]:
    """
    Returns both the process name and window title of the currently active window.

    Returns:
        Tuple of (app_name, window_title) where:
        - app_name: The process name (e.g., "chrome.exe", "Code.exe")
        - window_title: The window title text

    Both values can be None if detection fails.
    """
    try:
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        if not hwnd:
            return (None, None)

        # Get window title
        length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            window_title = None
        else:
            buff = ctypes.create_unicode_buffer(length + 1)
            ctypes.windll.user32.GetWindowTextW(hwnd, buff, length + 1)
            window_title = buff.value

        # Get process name
        app_name = _get_process_name_from_hwnd(hwnd)

        # Clean up app name (remove .exe extension for nicer display)
        if app_name and app_name.lower().endswith(".exe"):
            app_name = app_name[:-4]

        return (app_name, window_title)
    except Exception:
        return (None, None)
