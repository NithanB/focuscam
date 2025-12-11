import time
try:
    from focuscam.window_tracker import get_active_window_title
except ImportError:
    # Handle running from root
    import sys
    sys.path.append('.')
    from focuscam.window_tracker import get_active_window_title

print("Tracking active window for 10 seconds. Switch windows now!")
for i in range(10):
    title = get_active_window_title()
    print(f"[{i+1}/10] Active Window: {title}")
    time.sleep(1)
print("Done.")
