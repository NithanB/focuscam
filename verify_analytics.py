import pandas as pd
from focuscam.analytics import process_data, compute_app_stats, compute_category_stats

# Mock Data
data = {
    "timestamp": ["2023-01-01 12:00:00", "2023-01-01 12:00:01", "2023-01-01 12:00:02"],
    "app_name": ["Visual Studio Code", "YouTube - Google Chrome", "Visual Studio Code"],
    "score": [80.0, 20.0, 90.0]
}
df = pd.DataFrame(data)

# Run Logic
processed = process_data(df)
print("Processed Data Head:")
print(processed[["Context", "Category", "minutes", "score"]].head())

# Test App Stats
app_stats = compute_app_stats(processed)
print("\nApp Stats:")
print(app_stats)

# Test Category Stats
cat_stats = compute_category_stats(processed)
print("\nCategory Stats:")
print(cat_stats)

# Assertions
vs_code = app_stats[app_stats["Context"] == "VS Code"].iloc[0]
assert vs_code["score_avg"] == 85.0
assert vs_code["Category"] == "Productive"

yt = app_stats[app_stats["Context"] == "YouTube"].iloc[0]
assert yt["score_avg"] == 20.0
assert yt["Category"] == "Distraction"

prod = cat_stats[cat_stats["Category"] == "Productive"].iloc[0]
assert prod["score_avg"] == 85.0

dist = cat_stats[cat_stats["Category"] == "Distraction"].iloc[0]
assert dist["score_avg"] == 20.0

print("\nAnalytics Verification Success!")
