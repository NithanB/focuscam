"""
Analytics utilities for processing FocusCam logs and productivity classification.
Ported and adapted from Welcome/Tracker/dashboard.py.
"""
from __future__ import annotations

import pandas as pd
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional, List

def load_session_data(csv_path: str) -> pd.DataFrame:
    """Load log data from CSV."""
    try:
        df = pd.read_csv(csv_path)
        # Ensure timestamp is datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()
# Database path for blocklist rules (same as Smart Tracker)
TRACKER_DB_PATH = Path(__file__).parent / "tracker_data.db"


def load_custom_blocklist() -> List[str]:
    """Load blocklist rules from the Smart Tracker database."""
    try:
        if not TRACKER_DB_PATH.exists():
            return []
        conn = sqlite3.connect(str(TRACKER_DB_PATH))
        words = [
            row[0].lower() for row in conn.execute("SELECT word FROM blocklist_rules")
        ]
        conn.close()
        return words
    except Exception:
        return []


def process_data(df: pd.DataFrame) -> pd.DataFrame:
    """Process raw log data to add context and categorization."""
    if df.empty:
        return df

    # Load custom blocklist from Smart Tracker
    custom_blocklist = load_custom_blocklist()

    # Calculate duration per row (approximate based on logging interval, usually 1s)
    df["minutes"] = 1.0 / 60.0  # Each row is roughly 1 second sample

    # Create Context column
    df["Context"] = df.apply(_get_real_name, axis=1)

    # Classify Productive vs Distraction (using custom blocklist)
    df["Category"] = df.apply(
        lambda row: _classify_with_blocklist(row, custom_blocklist), axis=1
    )

    return df

def _get_real_name(row):
    """Determine the real application or site name from logs."""
    # Handle missing keys gracefully
    app = str(row.get('app_name', '')).lower()
    window_title = (
        str(row.get("window_title", "")).lower() if "window_title" in row.index else ""
    )

    # Combine app and window title for detection
    combined = f"{app} {window_title}".lower()

    # If app_name is empty (old logs), return Unknown
    if not app or app == 'nan':
        return "Unknown"

    # === DISTRACTION SITES (check first for priority) ===
    if "facebook" in combined or "fb.com" in combined:
        return "Facebook"
    if "instagram" in combined:
        return "Instagram"
    if "twitter" in combined or "x.com" in combined:
        return "Twitter/X"
    if "tiktok" in combined:
        return "TikTok"
    if "netflix" in combined:
        return "Netflix"
    if "twitch" in combined:
        return "Twitch"
    if "reddit" in combined:
        return "Reddit"
    if "hulu" in combined:
        return "Hulu"
    if "prime video" in combined or "primevideo" in combined:
        return "Prime Video"
    if "disney+" in combined or "disneyplus" in combined:
        return "Disney+"

    # === PRODUCTIVE SITES ===
    if "youtube" in combined:
        return "YouTube"
    if "chatgpt" in combined or "openai" in combined:
        return "ChatGPT"
    if "claude" in combined or "anthropic" in combined:
        return "Claude AI"
    if "gemini" in combined:
        return "Gemini AI"
    if "whatsapp" in combined:
        return "WhatsApp Web"
    if "google" in combined and "docs" in combined:
        return "Google Docs"
    if "google" in combined and "sheets" in combined:
        return "Google Sheets"
    if "google" in combined:
        return "Google Search"
    if "gmail" in combined:
        return "Gmail"
    if "github" in combined:
        return "GitHub"
    if "gitlab" in combined:
        return "GitLab"
    if "stackoverflow" in combined:
        return "Stack Overflow"
    if "localhost" in combined or "127.0.0.1" in combined:
        return "Localhost (Dev)"

    # Common Browser Logic (if no specific site detected)
    if any(
        browser in app
        for browser in ["chrome", "edge", "firefox", "opera", "brave", "msedge"]
    ):
        return "Web Browsing"

    # Desktop Apps
    if "code" in app or "visual studio code" in combined:
        return "VS Code"
    if "pycharm" in app:
        return "PyCharm"
    if "intellij" in app:
        return "IntelliJ"
    if "spotify" in app:
        return "Spotify"
    if "discord" in app:
        return "Discord"
    if "slack" in app:
        return "Slack"
    if "teams" in app:
        return "Microsoft Teams"
    if "terminal" in app or "powershell" in app or "cmd" in app:
        return "Terminal"
    if "explorer" in app:
        return "File Explorer"

    # Fallback: Capitalize active window title or app name
    # Using first 25 chars to keep charts clean
    return app[:25].title()

def _classify(context):
    """Classify context as Productive or Distraction."""
    distractions = [
        "YouTube",
        "Netflix",
        "Spotify",
        "WhatsApp Web",
        "Instagram",
        "Twitter/X",
        "Facebook",
        "Discord",
        "TikTok",
        "Hulu",
        "Prime Video",
        "Disney+",
        "Twitch",
        "Reddit",
    ]
    if context in distractions:
        return "Distraction"
    return "Productive"


def _classify_with_blocklist(row, custom_blocklist: List[str]):
    """Classify context using both built-in distractions and custom blocklist rules."""
    context = row.get("Context", "")

    # Check built-in distractions first
    distractions = [
        "YouTube",
        "Netflix",
        "Spotify",
        "WhatsApp Web",
        "Instagram",
        "Twitter/X",
        "Facebook",
        "Discord",
        "TikTok",
        "Hulu",
        "Prime Video",
        "Disney+",
        "Twitch",
        "Reddit",
    ]
    if context in distractions:
        return "Distraction"

    # Check custom blocklist rules against app_name and window_title
    if custom_blocklist:
        app_name = str(row.get("app_name", "")).lower()
        window_title = (
            str(row.get("window_title", "")).lower()
            if "window_title" in row.index
            else ""
        )
        combined = f"{app_name} {window_title} {context}".lower()

        for blocked_word in custom_blocklist:
            if blocked_word in combined:
                return "Distraction"

    return "Productive"


def compute_app_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggegate stats by App (Context).
    Returns DataFrame with columns: [Context, Category, minutes, score_avg]
    """
    if df.empty:
        return pd.DataFrame(columns=["Context", "Category", "minutes", "score_avg"])

    # Group by Context and Category (Category is 1:1 with Context usually, but safer to group by both)
    # We take sum of minutes, and mean of score (weighted by time implicitly if rows are uniform duration)
    # Since rows are ~1s, simple mean of 'score' column is fine for "Average Focus during usage".
    
    # Check if score exists
    if "score" not in df.columns:
        df["score"] = 0.0

    stats = df.groupby(["Context", "Category"]).agg(
        minutes=("minutes", "sum"),
        score_avg=("score", "mean")
    ).reset_index()
    
    return stats.sort_values("minutes", ascending=False)

def compute_category_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate stats by Category (Productive vs Distraction).
    Returns DataFrame with columns: [Category, minutes, score_avg]
    """
    if df.empty:
        return pd.DataFrame(columns=["Category", "minutes", "score_avg"])

    if "score" not in df.columns:
        df["score"] = 0.0

    stats = df.groupby("Category").agg(
        minutes=("minutes", "sum"),
        score_avg=("score", "mean")
    ).reset_index()
    
    return stats


def calculate_temporal_metrics(df: pd.DataFrame) -> dict:
    """
    Calculate temporal productivity metrics.
    Ported from Welcome/Tracker/dashboard.py.
    """
    metrics = {}
    
    if df.empty or 'timestamp' not in df.columns:
        return {
            'time_of_day_scores': {},
            'day_of_week_scores': {},
            'period_scores': {},
            'golden_period': 'N/A',
            'golden_period_score': 0,
            'avg_productive_session': 0,
            'longest_productive_session': 0
        }
    
    # Ensure datetime columns exist
    df = df.copy()
    df['datetime'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.day_name()
    
    # Time of day classification
    def get_time_of_day(hour):
        if 6 <= hour < 12:
            return 'Morning'
        elif 12 <= hour < 18:
            return 'Afternoon'
        elif 18 <= hour < 24:
            return 'Evening'
        else:
            return 'Night'
    
    df['time_of_day'] = df['hour'].apply(get_time_of_day)
    
    # Period classification (3-hour blocks)
    def get_period(hour):
        if 6 <= hour < 9:
            return 'Early Morning (6-9h)'
        elif 9 <= hour < 12:
            return 'Morning (9-12h)'
        elif 12 <= hour < 15:
            return 'Early Afternoon (12-15h)'
        elif 15 <= hour < 18:
            return 'Late Afternoon (15-18h)'
        elif 18 <= hour < 21:
            return 'Evening (18-21h)'
        elif 21 <= hour < 24:
            return 'Night (21-24h)'
        else:
            return 'Late Night (0-6h)'
    
    df['period'] = df['hour'].apply(get_period)
    
    # Calculate productivity scores by time of day
    time_productivity = df.groupby(['time_of_day', 'Category'])['minutes'].sum().reset_index()
    time_totals = df.groupby('time_of_day')['minutes'].sum()
    
    time_scores = {}
    for time_period in time_productivity['time_of_day'].unique():
        total = time_totals.get(time_period, 0)
        if total > 0:
            prod = time_productivity[(time_productivity['time_of_day'] == time_period) &
                                     (time_productivity['Category'] == 'Productive')]['minutes'].sum()
            time_scores[time_period] = (prod / total) * 100
        else:
            time_scores[time_period] = 0
    
    metrics['time_of_day_scores'] = time_scores
    
    # Calculate productivity by day of week
    day_productivity = df.groupby(['day_of_week', 'Category'])['minutes'].sum().reset_index()
    day_totals = df.groupby('day_of_week')['minutes'].sum()
    
    day_scores = {}
    for day in day_productivity['day_of_week'].unique():
        total = day_totals.get(day, 0)
        if total > 0:
            prod = day_productivity[(day_productivity['day_of_week'] == day) &
                                    (day_productivity['Category'] == 'Productive')]['minutes'].sum()
            day_scores[day] = (prod / total) * 100
        else:
            day_scores[day] = 0
    
    metrics['day_of_week_scores'] = day_scores
    
    # Calculate productivity by period (golden hours)
    period_productivity = df.groupby(['period', 'Category'])['minutes'].sum().reset_index()
    period_totals = df.groupby('period')['minutes'].sum()
    
    period_scores = {}
    for period in period_productivity['period'].unique():
        total = period_totals.get(period, 0)
        if total > 0:
            prod = period_productivity[(period_productivity['period'] == period) &
                                       (period_productivity['Category'] == 'Productive')]['minutes'].sum()
            period_scores[period] = (prod / total) * 100
        else:
            period_scores[period] = 0
    
    metrics['period_scores'] = period_scores
    
    # Find golden period
    if period_scores:
        metrics['golden_period'] = max(period_scores, key=period_scores.get)
        metrics['golden_period_score'] = period_scores[metrics['golden_period']]
    else:
        metrics['golden_period'] = 'N/A'
        metrics['golden_period_score'] = 0
    
    # Calculate session statistics
    df_sorted = df.sort_values('datetime')
    sessions = []
    current_session = {'start': None, 'end': None, 'category': None, 'duration': 0}
    
    for idx, row in df_sorted.iterrows():
        if current_session['start'] is None:
            current_session = {
                'start': row['datetime'],
                'end': row['datetime'],
                'category': row['Category'],
                'duration': row['minutes']
            }
        elif row['Category'] == current_session['category']:
            time_gap = (row['datetime'] - current_session['end']).total_seconds() / 60
            if time_gap <= 5:
                current_session['end'] = row['datetime']
                current_session['duration'] += row['minutes']
            else:
                sessions.append(current_session.copy())
                current_session = {
                    'start': row['datetime'],
                    'end': row['datetime'],
                    'category': row['Category'],
                    'duration': row['minutes']
                }
        else:
            sessions.append(current_session.copy())
            current_session = {
                'start': row['datetime'],
                'end': row['datetime'],
                'category': row['Category'],
                'duration': row['minutes']
            }
    
    if current_session['start'] is not None:
        sessions.append(current_session)
    
    productive_sessions = [s for s in sessions if s['category'] == 'Productive']
    if productive_sessions:
        metrics['avg_productive_session'] = sum(s['duration'] for s in productive_sessions) / len(productive_sessions)
        metrics['longest_productive_session'] = max(s['duration'] for s in productive_sessions)
    else:
        metrics['avg_productive_session'] = 0
        metrics['longest_productive_session'] = 0
    
    return metrics


def calculate_focus_metrics(df: pd.DataFrame) -> dict:
    """
    Calculate focus-related metrics including deep work and context switches.
    Ported from Welcome/Tracker/dashboard.py.
    """
    metrics = {}
    
    if df.empty or 'timestamp' not in df.columns:
        return {
            'deep_work_sessions': [],
            'deep_work_count': 0,
            'total_deep_work_time': 0,
            'context_switches_per_hour': 0,
            'total_context_switches': 0,
            'longest_focus_streak': 0,
            'overall_avg_session': 0
        }
    
    df = df.copy()
    df['datetime'] = pd.to_datetime(df['timestamp'])
    df_sorted = df.sort_values('datetime')
    
    # Deep Work Score (sessions > 25 min without context switch)
    deep_work_sessions = []
    current_context = None
    current_start = None
    current_duration = 0
    
    for idx, row in df_sorted.iterrows():
        if current_context is None or row['Context'] != current_context:
            if current_duration >= 25 and current_context is not None:
                deep_work_sessions.append({
                    'context': current_context,
                    'duration': current_duration,
                    'start': current_start
                })
            current_context = row['Context']
            current_start = row['datetime']
            current_duration = row['minutes']
        else:
            time_gap = (row['datetime'] - current_start).total_seconds() / 60
            if time_gap <= current_duration + 5:
                current_duration += row['minutes']
            else:
                if current_duration >= 25:
                    deep_work_sessions.append({
                        'context': current_context,
                        'duration': current_duration,
                        'start': current_start
                    })
                current_start = row['datetime']
                current_duration = row['minutes']
    
    if current_duration >= 25 and current_context is not None:
        deep_work_sessions.append({
            'context': current_context,
            'duration': current_duration,
            'start': current_start
        })
    
    metrics['deep_work_sessions'] = deep_work_sessions
    metrics['deep_work_count'] = len(deep_work_sessions)
    metrics['total_deep_work_time'] = sum(s['duration'] for s in deep_work_sessions)
    
    # Context Switches per hour
    df_sorted['context_change'] = df_sorted['Context'] != df_sorted['Context'].shift(1)
    total_switches = df_sorted['context_change'].sum()
    
    if not df_sorted.empty:
        time_span_hours = (df_sorted['datetime'].max() - df_sorted['datetime'].min()).total_seconds() / 3600
        if time_span_hours > 0:
            metrics['context_switches_per_hour'] = total_switches / time_span_hours
        else:
            metrics['context_switches_per_hour'] = 0
    else:
        metrics['context_switches_per_hour'] = 0
    
    metrics['total_context_switches'] = int(total_switches)
    
    # Longest Focus Streak (productive apps only)
    productive_df = df_sorted[df_sorted['Category'] == 'Productive'].copy()
    
    if not productive_df.empty:
        longest_streak = 0
        current_streak = 0
        last_time = None
        
        for idx, row in productive_df.iterrows():
            if last_time is None:
                current_streak = row['minutes']
            else:
                time_gap = (row['datetime'] - last_time).total_seconds() / 60
                if time_gap <= 5:
                    current_streak += row['minutes']
                else:
                    longest_streak = max(longest_streak, current_streak)
                    current_streak = row['minutes']
            last_time = row['datetime']
        
        longest_streak = max(longest_streak, current_streak)
        metrics['longest_focus_streak'] = longest_streak
    else:
        metrics['longest_focus_streak'] = 0
    
    # Overall average session duration
    metrics['overall_avg_session'] = df['minutes'].mean() if not df.empty else 0
    
    return metrics
