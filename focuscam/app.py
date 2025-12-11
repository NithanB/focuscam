"""Streamlit application for FocusCam MVP."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, Optional

import av
import pandas as pd
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, WebRtcMode, webrtc_streamer
import yaml

try:
  from .calibrator import EarCalibrationSession
  from .device_bridge import create_command_sender
  from .features import FeatureAggregator, compute_frame_observation, metrics_to_dict
  from .logger import MetricsLogger
  from .mediapipe_wrap import FaceMeshDetector
  from .scoring import ScoreSmoother, compute_focus_score
  from .window_tracker import get_active_window_title
except ImportError:
  # Allow running via `streamlit run focuscam/app.py`
  from calibrator import EarCalibrationSession  # type: ignore
  from device_bridge import create_command_sender  # type: ignore
  from features import FeatureAggregator, compute_frame_observation, metrics_to_dict  # type: ignore
  from logger import MetricsLogger  # type: ignore
  from mediapipe_wrap import FaceMeshDetector  # type: ignore
  from scoring import ScoreSmoother, compute_focus_score  # type: ignore
  from window_tracker import get_active_window_title  # type: ignore

try:
  from streamlit_autorefresh import st_autorefresh
except Exception:
  def st_autorefresh(interval: int = 1000, key: str = "autorefresh"):
    state_key = f"_focuscam_autorefresh_{key}"
    now = time.time()
    last = st.session_state.get(state_key, 0.0)
    if now - last >= interval / 1000.0:
      st.session_state[state_key] = now
      st.experimental_rerun()

RTC_CONFIG = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})


@dataclass
class AppConfig:
  window_seconds: int
  window_short_seconds: int
  target_fps: float
  ear_threshold: float
  min_blink_interval_ms: int
  ear_smoothing_alpha: float
  scoring_weights: Dict[str, float]
  logging_config: Dict[str, object]
  ble_config: Dict[str, object]
  serial_config: Dict[str, object]
  scoring_tuning: Dict[str, object]


def load_config(path: Optional[str]) -> AppConfig:
  try:
    from . import get_config_path  # type: ignore
    config_path = get_config_path()
  except ImportError:
    from pathlib import Path

    config_path = str(Path(__file__).with_name("config.yaml"))

  with open(path or config_path, "r", encoding="utf-8") as fh:
    cfg = yaml.safe_load(fh)
  return AppConfig(
    window_seconds=cfg["window"]["seconds"],
    window_short_seconds=cfg["window"].get("short_seconds", 12),
    target_fps=cfg["window"]["target_fps"],
    ear_threshold=cfg["ear"]["threshold"],
    min_blink_interval_ms=cfg["ear"]["min_blink_interval_ms"],
    ear_smoothing_alpha=cfg.get("smoothing", {}).get("ear_alpha", 0.2),
    scoring_weights=cfg["scoring"]["weights"],
    logging_config=cfg.get("logging", {}),
    ble_config=cfg.get("ble", {}),
    serial_config=cfg.get("serial", {}),
    scoring_tuning=cfg.get("scoring", {}),
  )


class FocusVideoProcessor(VideoProcessorBase):
  def __init__(self, app_config: AppConfig):
    self.app_config = app_config
    self.mesh = FaceMeshDetector()
    self.mesh.__enter__()
    window_frames = int(app_config.window_seconds * app_config.target_fps)
    short_frames = int(app_config.window_short_seconds * app_config.target_fps)
    self.features = FeatureAggregator(
      window_frames=window_frames,
      ear_threshold=app_config.ear_threshold,
      min_blink_interval_ms=app_config.min_blink_interval_ms,
      target_fps=app_config.target_fps,
      ear_smoothing_alpha=app_config.ear_smoothing_alpha,
      short_window_frames=short_frames,
    )
    self.weights = app_config.scoring_weights
    smoothing_cfg = app_config.scoring_tuning.get("smoothing", {})
    self.smoother = ScoreSmoother(
      rise_alpha=smoothing_cfg.get("rise_alpha", 0.3),
      fall_alpha=smoothing_cfg.get("fall_alpha", 0.1),
    )
    self.features.set_ear_threshold(app_config.ear_threshold)
    self.current_threshold = app_config.ear_threshold
    self.calibration = EarCalibrationSession(app_config.target_fps)
    self.calibration_summary = None
    self.latest_metrics = {}
    self.latest_score = 0.0
    self.logger = MetricsLogger(app_config.logging_config)
    self.command_sender = create_command_sender(app_config.serial_config, app_config.ble_config)

  def destroy(self):
    if self.mesh:
      self.mesh.__exit__(None, None, None)
      self.mesh = None
    if hasattr(self, "logger") and self.logger:
      self.logger.close()
    if hasattr(self, "command_sender") and self.command_sender:
      self.command_sender.shutdown()
    if hasattr(self, "smoother") and self.smoother:
      self.smoother.reset()

  def __del__(self):
    self.destroy()

  def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
    img = frame.to_ndarray(format="bgr24")
    results = self.mesh.process(img)
    if results.multi_face_landmarks:
      landmarks = results.multi_face_landmarks[0].landmark
      obs = compute_frame_observation(landmarks)
      was_running = self.calibration.is_running()
      self.calibration.update(obs.ear)
      if was_running and not self.calibration.is_running():
        self.calibration_summary = self.calibration.summary()
      metrics = self.features.update(obs)
      self.latest_metrics = metrics_to_dict(metrics)
      score_info = compute_focus_score(metrics, self.weights, tuning=self.app_config.scoring_tuning)
      smoothed = self.smoother.update(score_info["raw_score"])
      score_info["score"] = smoothed
      self.latest_score = smoothed
      
      # Capture active window
      app_name = get_active_window_title()
      score_info["app_name"] = app_name  # Store for overlay
      
      self._draw_overlay(img, score_info)
      self.logger.log(metrics, score_info, app_name=app_name)
      self.command_sender.send_focus_score(self.latest_score)
    else:
      self.latest_metrics = {}
      self.latest_score = 0.0
    return av.VideoFrame.from_ndarray(img, format="bgr24")

  def apply_calibration(self) -> Optional[float]:
    summary = self.calibration.summary()
    if not summary:
      return None
    threshold = summary.threshold
    self.features.set_ear_threshold(threshold)
    self.current_threshold = threshold
    self.calibration_summary = summary
    return threshold

  def _draw_overlay(self, frame, score_info):
    import cv2

    score = score_info["score"]
    cv2.rectangle(frame, (10, 10), (320, 260), (0, 0, 0), thickness=-1)
    cv2.putText(
      frame,
      f"Focus: {int(score):3d}",
      (20, 50),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.8,
      (0, 255, 0),
      2,
    )
    cv2.putText(
      frame,
      f"PERCLOS: {score_info['details']['perclos']:.2f}",
      (20, 80),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.6,
      (255, 255, 255),
      1,
    )
    cv2.putText(
      frame,
      f"Short PERCLOS: {score_info['details']['perclos_short']:.2f}",
      (20, 95),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.5,
      (180, 255, 180),
      1,
    )
    cv2.putText(
      frame,
      f"Blinks/min: {score_info['details']['blink_rate']:.1f}",
      (20, 125),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.6,
      (255, 255, 255),
      1,
    )
    cv2.putText(
      frame,
      f"Gaze std: {score_info['details']['gaze_std']:.3f}",
      (20, 155),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.6,
      (0, 255, 255),
      1,
    )
    cv2.putText(
      frame,
      f"Mouth: {score_info['details']['mouth_activity']:.3f}",
      (20, 185),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.6,
      (0, 200, 255),
      1,
    )
    cv2.putText(
      frame,
      f"Head std: {score_info['details']['head_motion']:.3f}",
      (20, 215),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.6,
      (0, 200, 255),
      1,
    )
    cv2.putText(
      frame,
      f"App: {score_info.get('app_name', 'Unknown')[:30]}",
      (20, 245),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.5,
      (200, 200, 200),
      1,
    )


def main() -> None:
  st.set_page_config(page_title="FocusCam Dashboard", layout="wide")
  st.title("FocusCam: リアルタイム集中度メータ（MVP）")
  st.write(
    "ブラウザのカメラアクセスを許可すると、MediaPipe を使って集中度指標を計算します。"
    "データはローカルでのみ処理され、映像は保存されません。"
  )

  cfg = load_config(None)
  processor_state = webrtc_streamer(
    key="focuscam",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration=RTC_CONFIG,
    media_stream_constraints={"video": True, "audio": False},
    video_processor_factory=lambda: FocusVideoProcessor(cfg),
  )

  placeholder = st.empty()
  with st.sidebar:
    st.header("現在のメトリクス")
    metrics_placeholder = st.empty()
    st.header("Tips")
    st.markdown(
      "- カメラの明るさを確保してください。\n"
      "- メガネの反射が強い場合は角度を調整してください。\n"
      "- `/focuscam/calibrate.py` を実行すると EAR しきい値を個人に合わせて推定できます。"
    )

  if st_autorefresh:
    st_autorefresh(interval=750, key="focuscam-refresh")

  if processor_state.video_processor:
    metrics = processor_state.video_processor.latest_metrics
    score = processor_state.video_processor.latest_score
    placeholder.metric("集中度スコア", f"{int(score)} / 100")
    if metrics:
      metrics_placeholder.json(metrics)
    else:
      metrics_placeholder.info("顔が検出されていません。カメラ正面に位置してください。")

    with st.sidebar.expander("キャリブレーション", expanded=False):
      vp = processor_state.video_processor
      cal = vp.calibration
      st.write(f"現在の EAR しきい値: {vp.current_threshold:.3f}")
      if cal.is_running():
        progress = 1.0 - cal.remaining_ratio()
        st.progress(progress)
        st.info("サンプル収集中...")
      col_a, col_b = st.columns(2)
      if col_a.button("開眼 5秒", disabled=cal.is_running()):
        cal.start("open", 5.0)
      if col_b.button("閉眼 4秒", disabled=cal.is_running() or not cal.has_open()):
        cal.start("closed", 4.0)
      summary = cal.summary()
      if summary:
        st.write(f"開眼中央値: {summary.open_median:.3f}")
        st.write(f"閉眼中央値: {summary.closed_median:.3f}")
        st.write(f"推奨しきい値: {summary.threshold:.3f}")
        if st.button("推奨値を適用"):
          vp.apply_calibration()
          st.success("EARしきい値を適用しました。")
      if st.button("サンプルをリセット", disabled=not (cal.samples_open or cal.samples_closed)):
        cal.reset()
        st.info("キャリブレーションサンプルをリセットしました。")

    # --- Analytics Dashboard Integration ---
    try:
        import plotly.express as px
        import plotly.graph_objects as go
        try:
            from .analytics import (load_session_data, process_data, compute_app_stats, 
                                    compute_category_stats, calculate_temporal_metrics, 
                                    calculate_focus_metrics)
        except ImportError:
            from analytics import (load_session_data, process_data, compute_app_stats,
                                   compute_category_stats, calculate_temporal_metrics,
                                   calculate_focus_metrics)
        
        from pathlib import Path
        log_dir = Path("logs")
        if log_dir.exists():
            log_files = sorted(list(log_dir.glob("session_*.csv")))
            if log_files:
                latest_log = log_files[-1]
                
                with st.expander("📊 Productivity Analytics", expanded=True):
                    df_raw = load_session_data(str(latest_log))
                    if not df_raw.empty:
                        df = process_data(df_raw)
                        
                        # === MAIN METRICS ===
                        cat_stats = compute_category_stats(df)
                        prod_row = cat_stats[cat_stats['Category'] == 'Productive']
                        dist_row = cat_stats[cat_stats['Category'] == 'Distraction']
                        
                        prod_min = prod_row.iloc[0]['minutes'] if not prod_row.empty else 0
                        dist_min = dist_row.iloc[0]['minutes'] if not dist_row.empty else 0
                        prod_focus = prod_row.iloc[0]['score_avg'] if not prod_row.empty else 0
                        dist_focus = dist_row.iloc[0]['score_avg'] if not dist_row.empty else 0
                        
                        total_min = prod_min + dist_min
                        prod_score_time = (prod_min / total_min * 100) if total_min > 0 else 0
                        
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("⏱️ Total Time", f"{total_min:.1f} min")
                        m2.metric("🎯 Prod. Time %", f"{prod_score_time:.0f}%", delta=f"{prod_score_time-80:.0f}% Goal")
                        m3.metric("🧠 Focus Score", f"{prod_focus:.1f}", delta=f"{prod_focus-dist_focus:.1f} vs Dist.")
                        m4.metric("📱 Distraction", f"{dist_min:.1f} min", delta_color="inverse")
                        
                        st.divider()
                        
                        # === APP USAGE CHART ===
                        col_chart1, col_chart2 = st.columns([2, 1])
                        
                        with col_chart1:
                            st.subheader("⏱️ Time per App")
                            app_stats = compute_app_stats(df)
                            fig = px.bar(
                                app_stats, 
                                x="minutes", 
                                y="Context", 
                                color="Category", 
                                orientation='h',
                                title="Usage Ranking (Minutes)",
                                hover_data=["score_avg"],
                                color_discrete_map={"Productive": "#00CC96", "Distraction": "#EF553B"},
                                text_auto='.1f'
                            )
                            st.plotly_chart(fig, use_container_width=True)
                        
                        with col_chart2:
                            st.subheader("🍰 Distribution")
                            fig_pie = px.pie(
                                app_stats,
                                values='minutes',
                                names='Category',
                                color='Category',
                                color_discrete_map={'Productive': '#00CC96', 'Distraction': '#EF553B'},
                                hole=0.4
                            )
                            st.plotly_chart(fig_pie, use_container_width=True)
                        
                        st.divider()
                        
                        # === TEMPORAL ANALYSIS ===
                        temporal_metrics = calculate_temporal_metrics(df)
                        
                        st.subheader("📅 Temporal Analysis")
                        
                        t1, t2, t3, t4 = st.columns(4)
                        
                        # Most productive time
                        if temporal_metrics['time_of_day_scores']:
                            best_time = max(temporal_metrics['time_of_day_scores'], 
                                            key=temporal_metrics['time_of_day_scores'].get)
                            best_score = temporal_metrics['time_of_day_scores'][best_time]
                            t1.metric("🌟 Best Time", best_time, f"{best_score:.1f}%")
                        else:
                            t1.metric("🌟 Best Time", "N/A")
                        
                        t2.metric("⏰ Golden Hour", 
                                  temporal_metrics['golden_period'].split('(')[0].strip(),
                                  f"{temporal_metrics['golden_period_score']:.1f}%")
                        t3.metric("📊 Avg Session", f"{temporal_metrics['avg_productive_session']:.1f} min")
                        t4.metric("🔥 Longest Session", f"{temporal_metrics['longest_productive_session']:.1f} min")
                        
                        # Time of day chart
                        col_time1, col_time2 = st.columns(2)
                        
                        with col_time1:
                            if temporal_metrics['time_of_day_scores']:
                                time_data = pd.DataFrame(list(temporal_metrics['time_of_day_scores'].items()),
                                                         columns=['Time', 'Score'])
                                time_order = ['Morning', 'Afternoon', 'Evening', 'Night']
                                time_data['Time'] = pd.Categorical(time_data['Time'], categories=time_order, ordered=True)
                                time_data = time_data.sort_values('Time')
                                
                                fig = px.bar(time_data, x='Time', y='Score',
                                             title='Productivity by Time of Day',
                                             color='Score',
                                             color_continuous_scale='RdYlGn',
                                             range_color=[0, 100])
                                st.plotly_chart(fig, use_container_width=True)
                        
                        with col_time2:
                            if temporal_metrics['period_scores']:
                                period_data = pd.DataFrame(list(temporal_metrics['period_scores'].items()),
                                                           columns=['Period', 'Score'])
                                period_data = period_data.sort_values('Score', ascending=False)
                                
                                fig = px.bar(period_data, x='Score', y='Period', orientation='h',
                                             title='Golden Hours (3-Hour Blocks)',
                                             color='Score',
                                             color_continuous_scale='RdYlGn',
                                             range_color=[0, 100],
                                             text_auto='.1f')
                                st.plotly_chart(fig, use_container_width=True)
                        
                        st.divider()
                        
                        # === FOCUS METRICS ===
                        focus_metrics = calculate_focus_metrics(df)
                        
                        st.subheader("🎯 Focus Metrics")
                        
                        f1, f2, f3, f4 = st.columns(4)
                        f1.metric("🧘 Deep Work Sessions", f"{focus_metrics['deep_work_count']}")
                        f2.metric("🔄 Switches/Hour", f"{focus_metrics['context_switches_per_hour']:.1f}",
                                  delta=f"{focus_metrics['total_context_switches']} total", delta_color="inverse")
                        f3.metric("⚡ Focus Streak", f"{focus_metrics['longest_focus_streak']:.1f} min")
                        f4.metric("📊 Avg Session", f"{focus_metrics['overall_avg_session']:.2f} min")
                        
                        # Deep work chart
                        if focus_metrics['deep_work_sessions']:
                            deep_work_df = pd.DataFrame(focus_metrics['deep_work_sessions'])
                            deep_work_summary = deep_work_df.groupby('context')['duration'].sum().reset_index()
                            deep_work_summary = deep_work_summary.sort_values('duration', ascending=False)
                            
                            fig = px.pie(deep_work_summary,
                                         values='duration',
                                         names='context',
                                         title='🧘 Deep Work Distribution (>25 min sessions)',
                                         hole=0.4)
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.info("No deep work sessions (>25 min) detected yet. Keep focusing!")
                        
                        # Raw data expander
                        with st.expander("📋 View Raw Data"):
                            st.dataframe(df.sort_values(by='timestamp', ascending=False), 
                                         use_container_width=True)
                    else:
                        st.info("No data logged yet...")
    except ImportError as ie:
        st.warning(f"Plotly/Analytics import error: {ie}. Analytics disabled.")
    except Exception as e:
        st.error(f"Analytics Error: {e}")
    # ---------------------------------------

  else:
    placeholder.info("カメラストリームの初期化を待機中...")


if __name__ == "__main__":
  main()
