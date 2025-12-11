# FocusCam: Webカメラで“集中度”を推定するシステム（設計書 / README）

> **目的**：ノートPCの内蔵カメラのみで、ユーザーの“集中度”をリアルタイム推定し、可視化・フィードバックする。最短で動くプロトタイプから開始し、個人キャリブレーションや学習器で徐々に高精度化する。

---

## 目次
- [システム概要（パイプライン）](#システム概要パイプライン)
- [主要な特徴量（時系列）](#主要な特徴量時系列)
- [スコアリング設計](#スコアリング設計)
- [推奨ライブラリ](#推奨ライブラリ)
- [最小プロトタイプ（MVP）](#最小プロトタイプmvp)
- [学習版（第2段階）](#学習版第2段階)
- [ロバスト化のコツ](#ロバスト化のコツ)
- [実装式・指標メモ](#実装式指標メモ)
- [フォルダ構成](#フォルダ構成)
- [初期タスク（短期到達目標）](#初期タスク短期到達目標)
- [将来拡張](#将来拡張)
- [セットアップ & 実行](#セットアップ--実行)
- [プライバシー / 法務 / 倫理](#プライバシー--法務--倫理)
- [ライセンスと注意](#ライセンスと注意)

---

## システム概要（パイプライン）
1. **入力**
   - 内蔵Webカメラ（~30fps）
   - 露出/ゲインの自動 or 固定、明るさの基本調整

2. **検出・前処理**
   - 顔検出、顔向き（Head Pose）、顔ランドマーク（目・口・輪郭）
   - 虹彩/視線、まばたき・目の開閉度、口開度
   - （任意）上半身ポーズ（姿勢・前傾）

3. **特徴量抽出（時系列）**
   - PERCLOS（一定時間内で「目が半分以下に閉じている」割合）
   - まばたき頻度・持続時間
   - 視線安定性（視線ベクトルの揺らぎ、画面中心からの偏差）
   - 頭部安定性（yaw/pitch/roll の速度・分散）
   - 口開度（あくび/会話）
   - 表情（中立 vs. 情動）
   - 姿勢（肩・首の角度、前傾度）

4. **スコアリング**
   - 直近 T 秒（例：60秒）の特徴量から集中度 0–100 を算出
   - 初期は**ルールベース**、次に**学習モデル**（回帰 or 分類）

5. **UI/フィードバック**
   - 画面端にメーター、トレンドチャート、コーチングメッセージ
   - 個人キャリブレーション：初回 3–5 分で基準値推定

6. **データ取り扱い**
   - オフライン・ローカル処理。**映像は保存しない**（統計のみログ）
   - 同意画面・設定エクスポート

---

## 主要な特徴量（時系列）
- **PERCLOS**：目閉じ（EAR < しきい値）の時間比率  
- **まばたき**：頻度（回/分）、持続分布、両目非同期
- **視線安定性**：`std(gaze_x), std(gaze_y)`、中心偏差
- **頭部安定性**：角速度（yaw/pitch/roll）の分散
- **口開度**：平均・最大値、あくび検知
- **表情**：中立比率 vs. 情動スコアの変動
- **姿勢**：猫背/前傾スコア（上半身ポーズ）
- **環境**：顔サイズ/露出/輝度の指標（重み調整に使用）

---

## スコアリング設計
### ルールベース（初期）
```text
score = w1*(1 - PERCLOS)
      + w2*(まばたき頻度の適正度)      # 少なすぎ/多すぎで減点
      + w3*(視線の安定性)
      + w4*(頭部の安定性)
      - w5*(口開度が大きい/あくび)
      - w6*(猫背/過度の前傾)
```
- 重みは YAML で外出し、個人キャリブレーションで微調整。
- `config.yaml` では PERCLOS のベースライン (`scoring.perclos.*`)、短期窓 (`window.short_seconds`)、およびスコア平滑化 (`scoring.smoothing` のライズ/フォール係数) を調整できる。瞬目による急落からの回復を早めたり、逆に敏感さを高めたりできる。
- モータ出力の揺らぎを抑えたい場合は `serial.min_step` / `serial.min_hold_sec` でヒステリシスを設定する。

### 学習版（第2段階）
- 特徴量 → **LightGBM/RandomForest** → スコア回帰 or 高/中/低分類
- 被験者内CVを重視（個人差が大きいため）。被験者間CVで汎化性確認。

---

## 推奨ライブラリ
- **映像入出力**：OpenCV (`opencv-python`)
- **顔/ランドマーク/姿勢**：MediaPipe（Face Mesh / Iris / Pose）  
  - もしくは ONNX Runtime / OpenVINO + 軽量モデル
- **学習/推論**：scikit-learn、LightGBM、（必要に応じて）PyTorch
- **信号処理**：NumPy, SciPy, pandas
- **UI**：Streamlit（プロトタイプ最速） or PyQt5
- **設定**：pydantic, Hydra
- **最適化**：onnxruntime-gpu or openvino
- **画像補正**（低照度）：OpenCV（ガンマ補正/CLAHE）
- **デバイス連携**：pyserial（USB シリアル）、bleak（BLE 経由で集中度コマンド送信）

---

## 最小プロトタイプ（MVP）
- MediaPipe Face Mesh + Iris で目ランドマーク取得
- **EAR (Eye Aspect Ratio)** で目の開閉度を推定
- 60秒窓で PERCLOS / まばたき頻度 を集計し、単純重みでスコア化
- Streamlit でゲージ＋トレンド表示、特徴ログは CSV 保存（映像は保存しない）

### 参考コード（簡易・デモ用途）
> ※インデックスは MediaPipe の仕様に合わせて調整してください。

```python
import cv2, numpy as np
import mediapipe as mp
from collections import deque

mp_face_mesh = mp.solutions.face_mesh
mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)
cap = cv2.VideoCapture(0)

def ear_from_landmarks(landmarks, ids):
    pts = np.array([(landmarks[i].x, landmarks[i].y) for i in ids])
    def dist(a,b): return np.linalg.norm(pts[a]-pts[b])
    return (dist(1,5)+dist(2,4)) / (2*dist(0,3))

EAR_THR = 0.21                      # 初期は固定→後に個人適応
buf = deque(maxlen=30*60)           # 60秒 @30fps

left_ids  = [33,160,158,133,153,144]
right_ids = [362,385,387,263,373,380]

while True:
    ok, frame = cap.read()
    if not ok: break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = mesh.process(rgb)
    if res.multi_face_landmarks:
        lm = res.multi_face_landmarks[0].landmark
        ear_l = ear_from_landmarks(lm, left_ids)
        ear_r = ear_from_landmarks(lm, right_ids)
        ear = (ear_l + ear_r) / 2
        buf.append(ear)

        arr = np.array(buf)
        perclos = float((arr < EAR_THR).mean()) if len(arr) else 0.0
        score = int(100 * (1 - perclos))
        cv2.putText(frame, f"Focus:{score:3d}  PERCLOS:{perclos:.2f}",
                    (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow('FocusCam', frame)
    if cv2.waitKey(1) & 0xFF == 27: break  # ESC
```

---

## 学習版（第2段階）
**データ収集**  
- タスク集中時/非集中時を自己申告しつつ、短時間の**特徴量のみ**をCSVに保存（プライバシー保護のため映像は保存しない）。

**特徴量例（1分窓）**
```
perclos, blink_rate, blink_duration_mean,
gaze_std_x, gaze_std_y,
head_yaw_std, head_pitch_std,
mouth_open_ratio, slouch_score,
expression_neutral_ratio, lighting_level
```

**モデル**
- LightGBM 回帰（0–100） or 確率付き分類（高/中/低）
- 被験者内CV（個人差対応）、被験者間CV（汎化性）
- 個人キャリブレーションで z-score 正規化 + しきい値最適化

---

## ロバスト化のコツ
- **EARしきい値**：個人差が大きい → 初回 3–5 分で開眼/閉眼をガイドし中央値から動的推定
- **PERCLOS**：フレーム落ちや照度に影響 → 欠損補間 + 時間平滑（3–5 秒の移動平均）
- **視線**：虹彩トラッキングの信頼度で重み付け
- **姿勢**：顔が小さい/遠いと不安定 → 顔サイズで重み付け
- **メガネ/マスク**：露出固定 + ノイズ除去で安定化

---

## 実装式・指標メモ
- **EAR（片目）**  
  \\\( EAR = \frac{\\lVert p_2-p_6 \\rVert + \\lVert p_3-p_5 \\rVert}{2\\,\\lVert p_1-p_4 \\rVert} \\\)
- **PERCLOS（窓 T 内）**：`sum(EAR < thr) / N`
- **視線安定性**：`std(gaze_x), std(gaze_y)` or 視線ベクトル角度分散
- **頭部安定性**：`std(d/dt yaw), std(d/dt pitch)`（角速度の分散）

---

## フォルダ構成
```
focuscam/
  app.py              # Streamlit UI
  capture.py          # カメラ取得・露出設定
  mediapipe_wrap.py   # 顔/目ランドマーク抽出
  features.py         # EAR/視線/姿勢/口開度/集計
  scoring.py          # スコア計算（重み/学習）
  config.yaml         # 閾値/ウィンドウ長/重み
  models/             # 学習済み（任意）
  logs/               # CSV特徴ログ（映像は保存しない）
```

---

## 初期タスク（短期到達目標）
1. MediaPipe で目ランドマーク → EAR → PERCLOS/まばたき頻度
2. 60秒窓の集中度スコア（ルールベース）
3. Streamlit UI（ゲージ＋トレンド）と CSV ログ
4. 初回キャリブレーション（開眼/閉眼サンプルから個人しきい値）

---

## 将来拡張
- 学習器：LightGBM で few-shot 個人適応
- ドメイン適応：時間帯/照明などのメタ特徴追加
- マルチモーダル（任意）：キーボード/マウス統計を補助特徴に
- プライバシーUI：ローカルのみ、映像保存なし、同意画面、匿名集計

---

## セットアップ & 実行
**要件**：Python 3.10+ 推奨

```bash
pip install opencv-python mediapipe streamlit numpy scipy pandas scikit-learn lightgbm
```
- BLE 連携を含めた動作確認には `pip install -r requirements.txt` を推奨（`bleak` などが含まれます）。

- 実行（デモ）:
  - OpenCV HUD 版: `python -m focuscam.mvp`
  - Webアプリ版: `streamlit run focuscam/app.py`
- Webアプリを開いたらサイドバーの「キャリブレーション」で開眼→閉眼サンプルを収集し、推奨EARしきい値を適用する。適用後はスコアとモータ制御に即時反映される。
- 露出固定やスコア重みは `config.yaml` を調整。`scoring.perclos.*` でPERCLOSベースライン、`scoring.smoothing.*` でスコア平滑化係数、`serial.min_step` / `serial.min_hold_sec` でモータのヒステリシスを設定できる。
- ESP32 へ集中度を送信する場合は `config.yaml` の `serial` セクション（USB/UART）または `ble` セクション（BLE）で接続先情報を設定。`serial.format` を `ascii`（デフォルト）にすると `Serial.parseInt()` と互換の形式で送信される（`raw` にするとバイト値送信）。
- ハードウェア確認用に `python -m focuscam.manual_control` を実行すると、ターミナルから 1〜10 の値を手入力して送信できます（`q` で終了）。
- EARしきい値をGUI以外で調整したい場合は `python -m focuscam.calibrate` を利用し、開眼/閉眼フェーズを案内に従って収集する。`--dry-run` で結果のみ表示できます。

---

## プライバシー / 法務 / 倫理
- 明示的な同意取得、**データ最小化**（映像は保存しない、特徴のみ）
- 用途限定と透明性（説明可能な指標の表示）
- 誤判定リスクの明示（人事評価など単独用途で使わない）
- 組織導入時はローカル処理・匿名集計を徹底

---

## ライセンスと注意
- 本リポジトリはサンプル/研究用途を想定（商用利用時は各依存ライブラリのライセンスを確認）
- 本システムは**補助指標**であり、医療・人事判断などの唯一の根拠として使用しないでください。
