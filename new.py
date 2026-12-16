#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
歩行支援システム: 物体認識モジュール(深度処理なし・ログ機能なし)

役割(画像認識側):
  歩行者/自転車/自動車の種別、信号の色、カラーコーン・バリケード・横断歩道など
  (深度で賄う段差・壁・側溝・頭上障害物などは対象外)

このファイルに残しているもの:
  - 物体認識(YOLO)、追跡、信号の色の安定化、画像品質フラグ
  - カメラ入力(RealSense / USBカメラ / 動画)と、切れたときの自動再接続
  - プレビュー表示(--preview)
  - ハートビート(status.json と任意のUDP)。下流が「認識が死んでいる」と
    「何も検出していない」を区別するためのもの
  - 落ちない仕組み(例外でスレッドが死なない、推論の連続失敗でモデル再読み込み、SIGTERM対応)

このファイルから外したもの(ログ取り②・ラズパイ状態④・距離精度⑤側で持つ):
  - CSV/JSONLの保存、meta.json、run.logへの書き出し、動画録画、マーカー入力、
    CPU温度・電圧低下・ディスク空きの取得、--note / --eval 等のログ用オプション

使い方:
  # 初回のみ: NCNN形式に変換(ラズパイ上で実行)
  python object_detection.py --export

  # 実行(確認用の映像表示つき)
  python object_detection.py --source realsense --preview

  # Windowsでの開発
  python object_detection.py --source 0 --model yolov8n.pt --preview

  # 動画を全フレームで処理(再評価用。ログは②側から呼んで取る)
  python object_detection.py --source xxx.avi --model yolov8n.pt --offline --preview

ログ取り(②)から使う場合:
  import object_detection as od

  def my_sink(result, frame):          # 認識結果が出るたびに呼ばれる
      ...                              # ②のロガーに result を渡す。frame は元映像(録画する場合に使う)

  args = od.build_parser().parse_args(["--source", "realsense"])
  od.run_app(args,
             on_result=my_sink,
             on_ready=lambda det: ...,         # detector 生成直後。det.config_summary() でモデル・閾値を取れる
             on_source_open=lambda info: ...,  # カメラ接続時。解像度・fps・露出などの情報が渡る
             raw_conf=0.10)                    # 指定すると result.raw に低信頼度の検出も入る(評価用)

連結(深度プログラムから使う場合):
  from object_detection import ObjectDetector
  det = ObjectDetector("yolov8n_ncnn_model")
  result = det.detect_safe(color_bgr, t_capture=time.time(), frame_id=n)   # 失敗時は None
  if result is not None:
      for d in result.detections:   # 実際に検出されたもの
          d.category, d.bbox, d.track_id, d.state
          d.speed_px_s, d.approach_rate   # None = 未知。d.motion_valid が True のときだけ使う
      for h in result.held:         # 直近で消えたばかり(最大 HOLD_S 秒)。警告をすぐ消さないために使う
          h.category, h.bbox, h.missed_frames
      result.quality_flags          # 空でなければ認識の信頼度が低い
  det.health.snapshot()["status"]   # "ok" / "degraded" / "no_frames" / "stalled" / "inference_failing"
  ※ D435iは同時に2つのプロセスから開けないため、深度プログラムが取得した
    カラーフレームをそのまま detect_safe() に渡す形が確実。
  ※ bbox はカラー画像の座標。深度画像と座標が違う場合は rs.align などで合わせてから距離を引くこと。
  ※ 認識は約4fpsなので、深度層(約30fps)のループとは別スレッドで動かすこと。

下流の取り扱いルール(ハートビート):
  status.json の t_mono は time.monotonic() の値(同じ機械の別プロセスと共通の時計)。
  下流は time.monotonic() - t_mono が 1.5秒を超えたら、このプロセスが止まっていると見なして
  認識層を無効にし、深度層だけで警告を続けること。
  recognition_valid が false のときも同様に扱うこと。

信号の state の意味:
  "red"            赤が連続して見えている
  "green"          青が一定時間連続して見えていて、点滅もしていない
  "green_blinking" 青が点滅している(渡り始めてはいけない状態の可能性)
  "unknown"        判断できない(これを「渡ってよい」と扱ってはいけない)
  ※ これは「画像で見た色」であって、渡ってよいという判断ではない。
  ※ COCOの "traffic light" は車両用が中心で、歩行者用か・自分の進行方向かは区別できない。
"""

import argparse
import json
import logging
import math
import os
import signal
import socket
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

# ============================================================
# 設定(ここを書き換えれば検知対象・しきい値を変えられる)
# ============================================================
DEFAULT_MODEL = "yolov8n_ncnn_model"
IMGSZ = 320
CONF = 0.35        # 新しい物体の追跡を始める信頼度
CONF_KEEP = 0.20   # すでに追跡中の物体を続ける信頼度(見逃し対策。CONF以下にすること)
NMS_IOU = 0.5

# カテゴリごとに「追跡を始める信頼度」を変えたいとき(例: {"pedestrian": 0.30})。
# 値は実測(MR-FPPI)で決めること。空なら全カテゴリ CONF。
CONF_START_BY_CATEGORY: Dict[str, float] = {}

HOLD_S = 0.6       # 検出が途切れても、この秒数までは held として保持して報告する
DROP_S = 1.5       # この秒数見えなければ追跡を捨てる
MIN_DT = 0.02      # これより短い間隔のフレームでは速度を更新しない(重複フレーム対策)
RATE_CLAMP = 20.0  # 接近率の上限 [1/s]

# 画像品質のしきい値(屋外で実測して調整すること。仮の値)
Q_DARK_MEAN = 35.0       # 平均輝度がこれ未満 -> "dark"
Q_OVER_FRAC = 0.25       # 輝度250以上の画素がこの割合を超える -> "overexposed"
Q_BLUR_VAR = 15.0        # 縮小画像のラプラシアン分散がこれ未満 -> "blurry"
Q_BLOCKED_STD = 6.0      # 輝度の標準偏差がこれ未満 -> "blocked"(レンズが覆われている等)

# ハートビート/状態判定
FRAME_STALE_S = 2.0      # この秒数フレームが来なければ no_frames
RESULT_STALE_S = 2.0     # この秒数認識結果が出なければ stalled
LOW_FPS = 1.5            # これ未満なら degraded
RELOAD_AFTER_FAILURES = 5    # 推論が連続でこの回数失敗したらモデルを再読み込み
RS_TIMEOUT_MS = 3000         # RealSenseのフレーム待ち上限

# モデルのクラス名 -> カテゴリ。ここに載っているクラスだけを出力する。
# COCO事前学習モデルで使えるもの + 転移学習後に使うクラス名の例(名前はデータセットに合わせて直す)
CATEGORY_MAP = {
    # COCO(ベース)
    "person": "pedestrian",
    "bicycle": "bicycle",
    "car": "vehicle",
    "motorcycle": "vehicle",
    "bus": "vehicle",
    "truck": "vehicle",
    "traffic light": "traffic_light",
    # 転移学習(拡張)用の例
    "traffic_cone": "cone",
    "cone": "cone",
    "barricade": "barricade",
    "crosswalk": "crosswalk",
    "red_light": "traffic_light",
    "green_light": "traffic_light",
}

CATEGORY_COLOR = {  # 表示用(BGR)
    "pedestrian": (0, 200, 0),
    "bicycle": (255, 160, 0),
    "vehicle": (0, 0, 255),
    "traffic_light": (0, 220, 220),
    "cone": (0, 140, 255),
    "barricade": (200, 0, 200),
    "crosswalk": (255, 255, 255),
}

# ②(ログ取り)がここにハンドラを足せば、このモジュールのログもファイルに残せる
log = logging.getLogger("walk_vision")


def setup_logging():
    """コンソールにだけ出力する。ファイルへの保存は②側でハンドラを追加して行う。"""
    log.setLevel(logging.INFO)
    if log.handlers:
        return
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(sh)


def _should_log(n: int) -> bool:
    """同じ種類のエラーを毎フレーム出し続けないための間引き。"""
    return n <= 3 or n % 50 == 0


# ============================================================
# データ型
# ============================================================
@dataclass
class Detection:
    track_id: int
    cls_name: str
    category: str
    conf: float
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2 (カラー画像のピクセル座標)
    cx: float
    cy: float
    speed_px_s: Optional[float] = None     # 画像上の移動速度 [px/s](カメラ自身の動きも含む)。None=未知
    approach_rate: Optional[float] = None  # 枠の面積の対数変化率 [1/s] (正=近づく)。None=未知
    motion_valid: bool = False             # 速度・接近率が使えるか(2回以上観測されたとき True)
    new_track: bool = False                # このフレームで初めて見えた物体
    state: str = ""                        # 信号: "red"/"green"/"green_blinking"/"unknown"
    state_raw: str = ""                    # 信号: このフレームだけの色判定(安定化前)


@dataclass
class HeldDetection:
    """直前まで見えていたが、このフレームでは検出されなかった物体(最大 HOLD_S 秒)。"""
    track_id: int
    cls_name: str
    category: str
    last_conf: float
    bbox: Tuple[float, float, float, float]  # 最後に見えた位置
    missed_frames: int
    unseen_s: float


@dataclass
class DetectionResult:
    frame_id: int
    t_capture: float            # フレーム取得時刻 (time.time(): ログ用。時刻ジャンプしうる)
    t_mono: float               # フレーム取得時刻 (単調時計 or 動画内時刻: 間隔の計算用)
    t_done: float               # 認識完了時刻 (time.time())
    infer_ms: float             # 推論+後処理にかかった時間
    width: int
    height: int
    brightness: float           # 画像の平均輝度(0-255)
    quality_flags: List[str] = field(default_factory=list)  # dark/overexposed/blurry/blocked
    detections: List[Detection] = field(default_factory=list)
    held: List[HeldDetection] = field(default_factory=list)
    raw: Optional[List[dict]] = None   # raw_conf 指定時のみ: しきい値前の検出(低信頼度含む)
    dropped: int = 0            # 直前の処理以降に取りこぼしたフレーム数
    e2e_ms: float = 0.0         # フレーム取得から認識完了までの遅延


# ============================================================
# 補助関数
# ============================================================
def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def judge_light_color(frame_bgr: np.ndarray, bbox) -> str:
    """信号機の枠内をHSVで見て、このフレームだけの色(red/green/unknown)を返す。
    ※ 単発の判定は誤りうるので、そのまま使わず LightStabilizer を通すこと。
    ※ 閾値は屋外の実データ(西日・逆光・夜)で調整すること。"""
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return "unknown"
    hsv = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    bright = (s > 90) & (v > 140)
    red = bright & ((h < 10) | (h >= 165))
    green = bright & (h >= 70) & (h <= 100)  # 日本の青信号は青緑寄り
    nr, ng = int(red.sum()), int(green.sum())
    if max(nr, ng) < 6:
        return "unknown"
    if nr > ng * 1.5:
        return "red"
    if ng > nr * 1.5:
        return "green"
    return "unknown"


def assess_quality(frame_bgr: np.ndarray) -> Tuple[float, List[str]]:
    """画像の平均輝度と、認識の信頼度を下げる要因のフラグを返す(縮小画像で計算するので軽い)。"""
    small = cv2.resize(frame_bgr, (160, 120), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    std = float(gray.std())
    over = float((gray >= 250).mean())
    flags: List[str] = []
    if std < Q_BLOCKED_STD:
        flags.append("blocked")
    else:
        if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < Q_BLUR_VAR:
            flags.append("blurry")
    if mean < Q_DARK_MEAN:
        flags.append("dark")
    if over > Q_OVER_FRAC:
        flags.append("overexposed")
    return mean, flags


class LightStabilizer:
    """信号の色を時間方向で安定化する。
    - 赤: 直近1.5秒で赤が2回以上、かつ青より多ければ "red"(早めに確定)
    - 青: 直近1.5秒がすべて青(3サンプル以上)で、直近3秒に赤が無く、点滅もないときだけ "green"
    - 青と青以外が直近3秒で2回以上入れ替わったら "green_blinking"
    - それ以外は "unknown"(安全側)
    トラックIDが切り替わると履歴は引き継がれず、しばらく "unknown" になる(安全側の動作)。"""

    WINDOW_S = 3.0
    RED_WINDOW_S = 1.5
    GREEN_CONFIRM_S = 1.5
    MIN_GREEN_SAMPLES = 3
    BLINK_TRANSITIONS = 2

    def __init__(self):
        self.hist: Dict[int, deque] = {}

    def update(self, tid: int, t: float, raw: str) -> str:
        dq = self.hist.setdefault(tid, deque())
        dq.append((t, raw))
        while dq and t - dq[0][0] > self.WINDOW_S:
            dq.popleft()

        red_win = [r for (tt, r) in dq if t - tt <= self.RED_WINDOW_S]
        n_red, n_green = red_win.count("red"), red_win.count("green")
        if n_red >= 2 and n_red > n_green:
            return "red"

        seq = [r == "green" for (_, r) in dq]
        transitions = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        any_red = any(r == "red" for (_, r) in dq)
        if any(seq) and transitions >= self.BLINK_TRANSITIONS and not any_red:
            return "green_blinking"

        conf_win = [r for (tt, r) in dq if t - tt <= self.GREEN_CONFIRM_S]
        if (not any_red and len(conf_win) >= self.MIN_GREEN_SAMPLES
                and all(r == "green" for r in conf_win)):
            return "green"
        return "unknown"

    def prune(self, t: float):
        for tid in list(self.hist):
            dq = self.hist[tid]
            if not dq or t - dq[-1][0] > 5.0:
                del self.hist[tid]


class IouTracker:
    """依存なしの簡易トラッカー(同クラス内の貪欲マッチ)。
    ID付与、画像上の速度・接近率の推定、1フレーム消えた物体の保持(held)に使う。
    時間はすべて呼び出し側が渡す単調時間 t [秒]。"""

    def __init__(self, iou_thr=0.3, hold_s=HOLD_S, drop_s=DROP_S, ema=0.6):
        self.iou_thr, self.hold_s, self.drop_s, self.ema = iou_thr, hold_s, drop_s, ema
        self.tracks: Dict[int, dict] = {}
        self.next_id = 1

    @staticmethod
    def _center(b):
        return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0

    @staticmethod
    def _area(b):
        return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))

    def _score(self, bb, tb) -> float:
        v = iou(bb, tb)
        if v >= self.iou_thr:
            return v
        # 約4fpsだと動きが大きくIoUが落ちるので、中心の近さと面積比で予備マッチ(IoUより低い点数)
        cx, cy = self._center(bb)
        tx, ty = self._center(tb)
        dmax = max(tb[2] - tb[0], tb[3] - tb[1], 1.0)
        d = math.hypot(cx - tx, cy - ty)
        ar = self._area(bb) / self._area(tb)
        if d < dmax and 0.4 <= ar <= 2.5:
            return 0.2 * (1.0 - d / dmax) + 0.01
        return 0.0

    def update(self, items, t):
        """items: [(cls_name, bbox, conf, start_thr)]
        戻り値 (out, held):
          out[i] = (track_id, speed, rate, motion_valid, is_new)
                   または None(既存の物体に結びつかず、開始しきい値にも満たない検出)
          held   = [(track_id, cls_name, bbox, conf, missed_frames, unseen_s)]"""
        pairs = []
        for di, (cn, bb, _c, _s) in enumerate(items):
            for tid, tr in self.tracks.items():
                if tr["cls"] != cn:
                    continue
                s = self._score(bb, tr["bbox"])
                if s > 0:
                    pairs.append((s, di, tid))
        pairs.sort(reverse=True)

        out = [None] * len(items)
        used_d, touched = set(), set()
        for _, di, tid in pairs:
            if di in used_d or tid in touched:
                continue
            used_d.add(di)
            touched.add(tid)
            _cn, bb, c, _s = items[di]
            sp, rate, valid = self._update_track(tid, bb, c, t)
            out[di] = (tid, sp, rate, valid, False)

        for di, (cn, bb, c, start_thr) in enumerate(items):
            if di in used_d or c < start_thr:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {"cls": cn, "bbox": bb, "t": t, "conf": c, "n_obs": 1,
                                "speed": 0.0, "rate": 0.0, "missed": 0}
            touched.add(tid)
            out[di] = (tid, None, None, False, True)

        held = []
        for tid in list(self.tracks):
            if tid in touched:
                continue
            tr = self.tracks[tid]
            tr["missed"] += 1
            unseen = t - tr["t"]
            if unseen > self.drop_s:
                del self.tracks[tid]
                continue
            if unseen <= self.hold_s and tr["n_obs"] >= 2:
                held.append((tid, tr["cls"], tr["bbox"], tr["conf"], tr["missed"], unseen))
        return out, held

    def _update_track(self, tid, bb, conf, t):
        tr = self.tracks[tid]
        dt = t - tr["t"]
        if dt >= MIN_DT:
            cx, cy = self._center(bb)
            pcx, pcy = self._center(tr["bbox"])
            sp = math.hypot(cx - pcx, cy - pcy) / dt
            rate = math.log(self._area(bb) / self._area(tr["bbox"])) / dt
            rate = max(-RATE_CLAMP, min(RATE_CLAMP, rate))
            if tr["n_obs"] < 2:  # 最初の動きはそのまま採用(0で薄めない)
                tr["speed"], tr["rate"] = sp, rate
            else:
                e = self.ema
                tr["speed"] = e * sp + (1 - e) * tr["speed"]
                tr["rate"] = e * rate + (1 - e) * tr["rate"]
            tr["n_obs"] += 1
            tr["t"] = t
        tr["bbox"], tr["conf"], tr["missed"] = bb, conf, 0
        valid = tr["n_obs"] >= 2
        return (tr["speed"] if valid else None, tr["rate"] if valid else None, valid)


# ============================================================
# 状態の共有(ハートビートの元)
# ============================================================
class Health:
    """認識系の生存・状態を集めて、1つの辞書(snapshot)にする。スレッドセーフ。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.started_mono = time.monotonic()
        self.camera_state = "starting"   # starting / ok / reconnecting
        self.reconnects = 0
        self.frames_in = 0
        self.last_frame_mono: Optional[float] = None
        self.processed = 0
        self.last_result_mono: Optional[float] = None
        self.last_frame_id = 0
        self.last_infer_ms: Optional[float] = None
        self.last_e2e_ms: Optional[float] = None
        self.consec_fail = 0
        self.total_fail = 0
        self.model_reloads = 0
        self.last_error = ""
        self.quality_flags: List[str] = []
        self.brightness: Optional[float] = None
        self.dropped_total = 0
        self.categories_active: List[str] = []
        self.categories_inactive: List[str] = []
        self.fps: Optional[float] = None
        self._fps_t: Optional[float] = None
        self._fps_n = 0

    def note_frame(self):
        with self.lock:
            self.camera_state = "ok"
            self.frames_in += 1
            self.last_frame_mono = time.monotonic()

    def note_camera_lost(self, msg: str):
        with self.lock:
            self.camera_state = "reconnecting"
            self.reconnects += 1
            self.last_error = "camera: " + msg

    def note_result(self, r: DetectionResult):
        with self.lock:
            self.processed += 1
            self.last_result_mono = time.monotonic()
            self.last_frame_id = r.frame_id
            self.last_infer_ms = r.infer_ms
            self.consec_fail = 0
            self.quality_flags = list(r.quality_flags)
            self.brightness = r.brightness

    def note_failure(self, msg: str) -> int:
        with self.lock:
            self.consec_fail += 1
            self.total_fail += 1
            self.last_error = "inference: " + msg
            return self.consec_fail

    def set_e2e(self, ms: float):
        with self.lock:
            self.last_e2e_ms = ms

    def add_dropped(self, n: int):
        if n > 0:
            with self.lock:
                self.dropped_total += n

    def set_categories(self, active, inactive):
        with self.lock:
            self.categories_active = list(active)
            self.categories_inactive = list(inactive)

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self.lock:
            if self._fps_t is None:
                self._fps_t, self._fps_n = now, self.processed
            elif now - self._fps_t >= 2.0:
                self.fps = (self.processed - self._fps_n) / (now - self._fps_t)
                self._fps_t, self._fps_n = now, self.processed
            frame_age = None if self.last_frame_mono is None else now - self.last_frame_mono
            result_age = None if self.last_result_mono is None else now - self.last_result_mono
            uptime = now - self.started_mono

            if self.last_result_mono is None and uptime < 15.0 and self.frames_in == 0:
                status = "starting"
            elif self.camera_state != "ok" or frame_age is None or frame_age > FRAME_STALE_S:
                status = "no_frames"
            elif self.consec_fail >= 3:
                status = "inference_failing"
            elif result_age is None or result_age > RESULT_STALE_S:
                status = "stalled"
            elif self.quality_flags or (self.fps is not None and self.fps < LOW_FPS):
                status = "degraded"
            else:
                status = "ok"

            return {
                "status": status,
                "recognition_valid": status in ("ok", "degraded"),
                "uptime_s": round(uptime, 1),
                "camera_state": self.camera_state,
                "reconnects": self.reconnects,
                "frame_age_s": None if frame_age is None else round(frame_age, 2),
                "result_age_s": None if result_age is None else round(result_age, 2),
                "fps": None if self.fps is None else round(self.fps, 2),
                "infer_ms": self.last_infer_ms,
                "e2e_ms": self.last_e2e_ms,
                "last_frame_id": self.last_frame_id,
                "consecutive_failures": self.consec_fail,
                "total_failures": self.total_fail,
                "model_reloads": self.model_reloads,
                "last_error": self.last_error,
                "quality_flags": list(self.quality_flags),
                "brightness": self.brightness,
                "dropped_total": self.dropped_total,
                "categories_active": list(self.categories_active),
                "categories_inactive": list(self.categories_inactive),
            }


# ============================================================
# 物体認識の本体(他プログラムから使うのはここだけ)
# ============================================================
class ObjectDetector:
    def __init__(self, model_path=DEFAULT_MODEL, imgsz=IMGSZ, conf=CONF, conf_keep=CONF_KEEP,
                 nms_iou=NMS_IOU, category_map=None, raw_conf: Optional[float] = None,
                 start_conf_by_category: Optional[Dict[str, float]] = None, hold_s=HOLD_S):
        self.model_path = model_path
        self.imgsz, self.nms_iou = imgsz, nms_iou
        self.conf_start = conf
        self.conf_keep = min(conf_keep, conf)
        self.raw_conf = raw_conf
        self.start_conf = dict(CONF_START_BY_CATEGORY if start_conf_by_category is None
                               else start_conf_by_category)
        thresholds = [self.conf_start, self.conf_keep] + list(self.start_conf.values())
        if raw_conf is not None:
            thresholds.append(raw_conf)
        self.predict_conf = min(thresholds)
        self.category_map = category_map or CATEGORY_MAP
        self.health = Health()
        self._last_reload = 0.0
        self.model = None
        self.names = {}
        self._load_model()
        self.class_ids = [i for i, n in self.names.items() if n in self.category_map]
        if not self.class_ids:
            raise ValueError(
                "CATEGORY_MAP に一致するクラスがモデルにありません。モデルのクラス名: "
                + ", ".join(str(n) for n in self.names.values()))
        self.tracker = IouTracker(hold_s=hold_s)
        self.light = LightStabilizer()
        self._report_categories()

    def config_summary(self) -> dict:
        """どのモデル・どの閾値で動いているか。②(ログ取り)がセッション情報に書くために使う。"""
        return {
            "model_path": self.model_path,
            "imgsz": self.imgsz,
            "conf_start": self.conf_start,
            "conf_keep": self.conf_keep,
            "start_by_category": dict(self.start_conf),
            "nms_iou": self.nms_iou,
            "raw_conf": self.raw_conf,
            "categories_active": list(self.active_categories),
            "categories_inactive": list(self.inactive_categories),
        }

    def _load_model(self):
        from ultralytics import YOLO  # 遅延import(連結時の起動を軽くする)
        self.model = YOLO(self.model_path, task="detect")
        self.names = self.model.names  # {id: name}

    def _report_categories(self):
        all_cats = sorted(set(self.category_map.values()))
        active = sorted({self.category_map[n] for n in self.names.values() if n in self.category_map})
        inactive = [c for c in all_cats if c not in active]
        self.active_categories, self.inactive_categories = active, inactive
        self.health.set_categories(active, inactive)
        log.info("検出できるカテゴリ: %s", ", ".join(active))
        if inactive:
            log.warning("このモデルには対応するクラスが無く、検出されないカテゴリ: %s "
                        "(転移学習したモデルを使うまでは検出されません)", ", ".join(inactive))

    def _try_reload(self):
        now = time.monotonic()
        if now - self._last_reload < 10.0:
            return
        self._last_reload = now
        try:
            log.warning("推論が連続で失敗したのでモデルを再読み込みします")
            self._load_model()
            with self.health.lock:
                self.health.model_reloads += 1
        except Exception as e:
            log.error("モデルの再読み込みに失敗: %s", e)

    def detect_safe(self, frame_bgr, t_capture=None, frame_id=0, t_mono=None) -> Optional[DetectionResult]:
        """detect() の例外を握りつぶさずに記録して None を返す版。連結・常駐運用ではこちらを使う。"""
        try:
            r = self.detect(frame_bgr, t_capture=t_capture, frame_id=frame_id, t_mono=t_mono)
            self.health.note_result(r)
            return r
        except Exception as e:
            n = self.health.note_failure(repr(e))
            if _should_log(n):
                log.error("推論に失敗(連続%d回): %r", n, e)
            if n >= RELOAD_AFTER_FAILURES:
                self._try_reload()
            return None

    def _light_raw(self, cls_name, frame_bgr, bbox) -> str:
        if cls_name == "red_light":
            return "red"
        if cls_name == "green_light":
            return "green"
        return judge_light_color(frame_bgr, bbox)

    def detect(self, frame_bgr: np.ndarray, t_capture: Optional[float] = None,
               frame_id: int = 0, t_mono: Optional[float] = None) -> DetectionResult:
        t_capture = time.time() if t_capture is None else t_capture
        t_mono = time.monotonic() if t_mono is None else t_mono
        h, w = frame_bgr.shape[:2]
        t0 = time.perf_counter()

        r = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.predict_conf,
                               iou=self.nms_iou, classes=self.class_ids, verbose=False)[0]
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)

        items, raw = [], ([] if self.raw_conf is not None else None)
        for bb, c, k in zip(xyxy, confs, clss):
            name = self.names[int(k)]
            category = self.category_map[name]
            box = tuple(float(v) for v in bb)
            if raw is not None and c >= self.raw_conf:
                raw.append({"cls": name, "conf": float(c), "bbox": box})
            start_thr = self.start_conf.get(category, self.conf_start)
            if c < min(self.conf_keep, start_thr):
                continue
            items.append((name, box, float(c), start_thr))

        tracked, held_raw = self.tracker.update(items, t_mono)

        dets = []
        for (cls_name, bb, c, _s), tr in zip(items, tracked):
            if tr is None:
                continue
            tid, sp, rate, valid, is_new = tr
            category = self.category_map[cls_name]
            state, state_raw = "", ""
            if category == "traffic_light":
                state_raw = self._light_raw(cls_name, frame_bgr, bb)
                state = self.light.update(tid, t_mono, state_raw)
            dets.append(Detection(
                track_id=tid, cls_name=cls_name, category=category, conf=c,
                bbox=bb, cx=(bb[0] + bb[2]) / 2, cy=(bb[1] + bb[3]) / 2,
                speed_px_s=sp, approach_rate=rate, motion_valid=valid, new_track=is_new,
                state=state, state_raw=state_raw))
        self.light.prune(t_mono)

        held = [HeldDetection(track_id=tid, cls_name=cn, category=self.category_map[cn],
                              last_conf=c, bbox=bb, missed_frames=mf, unseen_s=us)
                for (tid, cn, bb, c, mf, us) in held_raw]

        brightness, flags = assess_quality(frame_bgr)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return DetectionResult(frame_id=frame_id, t_capture=t_capture, t_mono=t_mono,
                               t_done=time.time(), infer_ms=infer_ms, width=w, height=h,
                               brightness=brightness, quality_flags=flags,
                               detections=dets, held=held, raw=raw, e2e_ms=infer_ms)


# ============================================================
# カメラ入力(単体実行用。連結時は使わなくてよい)
# ============================================================
class FrameSource:
    """カメラ入力の親クラス。read() と close() を実装すれば、どんな入力でも使える。
    read() は (frame_bgr, t_wall, t_mono) を返す。
      - 映像が終わったら EOFError(ファイル用)。
      - 一時的に取れないときは None。
      - カメラが壊れた/切れたときは例外(呼び出し側が閉じて再接続する)。"""
    live = True

    def read(self):
        raise NotImplementedError

    def close(self):
        pass

    def describe(self) -> dict:
        return {}


class RealSenseColorSource(FrameSource):
    def __init__(self, width=640, height=480, fps=30, exposure=None, gain=None):
        import pyrealsense2 as rs
        self.rs = rs
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.info = {"source": "realsense", "width": width, "height": height, "fps": fps}
        profile = self.pipeline.start(cfg)
        try:
            for s in profile.get_device().query_sensors():
                if s.get_info(rs.camera_info.name) != "RGB Camera":
                    continue
                if exposure is not None:
                    s.set_option(rs.option.enable_auto_exposure, 0)
                    s.set_option(rs.option.exposure, float(exposure))
                    if gain is not None:
                        s.set_option(rs.option.gain, float(gain))
                for key, opt in (("auto_exposure", rs.option.enable_auto_exposure),
                                 ("exposure", rs.option.exposure), ("gain", rs.option.gain)):
                    try:
                        self.info[key] = s.get_option(opt)
                    except Exception:
                        pass
        except Exception as e:
            log.warning("RealSenseの露出設定の読み書きに失敗(続行): %s", e)

    def read(self):
        frames = self.pipeline.wait_for_frames(RS_TIMEOUT_MS)  # タイムアウトは RuntimeError
        color = frames.get_color_frame()
        if not color:
            return None
        return np.asanyarray(color.get_data()).copy(), time.time(), time.monotonic()

    def close(self):
        self.pipeline.stop()

    def describe(self):
        return dict(self.info)


class CvSource(FrameSource):
    def __init__(self, src):
        self.is_file = not str(src).isdigit()
        self.live = not self.is_file
        idx = int(src) if not self.is_file else src
        if isinstance(idx, int) and sys.platform.startswith("linux"):
            self.cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)  # Linuxは明示指定(余計な警告も減る)
        else:
            self.cap = cv2.VideoCapture(idx)
        if not self.cap.isOpened():
            raise RuntimeError(f"映像を開けません: {src}")
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self.src = src
        self.n = 0
        self.vfps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            if self.is_file:
                raise EOFError("映像の終わり")
            raise ConnectionError("カメラから読めません")
        self.n += 1
        # ファイルは動画内の時刻を t_mono にする(全フレーム処理でも速度が正しく出る)
        t_mono = (self.n / self.vfps) if self.is_file else time.monotonic()
        return frame, time.time(), t_mono

    def close(self):
        self.cap.release()

    def describe(self):
        return {"source": str(self.src), "file": self.is_file}


class LatestFrameGrabber:
    """カメラは常時読み続け、認識側には最新フレームだけを渡す(古いフレームは捨てる)。
    カメラが切れたら自動で再接続し続ける(最初に挿さっていなくてもよい)。"""

    def __init__(self, source_factory: Callable[[], FrameSource], health: Health,
                 on_open: Optional[Callable[[dict], None]] = None, max_backoff=5.0):
        self.factory, self.health, self.on_open, self.max_backoff = \
            source_factory, health, on_open, max_backoff
        self.source: Optional[FrameSource] = None
        self.cond = threading.Condition()
        self.frame, self.t_wall, self.t_mono, self.t_arrive, self.count = None, 0.0, 0.0, 0.0, 0
        self.running, self.ended = True, False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _sleep(self, sec):
        end = time.monotonic() + sec
        while self.running and time.monotonic() < end:
            time.sleep(0.05)

    def _close_source(self):
        src, self.source = self.source, None
        if src is not None:
            try:
                src.close()
            except Exception as e:
                log.warning("カメラを閉じる際のエラー(無視): %s", e)

    def _loop(self):
        backoff, none_count = 0.5, 0
        while self.running:
            if self.source is None:
                try:
                    self.source = self.factory()
                    backoff, none_count = 0.5, 0
                    log.info("カメラに接続しました")
                    if self.on_open:
                        try:
                            self.on_open(self.source.describe())
                        except Exception:
                            pass
                except Exception as e:
                    self.health.note_camera_lost(f"open: {e}")
                    log.warning("カメラに接続できません(%.1f秒後に再試行): %s", backoff, e)
                    self._sleep(backoff)
                    backoff = min(backoff * 2, self.max_backoff)
                    continue
            try:
                item = self.source.read()
            except EOFError:
                log.info("映像の終わり")
                break
            except Exception as e:
                self.health.note_camera_lost(f"read: {e}")
                log.warning("カメラの読み取りに失敗。再接続します: %s", e)
                self._close_source()
                self._sleep(backoff)
                backoff = min(backoff * 2, self.max_backoff)
                continue
            if item is None:
                none_count += 1
                if none_count >= 30:  # 取れない状態が続くなら再接続
                    self.health.note_camera_lost("no frames")
                    self._close_source()
                    none_count = 0
                continue
            none_count = 0
            frame, t_wall, t_mono = item
            with self.cond:
                self.frame, self.t_wall, self.t_mono = frame, t_wall, t_mono
                self.t_arrive = time.monotonic()
                self.count += 1
                self.cond.notify_all()
            self.health.note_frame()
        with self.cond:
            self.ended = True
            self.cond.notify_all()

    def get(self, last_count, timeout=1.0):
        """新しいフレームがあれば (count, frame, t_wall, t_mono, t_arrive)、無ければ None。"""
        with self.cond:
            if self.count <= last_count and not self.ended:
                self.cond.wait(timeout)
            if self.count <= last_count:
                return None
            return self.count, self.frame, self.t_wall, self.t_mono, self.t_arrive

    def close(self):
        self.running = False
        self.thread.join(timeout=4)
        self._close_source()


# ============================================================
# プレビュー(確認専用。認識とは独立)
# ============================================================
class SharedLatest:
    def __init__(self):
        self.lock = threading.Lock()
        self.data = None

    def set(self, frame, result):
        with self.lock:
            self.data = (frame, result)

    def get(self):
        with self.lock:
            return self.data


def draw(img, r: DetectionResult):
    for d in r.detections:
        x1, y1, x2, y2 = [int(v) for v in d.bbox]
        color = CATEGORY_COLOR.get(d.category, (200, 200, 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{d.cls_name} {d.conf:.2f} #{d.track_id}"
        if d.state:
            label += f" [{d.state}]"
        if d.motion_valid and d.speed_px_s is not None:
            label += f" v={d.speed_px_s:.0f}"
        cv2.putText(img, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    for hd in r.held:  # 直前まで見えていた物体は灰色の細線で表示
        x1, y1, x2, y2 = [int(v) for v in hd.bbox]
        cv2.rectangle(img, (x1, y1), (x2, y2), (140, 140, 140), 1)
        cv2.putText(img, f"hold #{hd.track_id}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 140, 140), 1)
    head = f"infer {r.infer_ms:.0f}ms  det {len(r.detections)}  hold {len(r.held)}"
    if r.quality_flags:
        head += "  !" + ",".join(r.quality_flags)
    cv2.putText(img, head, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return img


# ============================================================
# ハートビート(status.json / UDP)
# ============================================================
def status_loop(health: Health, stop: threading.Event, status_path: Optional[str],
                udp_target: Optional[Tuple[str, int]]):
    """1秒ごとに状態を status.json(原子的に置換)とUDPへ出す。ここが止まる = 認識プロセスが止まった、
    ということを下流が検知できる。ラズパイの温度・電圧・ディスクは④の担当なのでここには含めない。"""
    sock = None
    if udp_target:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        except Exception as e:
            log.warning("ハートビート用UDPを作れません: %s", e)
    seq, last_status, errs = 0, None, 0
    while not stop.wait(1.0):
        try:
            snap = health.snapshot()
            seq += 1
            snap["seq"], snap["t_wall"], snap["t_mono"] = seq, time.time(), time.monotonic()
            if snap["status"] != last_status:
                log.info("状態: %s -> %s", last_status, snap["status"])
                last_status = snap["status"]
            data = json.dumps(snap, ensure_ascii=False)
            if status_path:
                tmp = status_path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(data)
                os.replace(tmp, status_path)
            if sock and udp_target:
                sock.sendto(data.encode("utf-8"), udp_target)
        except Exception as e:
            errs += 1
            if _should_log(errs):
                log.error("[status] %r", e)
    if sock:
        sock.close()


# ============================================================
# 実行
# ============================================================
def handle_result(result: DetectionResult, frame=None):
    """★ここが深度プログラムとの連結点。
    認識結果が出るたびに呼ばれる。連結時はここで深度の距離を引いて
    通知(振動)の判断に渡す。今は何もしない。
    例外が出ても認識は止まらない(ログに残る)。
    ②(ログ取り)を使うときは run_app(on_result=...) でこれの代わりに差し込む。"""
    pass


def pipeline_loop(detector, grabber, stop, shared, on_result):
    last_count = 0
    errs = 0
    while not stop.is_set():
        try:
            item = grabber.get(last_count, timeout=0.5)
            if item is None:
                if grabber.ended:
                    break
                continue
            count, frame, t_wall, t_mono, t_arrive = item
            dropped = (count - last_count - 1) if last_count else 0
            last_count = count
            result = detector.detect_safe(frame, t_capture=t_wall, frame_id=count, t_mono=t_mono)
            if result is None:
                continue
            result.dropped = dropped
            result.e2e_ms = (time.monotonic() - t_arrive) * 1000.0
            detector.health.set_e2e(result.e2e_ms)
            detector.health.add_dropped(dropped)
            if shared:
                shared.set(frame, result)
            try:
                on_result(result, frame)
            except Exception as e:
                log.error("on_result で例外(認識は続行): %r", e)
        except Exception as e:  # 想定外でもスレッドを死なせない
            errs += 1
            if _should_log(errs):
                log.exception("pipeline_loop で想定外の例外(続行): %r", e)
            time.sleep(0.1)
    stop.set()


def offline_loop(detector, source, stop, shared, on_result):
    """動画ファイルを1フレームも捨てずに順に処理する(再評価用)。"""
    n = 0
    while not stop.is_set():
        try:
            item = source.read()
        except EOFError:
            break
        except Exception as e:
            log.error("動画の読み込みに失敗: %r", e)
            break
        if item is None:
            continue
        n += 1
        frame, t_wall, t_mono = item
        detector.health.note_frame()
        result = detector.detect_safe(frame, t_capture=t_wall, frame_id=n, t_mono=t_mono)
        if result is None:
            continue
        detector.health.set_e2e(result.e2e_ms)
        if shared:
            shared.set(frame, result)
        try:
            on_result(result, frame)
        except Exception as e:
            log.error("on_result で例外(続行): %r", e)
    log.info("オフライン処理が終了しました(%d フレーム)", n)
    stop.set()


def make_source(args) -> FrameSource:
    """--source の指定から入力クラスを選ぶ。新しい入力クラスを作ったらここに足す。"""
    if args.source == "realsense":
        return RealSenseColorSource(args.width, args.height, args.fps, args.exposure, args.gain)
    return CvSource(args.source)


def parse_hostport(s: str) -> Tuple[str, int]:
    host, port = s.rsplit(":", 1)
    return host, int(port)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="歩行支援: 物体認識(深度なし・ログなし)")
    ap.add_argument("--source", default="realsense", help="realsense / カメラ番号 / 動画ファイル")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--conf", type=float, default=CONF, help="新しい物体の追跡を始める信頼度")
    ap.add_argument("--conf-keep", type=float, default=CONF_KEEP, help="追跡中の物体を続ける信頼度")
    ap.add_argument("--hold-s", type=float, default=HOLD_S, help="検出が途切れても held として報告する秒数")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--exposure", type=float, default=None,
                    help="RealSenseの露出を固定する(μs)。自動露出を切る。白飛び対策の実験用")
    ap.add_argument("--gain", type=float, default=None, help="--exposure と併用するゲイン")
    ap.add_argument("--preview", action="store_true", help="確認用の映像表示(表示は約10fps、認識は待たない)")
    ap.add_argument("--offline", action="store_true", help="動画ファイルを全フレーム処理(再評価用)")
    ap.add_argument("--status-file", default="status.json", help="ハートビートの出力先")
    ap.add_argument("--no-status", action="store_true", help="status.json を出さない")
    ap.add_argument("--status-udp", default=None, metavar="HOST:PORT", help="ハートビートをUDPでも送る")
    ap.add_argument("--require-categories", default="",
                    help="カンマ区切り。これらがモデルで検出できないなら起動を中止(例: cone,crosswalk)")
    ap.add_argument("--export", action="store_true", help="yolov8n.pt を NCNN に変換して終了")
    return ap


def run_app(args, on_result: Optional[Callable] = None,
            on_ready: Optional[Callable[[ObjectDetector], None]] = None,
            on_source_open: Optional[Callable[[dict], None]] = None,
            raw_conf: Optional[float] = None,
            stop: Optional[threading.Event] = None):
    """認識を起動して、終了するまで動かす。②(ログ取り)からもここを呼べる。
      on_result(result, frame): 認識結果が出るたびに呼ばれる(省略時は handle_result)
      on_ready(detector):       detector 生成直後に1回呼ばれる
      on_source_open(info):     カメラ接続のたびに呼ばれる(解像度・fps・露出など)
      raw_conf:                 指定すると result.raw に低信頼度の検出も入る(評価用)"""
    on_result = on_result or handle_result
    setup_logging()

    # yolov8n.pt のような .pt 指定は、無ければ初回に自動ダウンロードされる(要ネット接続)
    if not os.path.exists(args.model) and not args.model.endswith(".pt"):
        raise SystemExit(f"モデルが見つかりません: {args.model}\n"
                         f"  先に `python {os.path.basename(__file__)} --export` を実行するか、"
                         f"--model yolov8n.pt を指定してください")
    if args.offline and (args.source == "realsense" or str(args.source).isdigit()):
        raise SystemExit("--offline は動画ファイルを --source に指定したときだけ使えます")

    stop = stop or threading.Event()

    # SSH切断(SIGHUP)は無視、systemd等の停止(SIGTERM)は正常終了にする。
    # Windowsには SIGHUP が無いので確認してから設定。メインスレッド以外では設定できないので失敗しても続行
    try:
        if hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, lambda signum, frame: stop.set())
    except Exception:
        pass

    detector = ObjectDetector(args.model, imgsz=args.imgsz, conf=args.conf, conf_keep=args.conf_keep,
                              raw_conf=raw_conf, hold_s=args.hold_s)
    required = [c.strip() for c in args.require_categories.split(",") if c.strip()]
    missing = [c for c in required if c not in detector.active_categories]
    if missing:
        raise SystemExit("このモデルでは検出できないカテゴリが要求されています: " + ", ".join(missing))
    if on_ready:
        try:
            on_ready(detector)
        except Exception as e:
            log.error("on_ready で例外(続行): %r", e)

    shared = SharedLatest() if args.preview else None

    threads = []
    grabber, source = None, None
    if args.offline:
        source = make_source(args)
        worker = threading.Thread(target=offline_loop,
                                  args=(detector, source, stop, shared, on_result), daemon=True)
    else:
        grabber = LatestFrameGrabber(lambda: make_source(args), detector.health, on_open=on_source_open)
        worker = threading.Thread(target=pipeline_loop,
                                  args=(detector, grabber, stop, shared, on_result), daemon=True)
    worker.start()

    if not args.no_status or args.status_udp:
        status_path = None if args.no_status else args.status_file
        udp_target = parse_hostport(args.status_udp) if args.status_udp else None
        monitor = threading.Thread(target=status_loop,
                                   args=(detector.health, stop, status_path, udp_target), daemon=True)
        monitor.start()
        threads.append(monitor)

    log.info("開始(終了: Ctrl+C、プレビュー中は q)")
    try:
        use_preview = args.preview
        while not stop.is_set() and worker.is_alive():
            if use_preview:
                try:
                    snap = shared.get()
                    if snap is not None:
                        frame, res = snap
                        cv2.imshow("object detection (q: quit)", draw(frame.copy(), res))
                    if cv2.waitKey(100) & 0xFF == ord("q"):
                        stop.set()
                except Exception as e:  # 表示側が壊れても認識は止めない
                    log.warning("[preview] 無効化: %s", e)
                    use_preview = False
            else:
                time.sleep(0.2)
    except KeyboardInterrupt:
        stop.set()
    finally:
        stop.set()
        worker.join(timeout=3)
        for t in threads:
            t.join(timeout=3)
        if grabber:
            grabber.close()
        if source:
            try:
                source.close()
            except Exception:
                pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
    return detector


def main():
    args = build_parser().parse_args()
    if args.export:
        from ultralytics import YOLO
        YOLO("yolov8n.pt").export(format="ncnn", imgsz=args.imgsz)
        print("変換完了: yolov8n_ncnn_model/")
        return
    run_app(args)


if __name__ == "__main__":
    main()
