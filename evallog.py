#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
 evallog.py  ―  ② ログ取りの共通部品
 視覚障害者向け歩行支援システム / IoT・AI チームB

 単独では動かさない。①yolo_eval / ③障害物検知 / ⑤dist_probe から
 import して使う。ここに「全ファイル共通の決まりごと」を集める。

   ・セッションの作成（session_id、logs/<session_id>/、session.json）
   ・手入力の画面（前回の値が初期値。Enter で確定）
   ・JSON Lines の書き出し（1行1件、UTF-8、1行ごとに flush）
   ・カメラの入力（実機 / .bag / 擬似）と、カメラ設定の自動取得
   ・測定中のキー入力（events.jsonl・試行の区切り）
   ・正解ラベル gt.jsonl の入力

 ログの基本ルール
   ・キー名に単位を付ける（_m, _ms, _c, _px, _dps …）
   ・取れなかった値は null。0 で埋めない
   ・時刻は t_mono_ns（time.monotonic_ns()）と t_wall（ISO 8601）の2つ
   ・すべての行に session_id を入れる
============================================================
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SCHEMA_VERSION = "1.0"
HERE = Path(__file__).resolve().parent
DEFAULT_LOGDIR = HERE / "logs"
LAST_INPUTS = "last_inputs.json"      # 手入力の前回値（logs/ 直下）

# カメラの既定値。ラズパイ・PC録画・⑤で必ず同じ値にする（引数で変えたら session.json に残る）
DEF_W, DEF_H, DEF_FPS = 424, 240, 30


# ══════════════════════════════════════════════════════════
# 時刻・ID
# ══════════════════════════════════════════════════════════

def now_wall() -> str:
    """ローカル時刻の ISO 8601（タイムゾーン付き、ミリ秒まで）。"""
    return _dt.datetime.now().astimezone().isoformat(timespec="milliseconds")


def mono_ns() -> int:
    return time.monotonic_ns()


def is_raspberry_pi() -> bool:
    try:
        return "raspberry pi" in Path("/proc/device-tree/model").read_text(
            errors="ignore").lower()
    except OSError:
        return False


def new_session_id(host_tag: str | None = None) -> str:
    """例: 20261127-153000-pi"""
    tag = host_tag or ("pi" if is_raspberry_pi() else "pc")
    return time.strftime("%Y%m%d-%H%M%S-") + tag


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=HERE, capture_output=True, text=True, timeout=3)
        if out.returncode != 0:
            return None
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=HERE,
                               capture_output=True, text=True, timeout=3)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


def file_sha1(path: str | Path) -> str | None:
    """git が無い環境でも「どの版で測ったか」が分かるように、プログラム本体のハッシュも残す。"""
    try:
        return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]
    except OSError:
        return None


# ══════════════════════════════════════════════════════════
# JSON Lines
# ══════════════════════════════════════════════════════════

def _clean(v):
    """NaN / inf / numpy 型を JSON に書ける形にする。取れない値は null。"""
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.ndarray):
        return [_clean(x) for x in v.tolist()]
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def r(v, nd=3):
    """丸め。None はそのまま。"""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, nd)


class JsonlWriter:
    """1行1件・UTF-8・1行ごとに flush。途中で電源が落ちてもそこまでは残る。"""

    def __init__(self, path: Path, session_id: str):
        self.path = Path(path)
        self.session_id = session_id
        self.f = open(self.path, "a", encoding="utf-8", newline="\n")
        self.n = 0

    def write(self, rec: dict, stamp: bool = True):
        row = {"session_id": self.session_id}
        if stamp:
            row["t_mono_ns"] = mono_ns()
            row["t_wall"] = now_wall()
        row.update(rec)
        self.f.write(json.dumps(_clean(row), ensure_ascii=False) + "\n")
        self.f.flush()
        self.n += 1

    def close(self):
        try:
            self.f.close()
        except OSError:
            pass


# ══════════════════════════════════════════════════════════
# 手入力（前回値が初期値。Enter で確定）
# ══════════════════════════════════════════════════════════

LIGHT_SOURCES = ["晴天直射", "曇天", "日陰", "夕方", "夜の街灯", "夜の暗所",
                 "LED", "蛍光灯", "混在"]
LIGHT_DIRS = ["順光", "逆光", "横", "なし"]
WEATHERS = ["晴", "曇", "雨", "雪"]

# (キー, 質問, 種類, 選択肢)   種類: str / float / bool / choice
MANUAL_FIELDS = [
    ("operator",         "測定者",                         "str",   None),
    ("purpose",          "実験の目的（1行）",               "str",   None),
    ("cam_height_m",     "カメラの高さ [m]（床からレンズ中心）", "float", None),
    ("cam_pitch_deg",    "カメラの下向き角度 [度]（分度器などで）", "float", None),
    ("cam_heading",      "カメラの向き（方角。例: 北, 南東）",  "str",   None),
    ("place",            "場所",                           "choice", ["indoor", "outdoor"]),
    ("weather",          "天気（屋外のみ）",                 "choice", WEATHERS),
    ("road_wet",         "路面は濡れているか（屋外のみ）",     "bool",  None),
    ("light_source",     "照明",                           "choice", LIGHT_SOURCES),
    ("light_dir",        "光の向き",                        "choice", LIGHT_DIRS),
    ("lux",              "照度 [lux]（照度計・スマホアプリ。無ければ空欄）", "float", None),
    ("road_surface",     "路面の種類（例: タイル, アスファルト, 点字ブロック）", "str", None),
    ("subject_motion",   "被写体の動き",                     "choice", ["静止", "移動", "混在"]),
    ("subject_material", "被写体の素材（例: 布, 金属, 黒い物, ガラス）", "str", None),
    ("subject_size",     "被写体の大きさ（例: 人, 60cmの箱）",  "str",   None),
    ("white_cane",       "白杖を持っているか",                "bool",  None),
    ("net_mode",         "通信モード",                       "choice", ["offline", "wifi"]),
    ("ambient_temp_c",   "気温 [℃]",                        "float", None),
    ("case_fan",         "ケースのファンを回しているか",        "bool",  None),
    ("battery_start",    "開始時のバッテリーLED点灯数",        "float", None),
    ("usb_mah_start",    "開始時のUSBテスター値 [mAh]（無ければ空欄）", "float", None),
    ("memo",             "メモ（自由記入）",                  "str",   None),
]
OUTDOOR_ONLY = {"weather", "road_wet"}
END_FIELDS = [
    ("battery_end",   "終了時のバッテリーLED点灯数",          "float", None),
    ("usb_mah_end",   "終了時のUSBテスター値 [mAh]（無ければ空欄）", "float", None),
]


def _fmt_default(v):
    if v is None:
        return "空欄"
    if isinstance(v, bool):
        return "y" if v else "n"
    return str(v)


def _ask_one(key, q, kind, choices, default):
    """1項目を聞く。Enter=前回値、'-'=空欄(null)。"""
    while True:
        if kind == "choice":
            opts = "  ".join(f"{i + 1}:{c}" for i, c in enumerate(choices))
            prompt = f"  {q}\n      {opts}\n      [{_fmt_default(default)}] > "
        elif kind == "bool":
            prompt = f"  {q} (y/n) [{_fmt_default(default)}] > "
        else:
            prompt = f"  {q} [{_fmt_default(default)}] > "
        try:
            s = input(prompt).strip()
        except EOFError:
            return default
        if s == "":
            return default
        if s == "-":
            return None
        if kind == "str":
            return s
        if kind == "float":
            try:
                return float(s)
            except ValueError:
                print("    数字で入れてください（空欄にするなら -）")
                continue
        if kind == "bool":
            if s.lower() in ("y", "yes", "1", "はい", "有", "あり"):
                return True
            if s.lower() in ("n", "no", "0", "いいえ", "無", "なし"):
                return False
            print("    y か n で入れてください")
            continue
        if kind == "choice":
            if s.isdigit() and 1 <= int(s) <= len(choices):
                return choices[int(s) - 1]
            if s in choices:
                return s
            print("    番号で選んでください")
            continue


def _load_last(logdir: Path) -> dict:
    try:
        return json.loads((logdir / LAST_INPUTS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_last(logdir: Path, vals: dict):
    last = _load_last(logdir)
    last.update(vals)
    (logdir / LAST_INPUTS).write_text(
        json.dumps(last, ensure_ascii=False, indent=2), encoding="utf-8")


def ask_manual(logdir: Path, reuse: bool = False) -> dict:
    """セッション開始時の手入力。reuse=True なら前回値をそのまま使う（確認だけ表示）。"""
    last = _load_last(logdir)
    vals = {}
    if reuse and last:
        print("\n[手入力] 前回の値をそのまま使います（--reuse）")
        for key, q, *_ in MANUAL_FIELDS:
            vals[key] = last.get(key)
            print(f"  {q}: {_fmt_default(vals[key])}")
    else:
        print("\n[手入力] Enter=前回の値のまま / '-'=空欄 / 選択肢は番号")
        for key, q, kind, choices in MANUAL_FIELDS:
            if key in OUTDOOR_ONLY and vals.get("place") != "outdoor":
                vals[key] = None
                continue
            vals[key] = _ask_one(key, q, kind, choices, last.get(key))
    if vals.get("place") != "outdoor":
        vals["weather"] = None
        vals["road_wet"] = None
    _save_last(logdir, vals)
    return vals


def ask_end(logdir: Path) -> dict:
    last = _load_last(logdir)
    print("\n[終了時の手入力]")
    vals = {k: _ask_one(k, q, kind, ch, last.get(k)) for k, q, kind, ch in END_FIELDS}
    _save_last(logdir, vals)
    return vals


# ══════════════════════════════════════════════════════════
# セッション
# ══════════════════════════════════════════════════════════

class Session:
    """logs/<session_id>/ を作り、session.json とログファイルを管理する。"""

    def __init__(self, program: str, logdir: Path | str = DEFAULT_LOGDIR,
                 session_id: str | None = None, program_path: str | None = None):
        self.logdir = Path(logdir)
        self.logdir.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id or new_session_id()
        self.dir = self.logdir / self.session_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.program = program
        self.meta = {
            "schema_version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "program": program,
            "git_commit": git_commit(),
            "program_sha1": file_sha1(program_path) if program_path else None,
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "t_start_wall": now_wall(),
            "t_start_mono_ns": mono_ns(),
        }
        self._writers: dict[str, JsonlWriter] = {}

    def writer(self, name: str) -> JsonlWriter:
        """例: session.writer("yolo") → logs/<sid>/yolo.jsonl"""
        if name not in self._writers:
            self._writers[name] = JsonlWriter(self.dir / f"{name}.jsonl",
                                              self.session_id)
        return self._writers[name]

    def update(self, **kv):
        self.meta.update(kv)
        self.save()

    def save(self):
        p = self.dir / "session.json"
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(_clean(self.meta), ensure_ascii=False, indent=2),
                       encoding="utf-8")
        os.replace(tmp, p)

    def close(self, ask_battery: bool = True):
        if ask_battery:
            try:
                self.meta.update(ask_end(self.logdir))
            except KeyboardInterrupt:
                pass
        self.meta["t_end_wall"] = now_wall()
        self.meta["t_end_mono_ns"] = mono_ns()
        self.meta["lines"] = {k: w.n for k, w in self._writers.items()}
        self.save()
        for w in self._writers.values():
            w.close()
        print(f"\n[log] 保存先: {self.dir}")


def add_common_args(ap):
    """①③⑤で共通の引数。"""
    g = ap.add_argument_group("入力（どれか1つ。無指定なら実機カメラ）")
    g.add_argument("--bag", help="録画した .bag を入力にする")
    g.add_argument("--mock", action="store_true", help="擬似フレーム（配線確認用）")
    c = ap.add_argument_group("カメラ設定（ラズパイ・PC録画・⑤で同じにする）")
    c.add_argument("--width", type=int, default=DEF_W)
    c.add_argument("--height", type=int, default=DEF_H)
    c.add_argument("--fps", type=int, default=DEF_FPS)
    c.add_argument("--preset", default=None,
                   help="visual_preset 名（例: Default, High Accuracy）。無指定なら変更しない")
    c.add_argument("--emitter", type=int, choices=[0, 1], default=None,
                   help="IR エミッタ 1=ON 0=OFF。無指定なら変更しない")
    c.add_argument("--no-imu", action="store_true",
                   help="IMU を使わない（D435 や、IMU で落ちるとき）")
    s = ap.add_argument_group("ログ")
    s.add_argument("--logdir", default=str(DEFAULT_LOGDIR))
    s.add_argument("--reuse", action="store_true",
                   help="手入力をすべて前回値で確定する")
    s.add_argument("--show", action="store_true", help="映像ウィンドウを出す")
    return ap


# ══════════════════════════════════════════════════════════
# カメラ
# ══════════════════════════════════════════════════════════

class Frame:
    """1フレーム分。color/depth は numpy、depth は [m] の float32（欠損は 0）。"""
    __slots__ = ("color", "depth", "frame_no", "cap_ms", "gyro_dps",
                 "accel", "t_mono_ns", "t_wall", "dev_ts_ms")

    def __init__(self, color, depth, frame_no, cap_ms, gyro_dps=None,
                 accel=None, dev_ts_ms=None):
        self.color = color
        self.depth = depth
        self.frame_no = frame_no
        self.cap_ms = cap_ms
        self.gyro_dps = gyro_dps
        self.accel = accel
        self.dev_ts_ms = dev_ts_ms
        self.t_mono_ns = mono_ns()
        self.t_wall = now_wall()


def _opt(sensor, rs, name):
    try:
        o = getattr(rs.option, name)
        if sensor.supports(o):
            return float(sensor.get_option(o))
    except Exception:
        pass
    return None


class CameraSource:
    """RealSense の実機 / .bag。①③⑤とPC録画で同じものを使う。

    record_to を指定すると、表示しながら .bag に録画する（PC用）。
    """

    def __init__(self, width=DEF_W, height=DEF_H, fps=DEF_FPS, bag=None,
                 use_imu=True, preset=None, emitter=None, record_to=None):
        import pyrealsense2 as rs
        self.rs = rs
        self.bag = bag
        self.req = dict(width=width, height=height, fps=fps)
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        if bag:
            cfg.enable_device_from_file(str(bag), repeat_playback=False)
        else:
            cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
            cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
            if use_imu:
                # このD435iが受け付けるのは accel 100/200、gyro 200/400（実機で確認済みの値）
                cfg.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, 100)
                cfg.enable_stream(rs.stream.gyro, rs.format.motion_xyz32f, 200)
            if record_to:
                cfg.enable_record_to_file(str(record_to))
        self.profile = self.pipeline.start(cfg)
        dev = self.profile.get_device()
        if bag:
            pb = dev.as_playback()
            pb.set_real_time(False)       # 全フレームを順に処理する（取りこぼさない）
            self.playback = pb
        else:
            self.playback = None
        self.depth_sensor = dev.first_depth_sensor()
        if not bag:
            if preset is not None:
                self._set_preset(preset)
            if emitter is not None:
                try:
                    self.depth_sensor.set_option(rs.option.emitter_enabled, float(emitter))
                except Exception as e:
                    print(f"[cam] emitter を設定できません: {e}", file=sys.stderr)
        self.depth_scale = self.depth_sensor.get_depth_scale()
        self.align = rs.align(rs.stream.color)
        vs = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        self.intrin = vs.get_intrinsics()
        self.width, self.height = vs.width(), vs.height()
        self.has_depth = True
        self.has_imu = any(s.stream_type() in (rs.stream.gyro, rs.stream.accel)
                           for s in self.profile.get_streams())
        self.last_no = None
        self.dropped_total = 0
        self.ended = False

    def _set_preset(self, name):
        rs = self.rs
        s = self.depth_sensor
        try:
            rng = s.get_option_range(rs.option.visual_preset)
            for i in range(int(rng.min), int(rng.max) + 1):
                if s.get_option_value_description(rs.option.visual_preset, i) == name:
                    s.set_option(rs.option.visual_preset, i)
                    return
            print(f"[cam] preset '{name}' がありません", file=sys.stderr)
        except Exception as e:
            print(f"[cam] preset を設定できません: {e}", file=sys.stderr)

    def info(self) -> dict:
        """session.json に入れるカメラ設定。取れないものは null。"""
        rs = self.rs
        dev = self.profile.get_device()

        def ci(name):
            try:
                k = getattr(rs.camera_info, name)
                return dev.get_info(k) if dev.supports(k) else None
            except Exception:
                return None

        def res(stream):
            try:
                v = self.profile.get_stream(stream).as_video_stream_profile()
                return [v.width(), v.height()]
            except Exception:
                return None

        color_sensor = None
        try:
            color_sensor = dev.first_color_sensor()
        except Exception:
            pass
        preset = None
        try:
            pv = self.depth_sensor.get_option(rs.option.visual_preset)
            preset = self.depth_sensor.get_option_value_description(
                rs.option.visual_preset, pv)
        except Exception:
            pass
        try:
            fps = self.profile.get_stream(rs.stream.color).fps()
        except Exception:
            fps = None
        emitter = _opt(self.depth_sensor, rs, "emitter_enabled")
        return {
            "input": str(self.bag) if self.bag else "live",
            "camera_name": ci("name"),
            "serial": ci("serial_number"),
            "firmware": ci("firmware_version"),
            "usb_type": ci("usb_type_descriptor"),
            "color_res": res(rs.stream.color),
            "depth_res": res(rs.stream.depth),
            "fps": fps,
            "exposure": {
                "depth_auto": _opt(self.depth_sensor, rs, "enable_auto_exposure"),
                "depth_us": _opt(self.depth_sensor, rs, "exposure"),
                "color_auto": _opt(color_sensor, rs, "enable_auto_exposure") if color_sensor else None,
                "color_us": _opt(color_sensor, rs, "exposure") if color_sensor else None,
            },
            "gain": {
                "depth": _opt(self.depth_sensor, rs, "gain"),
                "color": _opt(color_sensor, rs, "gain") if color_sensor else None,
            },
            "emitter": None if emitter is None else bool(emitter),
            "laser_power": _opt(self.depth_sensor, rs, "laser_power"),
            "visual_preset": preset,
            "filters": [],            # 後処理フィルタは使っていない（使ったらここに名前を足す）
            "align": "depth_to_color",
            "depth_scale": self.depth_scale,
            "intrinsics": {"fx": self.intrin.fx, "fy": self.intrin.fy,
                           "ppx": self.intrin.ppx, "ppy": self.intrin.ppy},
            "imu": self.has_imu,
        }

    def read(self) -> Frame | None:
        """1フレーム。.bag を最後まで読んだら None（self.ended=True）。"""
        rs = self.rs
        t0 = time.perf_counter()
        gyro = accel = None
        # IMU を有効にすると、映像を含まない組（IMUだけ）が届くことがある。映像が来るまで回す
        for _ in range(1000):
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms=5000)
            except RuntimeError:
                if self.playback is not None:
                    self.ended = True
                    return None
                raise
            g = frames.first_or_default(rs.stream.gyro)
            if g:
                m = g.as_motion_frame().get_motion_data()
                gyro = math.degrees(math.sqrt(m.x * m.x + m.y * m.y + m.z * m.z))
            a = frames.first_or_default(rs.stream.accel)
            if a:
                m = a.as_motion_frame().get_motion_data()
                accel = (m.x, m.y, m.z)
            if frames.get_color_frame() and frames.get_depth_frame():
                break
        else:
            return None
        frames = self.align.process(frames)
        c = frames.get_color_frame()
        d = frames.get_depth_frame()
        if not c or not d:
            return None
        color = np.asanyarray(c.get_data()).copy()
        depth = np.asanyarray(d.get_data()).astype(np.float32) * self.depth_scale
        no = int(c.get_frame_number())
        cap_ms = (time.perf_counter() - t0) * 1000.0
        f = Frame(color, depth, no, cap_ms, gyro, accel, c.get_timestamp())
        return f

    def stop(self):
        try:
            self.pipeline.stop()
        except Exception:
            pass


class MockSource:
    """カメラが無い環境で、ログの形とキー操作だけ確かめるための擬似入力。"""

    def __init__(self, width=DEF_W, height=DEF_H, fps=DEF_FPS, n_frames=None, **_):
        self.width, self.height, self.fps = width, height, fps
        self.no = 0
        self.n_frames = n_frames
        self.has_depth = True
        self.has_imu = False
        self.ended = False
        self.depth_scale = 0.001
        self.intrin = None
        self._t = time.perf_counter()
        rng = np.random.default_rng(0)
        self._noise = rng

    def info(self):
        return {"input": "mock", "color_res": [self.width, self.height],
                "depth_res": [self.width, self.height], "fps": self.fps,
                "serial": None, "firmware": None, "usb_type": None,
                "exposure": None, "gain": None, "emitter": None,
                "laser_power": None, "visual_preset": None, "filters": [],
                "align": None, "depth_scale": self.depth_scale, "imu": False}

    def read(self):
        if self.n_frames is not None and self.no >= self.n_frames:
            self.ended = True
            return None
        t0 = time.perf_counter()
        wait = 1.0 / self.fps - (t0 - self._t)
        if wait > 0:
            time.sleep(wait)
        self._t = time.perf_counter()
        self.no += 1
        h, w = self.height, self.width
        color = np.full((h, w, 3), 90, np.uint8)
        depth = np.full((h, w), 2.0, np.float32)
        depth += self._noise.normal(0, 0.01, (h, w)).astype(np.float32)
        depth[: h // 6] = 0.0              # 上の方は欠損（空など）の想定
        return Frame(color, depth, self.no, (time.perf_counter() - t0) * 1000.0)

    def stop(self):
        pass


def open_source(args, record_to=None):
    """引数から入力を選ぶ。"""
    if getattr(args, "mock", False):
        return MockSource(args.width, args.height, args.fps,
                          n_frames=getattr(args, "mock_frames", None))
    return CameraSource(args.width, args.height, args.fps, bag=args.bag,
                        use_imu=not args.no_imu, preset=args.preset,
                        emitter=args.emitter, record_to=record_to)


def cam_pitch_from_accel(src, n=30) -> float | None:
    """IMU の重力方向からカメラの下向き角度[度]を出す（下向きが正）。

    RealSense の座標は x右・y下・z前。水平に置くと加速度は (0, -9.8, 0) 付近。
    下に θ 傾けると (0, -g·cosθ, -g·sinθ) になるので θ = atan2(-az, -ay)。
    符号は手順書の「起動確認」で、下に向けて正になることを必ず確かめる。
    """
    if not getattr(src, "has_imu", False):
        return None
    acc = []
    for _ in range(n * 2):
        f = src.read()
        if f is None:
            break
        if f.accel is not None:
            acc.append(f.accel)
        if len(acc) >= n:
            break
    if not acc:
        return None
    ax, ay, az = np.mean(np.array(acc), axis=0)
    return math.degrees(math.atan2(-az, -ay))


# ══════════════════════════════════════════════════════════
# 深度のちょっとした計算（①③⑤で共通）
# ══════════════════════════════════════════════════════════

def invalid_ratio(depth: np.ndarray | None) -> float | None:
    """深度の欠損率（0 の割合）。"""
    if depth is None or depth.size == 0:
        return None
    return float(np.count_nonzero(depth <= 0) / depth.size)


def roi_stats(depth: np.ndarray, x1, y1, x2, y2):
    """矩形内の (中央値, 標準偏差, 欠損率)。有効画素が無ければ中央値・σは None。"""
    h, w = depth.shape[:2]
    x1, x2 = max(0, int(x1)), min(w, int(math.ceil(x2)))
    y1, y2 = max(0, int(y1)), min(h, int(math.ceil(y2)))
    if x2 <= x1 or y2 <= y1:
        return None, None, None
    patch = depth[y1:y2, x1:x2].ravel()
    valid = patch[patch > 0]
    inv = 1.0 - valid.size / patch.size
    if valid.size == 0:
        return None, None, inv
    return float(np.median(valid)), float(np.std(valid)), inv


# ══════════════════════════════════════════════════════════
# 測定中のキー入力
# ══════════════════════════════════════════════════════════

class KeyReader:
    """画面があれば OpenCV のキー、無ければ端末のキーを1文字ずつ読む（ブロックしない）。

    ラズパイを画面なし（SSH）で動かしても、端末で f / m / q などが押せる。
    """

    def __init__(self, use_cv=False):
        self.use_cv = use_cv
        self._old = None
        if not use_cv and sys.stdin.isatty() and os.name == "posix":
            import termios
            import tty
            self._termios = termios
            self._old = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())

    def get(self, cv_wait_ms=1) -> str | None:
        if self.use_cv:
            import cv2
            k = cv2.waitKey(cv_wait_ms) & 0xFF
            return None if k == 255 else chr(k)
        if os.name == "nt":
            import msvcrt
            if msvcrt.kbhit():
                return msvcrt.getwch()
            return None
        if not sys.stdin.isatty():
            return None
        import select
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1)
        return None

    def pause(self):
        """input() を使う前に端末を元に戻す。"""
        if self._old is not None:
            self._termios.tcsetattr(sys.stdin, self._termios.TCSADRAIN, self._old)

    def resume(self):
        if self._old is not None:
            import tty
            tty.setcbreak(sys.stdin.fileno())

    def close(self):
        self.pause()


EVENT_KEYS = {"f": "false_pos", "m": "miss", "o": "other"}


def ask_gt_objects() -> list[dict]:
    """試行の正解（写っていた物）を聞く。cls を空欄で終わり。"""
    print("  写っていた物を1つずつ入れてください（cls を空欄で終わり）")
    print("  cls は COCO の英語名（person, bicycle, car, chair …）")
    objs = []
    while True:
        try:
            cls = input(f"    [{len(objs) + 1}] cls > ").strip()
            if not cls:
                break
            tm = input("        巻尺の距離 true_m [m] > ").strip()
            d = input("        方向 dir (L/C/R) > ").strip().upper() or None
            mv = input("        動いていたか moving (y/n) > ").strip().lower()
            mat = input("        素材 material（空欄可） > ").strip() or None
        except EOFError:
            break
        try:
            true_m = float(tm) if tm else None
        except ValueError:
            true_m = None
        objs.append({"cls": cls, "true_m": true_m,
                     "dir": d if d in ("L", "C", "R") else None,
                     "moving": mv.startswith("y") if mv else None,
                     "material": mat})
    return objs


class TrialMarker:
    """t キーで試行の開始/終了を区切り、終了時に gt.jsonl へ正解を書く。

    trial_id はセッション内の通し番号（1, 2, 3 …）。試行の外は null。
    """

    def __init__(self, session: Session, keys: KeyReader | None):
        self.session = session
        self.keys = keys
        self.trial_id = None
        self.next_id = 1
        self.start = None

    def toggle(self, frame: Frame | None):
        if self.trial_id is None:
            self.trial_id = self.next_id
            self.next_id += 1
            self.start = (mono_ns(), now_wall(), frame.frame_no if frame else None)
            print(f"\n[trial] 試行 {self.trial_id} を開始（もう一度 t で終了）")
            return
        tid = self.trial_id
        self.trial_id = None
        end = (mono_ns(), now_wall(), frame.frame_no if frame else None)
        print(f"\n[trial] 試行 {tid} を終了。正解を入力します")
        if self.keys:
            self.keys.pause()
        try:
            objs = ask_gt_objects()
        except KeyboardInterrupt:
            objs = []
        if self.keys:
            self.keys.resume()
        self.session.writer("gt").write({
            "trial_id": tid,
            "t_start": self.start[1], "t_end": end[1],
            "t_start_mono_ns": self.start[0], "t_end_mono_ns": end[0],
            "frame_start": self.start[2], "frame_end": end[2],
            "objects": objs,
        }, stamp=False)
        print(f"[trial] 試行 {tid} の正解を gt.jsonl に書きました\n")


def load_bag_gt(bag: str | None) -> list[dict]:
    """.bag の横にある <bag>.gt.jsonl（record_bag.py が書く）を読む。"""
    if not bag:
        return []
    p = Path(str(bag) + ".gt.jsonl")
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def trial_of(frame_no, gts: list[dict]):
    for g in gts:
        a, b = g.get("frame_start"), g.get("frame_end")
        if a is not None and b is not None and a <= frame_no <= b:
            return g.get("trial_id")
    return None


def start_sysmon(session: Session, pid: int | None = None):
    """④ sys_monitor.py を別プロセスで起動する。戻り値は Popen（終了時に terminate）。"""
    cmd = [sys.executable, str(HERE / "sys_monitor.py"),
           "--session", session.session_id, "--logdir", str(session.logdir),
           "--pid", str(pid or os.getpid())]
    try:
        return subprocess.Popen(cmd, stdin=subprocess.DEVNULL)
    except OSError as e:
        print(f"[sysmon] 起動できません: {e}", file=sys.stderr)
        return None
