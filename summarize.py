#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
 summarize.py  ―  1セッションの数値をまとめる（発表・報告用）
 視覚障害者向け歩行支援システム / IoT・AI チームB

   python summarize.py                 一番新しいセッション
   python summarize.py 20261201-153000-pi

 出すもの（あるファイルだけ）
   yolo.jsonl  処理fps・推論時間・遅延・ドロップ・深度欠損率・検出数
   sys.jsonl   CPU温度・周波数・スロットリング/電圧低下の有無・CPU使用率
   dist.jsonl  真の距離ごとの誤差（平均・最大）とσ
   gt.jsonl    試行ごとの簡易な再現率（その試行で正解クラスが conf_op 以上で出たフレームの割合）
 結果は画面と logs/<session_id>/summary.txt に出す。
 TP/FP/FN の厳密な突き合わせ（枠の位置まで見る）は別途行う。
============================================================
"""
from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGDIR = HERE / "logs"


def load(p: Path):
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def pctl(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def fmt(v, nd=1, unit=""):
    return "—" if v is None else f"{v:.{nd}f}{unit}"


def stats_line(name, xs, nd=1, unit=""):
    xs = [x for x in xs if x is not None]
    if not xs:
        return f"  {name}: —"
    return (f"  {name}: 平均 {fmt(st.mean(xs), nd, unit)}  中央値 {fmt(st.median(xs), nd, unit)}"
            f"  95%点 {fmt(pctl(xs, .95), nd, unit)}  最大 {fmt(max(xs), nd, unit)}")


def main() -> int:
    if len(sys.argv) > 1:
        sid = sys.argv[1]
    else:
        ds = sorted(d.name for d in LOGDIR.iterdir() if d.is_dir()) if LOGDIR.exists() else []
        if not ds:
            print("logs/ にセッションがありません")
            return 1
        sid = ds[-1]
    d = LOGDIR / sid
    sess = json.loads((d / "session.json").read_text(encoding="utf-8")) \
        if (d / "session.json").exists() else {}
    L = [f"セッション {sid}  ({sess.get('program')})",
         f"  入力 {sess.get('input')}  解像度 {sess.get('color_res')}  fps設定 {sess.get('fps')}"
         f"  モデル {sess.get('model')} ({sess.get('backend')}, imgsz {sess.get('imgsz')})",
         f"  場所 {sess.get('place')}  照明 {sess.get('light_source')}  lux {sess.get('lux')}"
         f"  カメラ高さ {sess.get('cam_height_m')} m  角度 {sess.get('cam_pitch_deg')}°"
         f" (IMU {sess.get('cam_pitch_imu_deg')}°)"]

    y = load(d / "yolo.jsonl")
    if y:
        dts = [r["dt_ms"] for r in y if r.get("dt_ms")]
        dur = (y[-1]["t_mono_ns"] - y[0]["t_mono_ns"]) / 1e9 if len(y) > 1 else None
        fps = (len(y) - 1) / dur if dur else None
        drops = [r.get("dropped") for r in y if r.get("dropped") is not None]
        conf_op = sess.get("conf_op", 0.45)
        ndet = [sum(1 for x in r["dets"] if x["conf"] >= conf_op) for r in y]
        L += ["", f"[① 物体認識] {len(y)} フレーム / {fmt(dur, 1, ' 秒')}",
              f"  処理 fps: {fmt(fps, 2)}（フレーム間隔の中央値から {fmt(1000 / st.median(dts) if dts else None, 2)}）",
              stats_line("フレーム間隔 dt", dts, 1, " ms"),
              stats_line("推論 infer", [r.get("infer_ms") for r in y], 1, " ms"),
              stats_line("取得〜記録 total", [r.get("total_ms") for r in y], 1, " ms"),
              f"  ドロップ: 合計 {sum(drops) if drops else '—'} 枚"
              f"（カメラ側で処理しきれず捨てたフレーム）",
              stats_line("深度の欠損率(画面全体)", [r.get("depth_invalid_ratio") * 100
                                             if r.get("depth_invalid_ratio") is not None else None
                                             for r in y], 1, " %"),
              stats_line(f"検出数(conf≥{conf_op})", ndet, 2),
              stats_line("揺れ gyro", [r.get("gyro_dps") for r in y], 1, " °/s")]
        cls_n = defaultdict(int)
        for r in y:
            for x in r["dets"]:
                if x["conf"] >= conf_op:
                    cls_n[x["cls"]] += 1
        if cls_n:
            L.append("  クラス別の検出回数: " + ", ".join(
                f"{k} {v}" for k, v in sorted(cls_n.items(), key=lambda kv: -kv[1])))

        gts = load(d / "gt.jsonl")
        if gts:
            L.append("  試行ごとの簡易再現率（正解クラスが出たフレームの割合）:")
            for g in gts:
                fr = [r for r in y if r.get("trial_id") == g.get("trial_id")]
                for o in g.get("objects", []):
                    hit = sum(1 for r in fr if any(x["cls"] == o["cls"] and x["conf"] >= conf_op
                                                   for x in r["dets"]))
                    L.append(f"    試行{g['trial_id']} {o['cls']} {o.get('true_m')}m {o.get('dir')}: "
                             f"{hit}/{len(fr)} フレーム"
                             + (f" ({hit / len(fr) * 100:.0f}%)" if fr else ""))

    s = load(d / "sys.jsonl")
    if s:
        th = [r.get("throttled") or {} for r in s]
        L += ["", f"[④ ラズパイ状態] {len(s)} 行",
              stats_line("CPU温度", [r.get("cpu_temp_c") for r in s], 1, " ℃"),
              stats_line("CPU周波数", [r.get("arm_freq_mhz") for r in s], 0, " MHz"),
              stats_line("推論プロセスのCPU", [r.get("proc_cpu_pct") for r in s], 0, " %(1コア=100)"),
              stats_line("メモリ使用", [r.get("mem_used_mb") for r in s], 0, " MB"),
              f"  電圧低下(測定中): {sum(1 for t in th if t.get('undervolt_now'))} 秒"
              f" / 起動後に一度でも: {'あり' if any(t.get('undervolt_ever') for t in th) else 'なし'}",
              f"  スロットリング(測定中): {sum(1 for t in th if t.get('throttled_now'))} 秒"
              f" / 周波数制限: {sum(1 for t in th if t.get('freq_capped_now'))} 秒"]

    di = load(d / "dist.jsonl")
    if di:
        L += ["", f"[⑤ 距離精度] {len(di)} 測定"]
        by = defaultdict(list)
        for r in di:
            by[(r.get("true_m"), r.get("material"))].append(r)
        L.append("  真の距離  素材        回数  誤差の平均   |誤差|最大  σ(フレーム間)  欠損")
        for (tm, mat), rs in sorted(by.items(), key=lambda kv: (kv[0][0] or 0, str(kv[0][1]))):
            errs = [r["err_m"] for r in rs if r.get("err_m") is not None]
            sds = [r["z_std_m"] for r in rs if r.get("z_std_m") is not None]
            invs = [r["invalid_ratio"] for r in rs if r.get("invalid_ratio") is not None]
            L.append(f"  {fmt(tm, 2, ' m'):>8}  {str(mat)[:10]:10}  {len(rs):3d}  "
                     f"{fmt(st.mean(errs) * 100 if errs else None, 1, ' cm'):>9}  "
                     f"{fmt(max(abs(e) for e in errs) * 100 if errs else None, 1, ' cm'):>9}  "
                     f"{fmt(st.mean(sds) * 1000 if sds else None, 1, ' mm'):>10}  "
                     f"{fmt(st.mean(invs) * 100 if invs else None, 0, '%'):>5}")

    ev = load(d / "events.jsonl")
    if ev:
        k = defaultdict(int)
        for e in ev:
            k[e.get("kind")] += 1
        L += ["", "[メモ] " + ", ".join(f"{a} {b}件" for a, b in k.items())]

    text = "\n".join(L)
    print(text)
    (d / "summary.txt").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
