#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
 dist_probe.py  ―  ⑤ 距離精度（クリックした点の距離 vs 巻尺）
 視覚障害者向け歩行支援システム / IoT・AI チームB

 単独で動かす（①③と同時には動かせない。カメラは1つのプログラムしか掴めないため）。
 PCで動かしてよい。カメラ設定はラズパイと同じにする（既定値が同じになっている）。

 画面は左がカラー、右が深度。どちらをクリックしてもよい（深度はカラーに合わせてある）。
 クリックすると、その点まわり 5×5 画素を 30 フレーム測り、続けて巻尺の値を聞く。

 書き出すもの（logs/<session_id>/）
   session.json   ①と同じ形（手入力も同じ画面）
   dist.jsonl     1測定1行

 カメラの深度は「正面方向の距離 Z」で、レンズから点までの直線距離ではない。
 巻尺でどちらを測ったか（true_def = Z / 直線）を必ず入れること。
   Z    : カメラの正面に垂直な壁・板までを、床に沿ってまっすぐ測った距離
   直線 : レンズから、その点まで巻尺をまっすぐ張った距離

 使い方
   python dist_probe.py                 実機
   python dist_probe.py --bag rec.bag   録画（止まった映像で練習するとき）

 キー  q=終了   s=画面を保存
============================================================
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evallog as el  # noqa: E402

N_FRAMES = 30
ROI_PX = 5          # 測定点まわり 5×5


def measure(src, u, v, n=N_FRAMES, roi=ROI_PX):
    """(u,v) まわりの深度を n フレーム集める。各フレームは ROI の中央値。"""
    half = roi // 2
    meds, invs = [], []
    last = None
    for _ in range(n):
        f = src.read()
        if f is None:
            break
        last = f
        med, _, inv = el.roi_stats(f.depth, u - half, v - half, u + half + 1, v + half + 1)
        if inv is not None:
            invs.append(inv)
        if med is not None:
            meds.append(med)
    return meds, invs, last


def deproject(src, u, v, z):
    if z is None:
        return None
    intr = getattr(src, "intrin", None)
    if intr is None:                 # 擬似入力
        return [0.0, 0.0, z]
    import pyrealsense2 as rs
    return list(rs.rs2_deproject_pixel_to_point(intr, [float(u), float(v)], float(z)))


def ask_truth(last: dict):
    """巻尺の値などを聞く。Enter で前回の値。"""
    def ask(q, default, cast=str):
        while True:
            s = input(f"  {q} [{'空欄' if default is None else default}] > ").strip()
            if s == "":
                return default
            if s == "-":
                return None
            try:
                return cast(s)
            except ValueError:
                print("    数字で入れてください")

    true_m = ask("巻尺の距離 true_m [m]（空欄で記録しない）", None, float)
    if true_m is None:
        return None
    td = ask("測り方 true_def（1:Z=正面方向  2:直線）", last.get("true_def_in", "1"))
    true_def = "直線" if str(td) in ("2", "直線", "euclid") else "Z"
    material = ask("対象の素材（例: 白い壁, 黒い布, ガラス, 金属）", last.get("material"))
    angle = ask("対象の面の傾き target_angle_deg（正面=0）", last.get("target_angle_deg"), float)
    last.update(true_def_in=td, material=material, target_angle_deg=angle)
    return true_m, true_def, material, angle


def main() -> int:
    ap = argparse.ArgumentParser(description="⑤ 距離精度を測る（クリック→巻尺）")
    ap.add_argument("--frames", type=int, default=N_FRAMES, help="1測定のフレーム数")
    ap.add_argument("--roi", type=int, default=ROI_PX, help="測定点まわりの一辺 [px]（奇数）")
    ap.add_argument("--scale", type=float, default=2.0, help="表示倍率")
    ap.add_argument("--mock-click", default=None,
                    help="テスト用: 'x,y' をクリックしたことにして1回だけ測って終わる")
    el.add_common_args(ap)
    args = ap.parse_args()
    import cv2

    src = el.open_source(args)
    sess = el.Session("dist_probe", args.logdir, program_path=__file__)
    pitch = None if args.bag else el.cam_pitch_from_accel(src)
    manual = el.ask_manual(Path(args.logdir), reuse=args.reuse)
    sess.update(**src.info(), cam_pitch_imu_deg=el.r(pitch, 1),
                n_frames=args.frames, roi_px=args.roi, **manual)
    print(f"\n[dist] session_id = {sess.session_id}")
    print("[dist] 点をクリック → 30フレーム測定 → 巻尺の値を入力。q=終了 s=画面保存\n")
    dw = sess.writer("dist")

    W, H = src.width, src.height
    click = []
    if args.mock_click:
        x, y = (int(s) for s in args.mock_click.split(","))
        click.append((x, y, "color"))

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            x, y = int(x / args.scale), int(y / args.scale)
            on = "color" if x < W else "depth"
            click.append((x % W, min(y, H - 1), on))

    win = "dist_probe (left=color, right=depth)"
    if not args.mock_click:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win, on_mouse)
    probe_id = 0
    last_in: dict = {}
    marker = None
    try:
        while True:
            f = src.read()
            if f is None:
                if getattr(src, "ended", False):
                    print("[dist] .bag の最後まで来ました")
                    break
                continue
            if not args.mock_click:
                dep = f.depth
                dvis = cv2.applyColorMap(
                    cv2.convertScaleAbs(np.clip(dep, 0, 6) / 6 * 255), cv2.COLORMAP_JET)
                dvis[dep <= 0] = 0
                vis = np.hstack([f.color, dvis])
                if marker:
                    u, v = marker
                    for ox in (0, W):
                        cv2.drawMarker(vis, (u + ox, v), (255, 255, 255),
                                       cv2.MARKER_CROSS, 16, 2)
                    med, _, inv = el.roi_stats(dep, u - args.roi // 2, v - args.roi // 2,
                                               u + args.roi // 2 + 1, v + args.roi // 2 + 1)
                    txt = "----" if med is None else f"{med:.3f} m"
                    cv2.putText(vis, f"Z {txt}  invalid {0 if inv is None else inv*100:.0f}%",
                                (6, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                vis = cv2.resize(vis, None, fx=args.scale, fy=args.scale,
                                 interpolation=cv2.INTER_NEAREST)
                cv2.imshow(win, vis)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("s"):
                    fn = sess.dir / time.strftime("shot_%H%M%S.png")
                    cv2.imwrite(str(fn), vis)
                    print(f"  {fn} を保存しました")

            if not click:
                continue
            u, v, on = click.pop(0)
            marker = (u, v)
            probe_id += 1
            t_wall = el.now_wall()
            print(f"\n--- 測定 {probe_id}  点({u},{v}) [{on}] {args.frames}フレーム ---")
            meds, invs, _ = measure(src, u, v, args.frames, args.roi)
            arr = np.array(meds) if meds else None
            z_mean = float(arr.mean()) if arr is not None else None
            z_med = float(np.median(arr)) if arr is not None else None
            z_std = float(arr.std()) if arr is not None else None
            inv = float(np.mean(invs)) if invs else None
            xyz = deproject(src, u, v, z_med)
            euclid = math.sqrt(sum(c * c for c in xyz)) if xyz else None
            if z_med is None:
                print("  有効な深度が取れませんでした（欠測）。記録はします")
            else:
                print(f"  Z 中央値 {z_med:.3f} m  平均 {z_mean:.3f} m  "
                      f"σ {z_std*1000:.1f} mm  欠損 {inv*100:.0f}%  直線 {euclid:.3f} m")
            if args.mock_click:
                truth = (2.0, "Z", "test", 0.0)
            else:
                try:
                    truth = ask_truth(last_in)
                except (EOFError, KeyboardInterrupt):
                    truth = None
            if truth is None:
                print("  巻尺の値が無いので記録しません")
                continue
            true_m, true_def, material, angle = truth
            cam_m = euclid if true_def == "直線" else z_med
            err = None if cam_m is None else cam_m - true_m
            rec = {
                "probe_id": probe_id, "t_wall": t_wall,
                "click_px": [u, v], "clicked_on": on,
                "z_mean_m": el.r(z_mean, 4), "z_median_m": el.r(z_med, 4),
                "z_std_m": el.r(z_std, 4), "invalid_ratio": el.r(inv, 4),
                "n_valid_frames": len(meds), "n_frames": args.frames,
                "roi_px": args.roi,
                "xyz_m": [el.r(c, 4) for c in xyz] if xyz else None,
                "euclid_m": el.r(euclid, 4),
                "true_m": true_m, "true_def": true_def,
                "material": material, "target_angle_deg": angle,
                "err_m": el.r(err, 4),
                "err_rel": el.r(err / true_m, 4) if (err is not None and true_m) else None,
            }
            dw.write(rec, stamp=False)
            if err is not None:
                print(f"  → 誤差 {err*100:+.1f} cm（{rec['err_rel']*100:+.1f}%） 記録しました")
            if args.mock_click:
                break
    except KeyboardInterrupt:
        pass
    finally:
        src.stop()
        cv2.destroyAllWindows()
        sess.update(probes=probe_id)
        sess.close(ask_battery=not args.mock_click)
    return 0


if __name__ == "__main__":
    sys.exit(main())
