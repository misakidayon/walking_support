#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
 yolo_eval.py  ―  ① 物体認識の評価（YOLO）
 視覚障害者向け歩行支援システム / IoT・AI チームB

 ラズパイ単体で YOLO を動かし、1フレーム1行で yolo.jsonl に書く。
 サーボ・モーターは使わない。通知も送らない（測るだけ）。

 書き出すもの（logs/<session_id>/）
   session.json   開始時に1回（自動の設定 + 手入力）
   yolo.jsonl     1フレーム1行。検出が無いフレームも "dets": [] で書く
   events.jsonl   測定中に f / m / o を押したときの1行メモ
   gt.jsonl       t で区切った試行ごとの正解（実機のとき）
   sys.jsonl      ④ sys_monitor.py が1秒1行（--no-sysmon で止める）

 使い方
   ラズパイ（実機カメラ）:
     python3 yolo_eval.py --model ../yolov8n_ncnn_model
   録画した .bag を流す（PCでもラズパイでも）:
     python3 yolo_eval.py --model ../yolov8n_ncnn_model --bag rec.bag
   カメラ無しで動作確認:
     python3 yolo_eval.py --mock --mock-frames 60 --reuse

 測定中のキー（端末でも映像ウィンドウでも効く）
   t  試行の開始/終了（終了時に正解を入力 → gt.jsonl）
   f  誤検出を見た   m  見逃しを見た   o  その他（メモを入力）
   q  終了
============================================================
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import evallog as el  # noqa: E402

try:
    from yolo_detector import TARGET_CLASSES  # 本番と同じ対象クラス
except Exception:
    TARGET_CLASSES = None

DEFAULT_MODEL = str(HERE.parent / "yolov8n_ncnn_model")
CONF_LOG = 0.05     # これ以上は全部書く（PR曲線・信頼度の計算に使う）
CONF_OP = 0.45      # 本番の判定しきい値（yolo_detector.py の CONF_TH と同じ）
IOU_NMS = 0.7       # Ultralytics の既定値（yolo_detector.py も指定していない）
TRACK_IOU = 0.3     # 前フレームの枠と同じ物とみなす重なり


# ══════════════════════════════════════════════════════════
# track_id（簡易）
# ══════════════════════════════════════════════════════════

def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class SimpleTracker:
    """conf_op 以上の枠に track_id を振る。前フレームの同じクラスの枠と IoU で対応付ける。

    連続フレーム数は後でこの track_id から数える。conf_op 未満の枠は null。
    """

    def __init__(self, iou_th=TRACK_IOU, max_gap=3):
        self.iou_th = iou_th
        self.max_gap = max_gap      # 何フレーム見えなくても同じIDを保つか
        self.tracks = {}            # id -> (cls, box, last_frame)
        self.next_id = 1

    def assign(self, frame_idx, dets):
        ids = [None] * len(dets)
        cand = []
        for i, d in enumerate(dets):
            if d["conf"] < CONF_OP:
                continue
            for tid, (cls, box, last) in self.tracks.items():
                if cls == d["cls"] and frame_idx - last <= self.max_gap:
                    v = _iou(box, d["bbox_px"])
                    if v >= self.iou_th:
                        cand.append((v, i, tid))
        cand.sort(reverse=True)
        used_d, used_t = set(), set()
        for v, i, tid in cand:
            if i in used_d or tid in used_t:
                continue
            ids[i] = tid
            used_d.add(i)
            used_t.add(tid)
        for i, d in enumerate(dets):
            if d["conf"] >= CONF_OP and ids[i] is None:
                ids[i] = self.next_id
                self.next_id += 1
        for i, d in enumerate(dets):
            if ids[i] is not None:
                self.tracks[ids[i]] = (d["cls"], d["bbox_px"], frame_idx)
        self.tracks = {k: v for k, v in self.tracks.items()
                       if frame_idx - v[2] <= self.max_gap}
        return ids


# ══════════════════════════════════════════════════════════
# 検出器
# ══════════════════════════════════════════════════════════

class Detector:
    def __init__(self, model, imgsz, iou, threads):
        if threads:
            os.environ.setdefault("OMP_NUM_THREADS", str(threads))
            try:
                import torch
                torch.set_num_threads(threads)
            except Exception:
                pass
        from ultralytics import YOLO
        self.model = YOLO(model, task="detect")
        self.imgsz = imgsz
        self.iou = iou
        self.names = self.model.names
        m = str(model).lower()
        self.backend = ("ncnn" if "ncnn" in m else
                        "onnx" if m.endswith(".onnx") else
                        "pytorch" if m.endswith(".pt") else "other")

    def __call__(self, img):
        res = self.model.predict(img, imgsz=self.imgsz, conf=CONF_LOG,
                                 iou=self.iou, verbose=False)[0]
        sp = res.speed or {}
        out = []
        b = res.boxes
        if b is not None and len(b):
            xyxy = b.xyxy.cpu().numpy()
            conf = b.conf.cpu().numpy()
            cls = b.cls.cpu().numpy().astype(int)
            for k in range(len(conf)):
                out.append((self.names[int(cls[k])], float(conf[k]),
                            [float(v) for v in xyxy[k]]))
        return out, sp.get("preprocess"), sp.get("inference"), sp.get("postprocess")


class MockDetector:
    """ultralytics が無い環境用。毎フレーム中央に人を1人、ときどき低信頼の椅子。"""
    backend = "mock"
    names = {}

    def __init__(self, *a, **k):
        self.i = 0

    def __call__(self, img):
        self.i += 1
        h, w = img.shape[:2]
        out = [("person", 0.80, [w * 0.4, h * 0.2, w * 0.6, h * 0.95])]
        if self.i % 3 == 0:
            out.append(("chair", 0.12, [w * 0.05, h * 0.5, w * 0.2, h * 0.9]))
        return out, 1.0, 50.0, 1.0


# ══════════════════════════════════════════════════════════
# 1フレーム分の検出を記録用に整える
# ══════════════════════════════════════════════════════════

def build_dets(raw, depth, w, classes):
    dets = []
    for cls, conf, (x1, y1, x2, y2) in raw:
        if classes is not None and cls not in classes:
            continue
        d = {"cls": cls, "conf": round(conf, 4),
             "bbox_px": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]}
        if depth is not None:
            # 枠の中央 1/3 × 1/3 の中央値。枠の端は背景が混ざるので使わない
            bw, bh = x2 - x1, y2 - y1
            med, sd, _ = el.roi_stats(depth, x1 + bw / 3, y1 + bh / 3,
                                      x2 - bw / 3, y2 - bh / 3)
            _, _, inv_box = el.roi_stats(depth, x1, y1, x2, y2)
            d.update(depth_m=el.r(med), depth_method="center_third_median",
                     depth_std_m=el.r(sd, 4), depth_invalid_ratio=el.r(inv_box, 4))
        else:
            d.update(depth_m=None, depth_method=None, depth_std_m=None,
                     depth_invalid_ratio=None)
        cx = (x1 + x2) / 2.0
        d["dir"] = "LCR"[min(2, max(0, int(cx / w * 3)))]
        dets.append(d)
    return dets


def draw(img, dets, fps):
    import cv2
    vis = img.copy()
    for d in dets:
        if d["conf"] < CONF_OP:
            continue
        x1, y1, x2, y2 = (int(v) for v in d["bbox_px"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        dm = d.get("depth_m")
        txt = f'{d["cls"]} {d["conf"]:.2f}' + (f" {dm:.2f}m" if dm else "")
        cv2.putText(vis, txt, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 255, 0), 1)
    if fps:
        cv2.putText(vis, f"{fps:.1f} fps", (6, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 2)
    return vis


# ══════════════════════════════════════════════════════════
# main
# ══════════════════════════════════════════════════════════

def main() -> int:
    ap = argparse.ArgumentParser(description="① 物体認識（YOLO）の評価ログを取る")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="モデル。ラズパイでは NCNN のフォルダを指定する")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--iou", type=float, default=IOU_NMS, help="NMS のしきい値")
    ap.add_argument("--threads", type=int, default=None, help="推論スレッド数")
    ap.add_argument("--classes", choices=["target", "all"], default="target",
                    help="target=本番の対象クラスだけ記録 / all=COCO全80クラス")
    ap.add_argument("--duration", type=float, default=None,
                    help="この秒数で自動終了（耐久試験など）")
    ap.add_argument("--no-sysmon", action="store_true",
                    help="④ sys_monitor を一緒に起動しない")
    ap.add_argument("--mock-detector", action="store_true",
                    help="YOLO を使わない（配線確認用）")
    ap.add_argument("--mock-frames", type=int, default=None, help="--mock のフレーム数")
    el.add_common_args(ap)
    args = ap.parse_args()

    classes = (set(TARGET_CLASSES) if (args.classes == "target" and TARGET_CLASSES)
               else None)

    print("[yolo_eval] 準備中…")
    det = (MockDetector() if args.mock_detector else
           Detector(args.model, args.imgsz, args.iou, args.threads))
    src = el.open_source(args)

    sess = el.Session("yolo_eval", args.logdir, program_path=__file__)
    cam = src.info()
    # .bag では先頭フレームを捨てないよう、IMU の角度は取らない（録画時の session に残す）
    pitch = None if args.bag else el.cam_pitch_from_accel(src)
    manual = el.ask_manual(Path(args.logdir), reuse=args.reuse)
    sess.update(**cam,
                model=str(args.model), imgsz=args.imgsz, backend=det.backend,
                threads=args.threads, conf_log=CONF_LOG, conf_op=CONF_OP,
                iou=args.iou, classes=args.classes,
                cam_pitch_imu_deg=el.r(pitch, 1), **manual)
    print(f"\n[yolo_eval] session_id = {sess.session_id}")
    if pitch is not None:
        print(f"[yolo_eval] IMU のカメラ下向き角度 = {pitch:.1f} 度"
              f"（手入力 {manual.get('cam_pitch_deg')} 度）")

    sysmon = None
    if not args.no_sysmon and not args.mock:
        sysmon = el.start_sysmon(sess)

    gts = el.load_bag_gt(args.bag)
    if args.bag and not gts:
        print("[yolo_eval] 注意: .bag の正解 (<bag>.gt.jsonl) がありません。trial_id は null になります")
    for g in gts:      # 突き合わせしやすいよう、セッションのフォルダにも写しておく
        sess.writer("gt").write(g, stamp=False)

    keys = el.KeyReader(use_cv=args.show)
    trials = el.TrialMarker(sess, keys) if not args.bag else None
    yw = sess.writer("yolo")
    ew = sess.writer("events")
    tracker = SimpleTracker()

    print("[yolo_eval] 測定中:  t=試行の開始/終了  f=誤検出  m=見逃し  o=その他  q=終了\n")
    if args.show:
        import cv2
        cv2.namedWindow("yolo_eval", cv2.WINDOW_NORMAL)

    t_begin = time.monotonic()
    last_mono = None
    last_no = None
    idx = 0
    fps_ema = None
    last_print = 0.0
    f = None
    try:
        while True:
            t0 = time.perf_counter()
            f = src.read()
            if f is None:
                if getattr(src, "ended", False):
                    print("\n[yolo_eval] 入力の最後まで処理しました")
                    break
                continue
            raw, pre_ms, inf_ms, post_ms = det(f.color)
            dets = build_dets(raw, f.depth, f.color.shape[1], classes)
            for d, tid in zip(dets, tracker.assign(idx, dets)):
                d["track_id"] = tid
            total_ms = (time.perf_counter() - t0) * 1000.0

            dropped = None
            if last_no is not None:
                dropped = max(0, f.frame_no - last_no - 1)
            dt_ms = None if last_mono is None else (f.t_mono_ns - last_mono) / 1e6
            if dt_ms:
                inst = 1000.0 / dt_ms
                fps_ema = inst if fps_ema is None else fps_ema * 0.9 + inst * 0.1

            if args.bag:
                trial_id = el.trial_of(f.frame_no, gts)
            else:
                trial_id = trials.trial_id
            yw.write({
                "trial_id": trial_id,
                "t_mono_ns": f.t_mono_ns, "t_wall": f.t_wall,
                "frame_no": f.frame_no, "dropped": dropped, "dt_ms": el.r(dt_ms, 2),
                "cap_ms": el.r(f.cap_ms, 2), "pre_ms": el.r(pre_ms, 2),
                "infer_ms": el.r(inf_ms, 2), "post_ms": el.r(post_ms, 2),
                "total_ms": el.r(total_ms, 2),
                "depth_invalid_ratio": el.r(el.invalid_ratio(f.depth), 4),
                "gyro_dps": el.r(f.gyro_dps, 2),
                "dets": dets,
            }, stamp=False)
            last_no, last_mono = f.frame_no, f.t_mono_ns
            idx += 1

            now = time.monotonic()
            if now - last_print > 2.0:
                n_op = sum(1 for d in dets if d["conf"] >= CONF_OP)
                print(f"  frame {f.frame_no:6d}  {fps_ema or 0:5.1f} fps  "
                      f"infer {inf_ms or 0:6.1f} ms  検出 {n_op}"
                      + (f"  [試行 {trial_id}]" if trial_id else ""))
                last_print = now

            if args.show:
                import cv2
                cv2.imshow("yolo_eval", draw(f.color, dets, fps_ema))
            k = keys.get()
            if k:
                k = k.lower()
                if k == "q":
                    break
                if k == "t" and trials is not None:
                    trials.toggle(f)
                elif k in el.EVENT_KEYS:
                    note = ""
                    if k == "o":
                        keys.pause()
                        try:
                            note = input("  メモ > ").strip()
                        except EOFError:
                            pass
                        keys.resume()
                    ew.write({"frame_no": f.frame_no, "kind": el.EVENT_KEYS[k],
                              "note": note})
                    print(f"  [event] {el.EVENT_KEYS[k]} を記録 (frame {f.frame_no})")
            if args.duration and now - t_begin >= args.duration:
                print("\n[yolo_eval] 指定時間に達したので終了します")
                break
    except KeyboardInterrupt:
        print("\n[yolo_eval] 中断")
    finally:
        if trials is not None and trials.trial_id is not None:
            trials.toggle(f)        # 試行の途中で終わったら閉じて正解を聞く
        keys.close()
        src.stop()
        if sysmon is not None:
            sysmon.terminate()
        if args.show:
            import cv2
            cv2.destroyAllWindows()
        sess.update(frames=idx)
        sess.close(ask_battery=not args.reuse or not args.mock)
    return 0


if __name__ == "__main__":
    sys.exit(main())
