#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
 record_bag.py  ―  .bag の録画（PCで行う。設定はラズパイと同じ）
 視覚障害者向け歩行支援システム / IoT・AI チームB

 同じ .bag を ①yolo_eval と ③障害物検知 に別々に流して比べるための録画。
 録画中に t を押すと試行の開始/終了を区切り、終了時に正解を入力する。
 正解は <bag>.gt.jsonl に、.bag のフレーム番号の範囲つきで書かれる。
 （.bag を再生しても同じフレーム番号が出るので、ログと対応が取れる）

 使い方
   python record_bag.py                    → logs/<session_id>/rec.bag
   python record_bag.py --out hall1.bag

 キー  t=試行の開始/終了   q=録画終了
============================================================
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evallog as el  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=".bag を録画する（正解の区切りつき）")
    ap.add_argument("--out", help="出力 .bag（省略で logs/<session_id>/rec.bag）")
    el.add_common_args(ap)
    args = ap.parse_args()
    args.bag = None
    import cv2

    sess = el.Session("record_bag", args.logdir, program_path=__file__)
    out = Path(args.out) if args.out else sess.dir / "rec.bag"
    manual = el.ask_manual(Path(args.logdir), reuse=args.reuse)
    src = el.open_source(args, record_to=out)
    pitch = el.cam_pitch_from_accel(src)
    sess.update(**src.info(), record_to=str(out), cam_pitch_imu_deg=el.r(pitch, 1),
                **manual)
    print(f"\n[rec] 録画中 → {out}")
    print("[rec] t=試行の開始/終了   q=録画終了\n")

    keys = el.KeyReader(use_cv=True)
    trials = el.TrialMarker(sess, keys)
    win = "record_bag"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    n = 0
    f = None
    try:
        while True:
            f = src.read()
            if f is None:
                continue
            n += 1
            vis = f.color.copy()
            tag = f"REC  frame {f.frame_no}" + (f"  TRIAL {trials.trial_id}"
                                               if trials.trial_id else "")
            cv2.putText(vis, tag, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 255), 2)
            cv2.imshow(win, vis)
            k = keys.get()
            if k == "q":
                break
            if k == "t":
                trials.toggle(f)
    except KeyboardInterrupt:
        pass
    finally:
        if trials.trial_id is not None:
            trials.toggle(f)
        src.stop()
        cv2.destroyAllWindows()
        # 正解を .bag の横にも置く（①③に .bag を流すとき自動で読まれる）
        gt_src = sess.dir / "gt.jsonl"
        sess.update(frames=n)
        sess.close(ask_battery=False)
        if gt_src.exists():
            dst = Path(str(out) + ".gt.jsonl")
            lines = []
            for line in gt_src.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    g = json.loads(line)
                    g["bag"] = out.name
                    g["record_session_id"] = g.pop("session_id", None)
                    lines.append(json.dumps(g, ensure_ascii=False))
            dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"[rec] 正解を {dst} に書きました")
    return 0


if __name__ == "__main__":
    sys.exit(main())
