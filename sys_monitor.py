#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
 sys_monitor.py  ―  ④ ラズパイ状態ログ（1秒1行 → sys.jsonl）
 視覚障害者向け歩行支援システム / IoT・AI チームB

 推論を遅らせないよう、①③とは別プロセスで動かす。
 ①yolo_eval.py は既定でこれを自動で起動する（--no-sysmon で止める）。
 ③など別のプログラムと一緒に使うときは、手で起動する:

   python3 sys_monitor.py --session 20261127-153000-pi --pid <推論のPID>

 --session を省くと logs/ の中で一番新しいセッションに書く。
 --pid のプロセスが終わると、自分も終わる。

 取得元（ラズパイOS）
   vcgencmd measure_temp / get_throttled / measure_clock arm
   /proc/stat, /proc/loadavg, /proc/meminfo, /proc/<pid>/stat, /proc/uptime
   /proc/net/wireless（Wi-Fi の電波強度）, /proc/net/snmp（UDP 送信エラー）
 ラズパイ以外（PC）で動かすと、取れない項目は null になる。
============================================================
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evallog as el  # noqa: E402

CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def vcgencmd(*a) -> str | None:
    try:
        out = subprocess.run(["vcgencmd", *a], capture_output=True, text=True,
                             timeout=2)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_temp_c():
    s = vcgencmd("measure_temp")              # temp=48.3'C
    if s:
        m = re.search(r"([\d.]+)", s)
        if m:
            return float(m.group(1))
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000.0
    except (OSError, ValueError):
        return None


def arm_freq_mhz():
    s = vcgencmd("measure_clock", "arm")      # frequency(48)=1500398464
    if s and "=" in s:
        try:
            return round(int(s.split("=")[1]) / 1e6, 1)
        except ValueError:
            pass
    try:
        return int(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
                   .read_text()) / 1000.0
    except (OSError, ValueError):
        return None


def throttled():
    """get_throttled の値と、各ビットの意味。

    bit0 電圧低下（今）  bit1 周波数制限（今）  bit2 スロットリング（今）
    bit3 温度のソフト制限（今）  bit16 電圧低下（起動後に一度でも）
    """
    s = vcgencmd("get_throttled")             # throttled=0x50000
    if not s or "=" not in s:
        return None
    raw = s.split("=")[1]
    try:
        v = int(raw, 16)
    except ValueError:
        return {"raw": raw}
    return {"raw": raw,
            "undervolt_now": bool(v & 0x1),
            "freq_capped_now": bool(v & 0x2),
            "throttled_now": bool(v & 0x4),
            "soft_temp_limit_now": bool(v & 0x8),
            "undervolt_ever": bool(v & 0x10000),
            "freq_capped_ever": bool(v & 0x20000),
            "throttled_ever": bool(v & 0x40000),
            "soft_temp_limit_ever": bool(v & 0x80000)}


def read_cpu_times():
    """/proc/stat → {'cpu0': (busy, total), ...}"""
    out = {}
    try:
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith("cpu") and line[3:4].isdigit():
                p = line.split()
                vals = [int(x) for x in p[1:]]
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                total = sum(vals[:8])
                out[p[0]] = (total - idle, total)
    except OSError:
        return None
    return out


def meminfo():
    try:
        kv = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            kv[k] = int(v.split()[0])          # kB
        used = (kv["MemTotal"] - kv["MemAvailable"]) / 1024.0
        swap = (kv.get("SwapTotal", 0) - kv.get("SwapFree", 0)) / 1024.0
        return round(used, 1), round(swap, 1)
    except (OSError, KeyError, ValueError):
        return None, None


def proc_times():
    """全プロセスの (CPU時間[tick], 名前, RSS[MB])"""
    out = {}
    for d in Path("/proc").iterdir() if Path("/proc").exists() else []:
        if not d.name.isdigit():
            continue
        try:
            s = (d / "stat").read_text()
            name = s[s.index("(") + 1: s.rindex(")")]
            rest = s[s.rindex(")") + 2:].split()
            t = int(rest[11]) + int(rest[12])  # utime + stime
            rss = int(rest[21]) * PAGE / 1048576.0
            out[int(d.name)] = (t, name, rss)
        except (OSError, ValueError, IndexError):
            continue
    return out


def uptime_s():
    try:
        return float(Path("/proc/uptime").read_text().split()[0])
    except (OSError, ValueError):
        return None


def wifi_rssi_dbm():
    try:
        lines = Path("/proc/net/wireless").read_text().splitlines()[2:]
        for line in lines:
            p = line.split()
            if len(p) >= 4:
                return float(p[3].rstrip("."))
    except (OSError, ValueError):
        pass
    return None


def udp_send_err():
    """UDP の送信バッファ不足による失敗の累計（/proc/net/snmp の SndbufErrors）。"""
    try:
        lines = [l for l in Path("/proc/net/snmp").read_text().splitlines()
                 if l.startswith("Udp:")]
        head, vals = lines[0].split()[1:], lines[1].split()[1:]
        return int(dict(zip(head, vals)).get("SndbufErrors", 0))
    except (OSError, IndexError, ValueError):
        return None


def pid_alive(pid: int) -> bool:
    if os.name == "nt":
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def latest_session(logdir: Path) -> str | None:
    ds = sorted([d for d in logdir.iterdir() if d.is_dir()], key=lambda d: d.name)
    return ds[-1].name if ds else None


def main() -> int:
    ap = argparse.ArgumentParser(description="④ ラズパイ状態ログ（1秒1行）")
    ap.add_argument("--session", help="書き込むセッションID（省略で最新）")
    ap.add_argument("--logdir", default=str(el.DEFAULT_LOGDIR))
    ap.add_argument("--pid", type=int, help="推論プロセスのPID（CPU・メモリを個別に測る）")
    ap.add_argument("--interval", type=float, default=1.0)
    args = ap.parse_args()

    logdir = Path(args.logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    sid = args.session or latest_session(logdir)
    if not sid:
        sid = el.new_session_id()
        print(f"[sysmon] セッションが無いので新しく作ります: {sid}")
    sdir = logdir / sid
    sdir.mkdir(parents=True, exist_ok=True)

    net_mode = None
    try:
        net_mode = json.loads((sdir / "session.json").read_text(encoding="utf-8")) \
            .get("net_mode")
    except (OSError, ValueError):
        pass

    w = el.JsonlWriter(sdir / "sys.jsonl", sid)
    print(f"[sysmon] {sdir / 'sys.jsonl'} に {args.interval:g} 秒ごとに記録します",
          file=sys.stderr)

    prev_cpu = read_cpu_times()
    prev_proc = proc_times()
    prev_t = time.monotonic()
    ncpu = os.cpu_count() or 1
    try:
        while True:
            time.sleep(max(0.0, args.interval - (time.monotonic() - prev_t)))
            # セッション情報を読み直す（手入力が終わる前に起動されることがあるため）
            if net_mode is None:
                try:
                    net_mode = json.loads((sdir / "session.json")
                                          .read_text(encoding="utf-8")).get("net_mode")
                except (OSError, ValueError):
                    pass
            now_t = time.monotonic()
            el_s = now_t - prev_t
            cur_cpu = read_cpu_times()
            cur_proc = proc_times()

            util = None
            if prev_cpu and cur_cpu:
                util = []
                for k in sorted(cur_cpu, key=lambda s: int(s[3:])):
                    b0, t0 = prev_cpu.get(k, (0, 0))
                    b1, t1 = cur_cpu[k]
                    util.append(round(100.0 * (b1 - b0) / (t1 - t0), 1)
                                if t1 > t0 else None)

            def pct(pid):
                if pid not in cur_proc or pid not in prev_proc:
                    return None
                dt = cur_proc[pid][0] - prev_proc[pid][0]
                return round(100.0 * dt / CLK_TCK / el_s, 1)   # 1コア=100%

            top = []
            if cur_proc:
                ranked = sorted(((pct(p), p) for p in cur_proc), key=lambda x: -(x[0] or 0))
                for c, p in ranked[:3]:
                    top.append({"pid": p, "name": cur_proc[p][1], "cpu_pct": c})

            used, swap = meminfo()
            try:
                la = [round(x, 2) for x in os.getloadavg()]
            except (OSError, AttributeError):
                la = None
            rec = {
                "cpu_temp_c": cpu_temp_c(),
                "arm_freq_mhz": arm_freq_mhz(),
                "throttled": throttled(),
                "cpu_util_pct": util,
                "load_avg": la,
                "mem_used_mb": used,
                "swap_used_mb": swap,
                "disk_free_mb": round(shutil.disk_usage(str(sdir)).free / 1048576.0, 1),
                "proc_pid": args.pid,
                "proc_cpu_pct": pct(args.pid) if args.pid else None,
                "proc_mem_mb": (round(cur_proc[args.pid][2], 1)
                                if args.pid and args.pid in cur_proc else None),
                "top_procs": top or None,
                "uptime_s": uptime_s(),
                "ncpu": ncpu,
            }
            if net_mode == "wifi":
                rec["wifi_rssi_dbm"] = wifi_rssi_dbm()
                rec["udp_send_err"] = udp_send_err()
            w.write(rec)
            prev_cpu, prev_proc, prev_t = cur_cpu, cur_proc, now_t
            if args.pid and not pid_alive(args.pid):
                print("[sysmon] 推論プロセスが終わったので終了します", file=sys.stderr)
                break
    except KeyboardInterrupt:
        pass
    finally:
        w.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
