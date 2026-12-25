#!/usr/bin/env python3
"""
NPU load monitor — polls npu-smi for AICore/AIVector utilization, power, temperature,
HBM bandwidth during pressure runs. The ONLY source for the full {AIC, AIV, power, temp}
set is npu-smi (`-t common` gives power/temp/AIC/freq; `-t usages` adds AIV). Each call
costs ~0.7-0.8s (subprocess + mgmt-lib init), so the two calls are issued IN PARALLEL per
tick (~0.8s/sample). That is fine for a per-CASE load baseline over a ~20-30s sustained run;
it is too coarse for per-fault-event correlation (events are ~10-200ms).

Usage:
    mon = NpuSmiMonitor(device=2, gap=0.2)
    mon.start()
    ... run pressure case ...
    mon.stop()
    print(mon.summary())   # {aicore:{mean,max,p95,n}, aivector:..., power:..., temp:..., ...}

CLI (standalone sample, for sanity):
    python npu_smi_monitor.py --device 2 --once
    python npu_smi_monitor.py --device 2 --duration 20   # 20s of samples -> summary
"""
import argparse, subprocess, threading, time, statistics
from concurrent.futures import ThreadPoolExecutor


def _run(cmd, timeout=6):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout


def _parse_common(text):
    m = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        k, v = k.strip(), v.strip()
        try:
            if k == "Aicore Usage Rate(%)":
                m["aicore"] = float(v)
            elif k == "Aicore Freq(MHZ)" and "freq" not in m:
                m["freq"] = float(v)
            elif k == "Temperature(C)" and "temp" not in m:
                m["temp"] = float(v)
            elif k == "NPU Real-time Power(W)":
                m["power"] = float(v)
            elif k == "HBM Usage Rate(%)":
                m["hbm_usage"] = float(v)
        except ValueError:
            pass
    return m


def _parse_usages(text):
    m = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        k, v = k.strip(), v.strip()
        try:
            if k == "Aicore Usage Rate(%)":
                m["aicore"] = float(v)
            elif k == "Aivector Usage Rate(%)":
                m["aivector"] = float(v)
            elif k == "HBM Bandwidth Usage Rate(%)":
                m["hbm_bw"] = float(v)
        except ValueError:
            pass
    return m


def sample(device):
    """One combined sample: parallel common+usages npu-smi calls."""
    t0 = time.time()
    with ThreadPoolExecutor(2) as ex:
        fc = ex.submit(_run, ["npu-smi", "info", "-t", "common", "-i", str(device)])
        fu = ex.submit(_run, ["npu-smi", "info", "-t", "usages", "-i", str(device)])
        c, u = _parse_common(fc.result()), _parse_usages(fu.result())
    rec = dict(ts=time.time(), aicore=u.get("aicore", c.get("aicore")),
               aivector=u.get("aivector"), power=c.get("power"), temp=c.get("temp"),
               freq=c.get("freq"), hbm_usage=c.get("hbm_usage"), hbm_bw=u.get("hbm_bw"),
               ms=round((time.time() - t0) * 1000))
    return rec


class NpuSmiMonitor:
    """Background thread that polls npu-smi and stores timestamped samples."""

    def __init__(self, device, gap=0.2):
        self.device = device
        self.gap = gap
        self._stop = threading.Event()
        self._thread = None
        self.samples = []

    def start(self):
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                self.samples.append(sample(self.device))
            except Exception as e:
                self.samples.append(dict(ts=time.time(), error=str(e)[:120]))
            if self._stop.wait(self.gap):
                break

    def stop(self, timeout=8):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=timeout)

    def summary(self):
        def agg(key):
            vals = [s[key] for s in self.samples if isinstance(s, dict) and s.get(key) is not None]
            if not vals:
                return None
            vals_sorted = sorted(vals)
            return dict(mean=round(statistics.mean(vals), 1), max=round(vals_sorted[-1], 1),
                        p95=round(vals_sorted[min(len(vals_sorted) - 1, int(0.95 * (len(vals_sorted) - 1)))], 1),
                        min=round(vals_sorted[0], 1), n=len(vals))
        good = [s for s in self.samples if isinstance(s, dict) and "error" not in s]
        dur = (good[-1]["ts"] - good[0]["ts"]) if len(good) >= 2 else 0.0
        out = {k: agg(k) for k in ["aicore", "aivector", "power", "temp", "freq", "hbm_usage", "hbm_bw"]}
        out["n_samples"] = len(good)
        out["duration_s"] = round(dur, 1)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", "-d", type=int, default=0)
    ap.add_argument("--once", action="store_true", help="one sample and print")
    ap.add_argument("--duration", type=float, default=0, help="monitor for N seconds, print summary")
    ap.add_argument("--csv", default=None,
                    help="dump RAW per-tick samples (ts,power,freq,hbm_bw,...) to this CSV "
                         "path (for per-window regression against per-call timestamps)")
    args = ap.parse_args()
    if args.once:
        print(sample(args.device))
        return
    mon = NpuSmiMonitor(args.device)
    mon.start()
    time.sleep(args.duration or 5)
    mon.stop()
    if args.csv:
        import csv
        keys = ["ts", "aicore", "aivector", "power", "temp", "freq", "hbm_usage", "hbm_bw", "ms"]
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for s in mon.samples:
                if isinstance(s, dict) and "error" not in s:
                    w.writerow(s)
        print(f"[csv] {len(mon.samples)} samples -> {args.csv}")
    import json
    print(json.dumps(mon.summary(), indent=1))


if __name__ == "__main__":
    main()
