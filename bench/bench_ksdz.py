# Copyright (C) 2025 Senior AI Architect.
# Licensed under AGPLv3. For commercial licensing, contact the author.
"""Reproducible KSDZ vs zlib benchmark.

Reports, per dataset: input size, KSDZ size, zlib-9 size, fraction of
bytes reconstructed exactly, PSNR, and best-of-k encode throughput, plus
seed, k, platform and versions. Usage:

    python bench/bench_ksdz.py [--n 1000000] [--k 3] [--top-k 10] [--json out.json]
"""
import argparse
import datetime as dt
import json
import os
import platform
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ksdz_core import KSDZ_Quantum_Encoder  # noqa: E402


def datasets(n, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    yield "random_uint8", rng.bytes(n)
    yield "sine_uint8", np.round(127.5 + 100 * np.sin(2 * np.pi * t / 997)).astype(np.uint8).tobytes()
    m = n // 4
    tt = np.linspace(0, 100, m)
    traj = (np.sin(tt * 0.5) + 0.1 * rng.standard_normal(m)).astype(np.float32)
    yield "noisy_sine_float32", traj.tobytes()


def psnr(a, b):
    x = np.frombuffer(a, np.uint8).astype(np.float64)
    y = np.frombuffer(b, np.uint8).astype(np.float64)
    mse = float(np.mean((x - y) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def best_of(fn, k):
    best = float("inf")
    for _ in range(k):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--k", type=int, default=3, help="best-of-k timing")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json")
    a = ap.parse_args()

    enc = KSDZ_Quantum_Encoder()
    rows = []
    for name, data in datasets(a.n, a.seed):
        t_enc, c = best_of(lambda: enc.compress(data, top_k=a.top_k), a.k)
        out = enc.decompress(c)
        z = zlib.compress(data, 9)
        x = np.frombuffer(data, np.uint8)
        y = np.frombuffer(out, np.uint8)
        rows.append({
            "dataset": name,
            "bytes_in": len(data),
            "ksdz_bytes": len(c),
            "zlib9_bytes": len(z),
            "ksdz_lossless": out == data,
            "exact_byte_frac": float(np.mean(x == y)),
            "psnr_db": round(psnr(data, out), 2),
            "ksdz_encode_MBps_best": round(len(data) / t_enc / 1e6, 2),
        })

    meta = {
        "date_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "seed": a.seed, "n": a.n, "best_of_k": a.k, "top_k": a.top_k,
        "python": platform.python_version(), "numpy": np.__version__,
        "machine": platform.machine(), "platform": platform.platform(),
    }
    hdr = f"{'dataset':<20}{'in':>10}{'ksdz':>7}{'zlib9':>10}{'lossless':>10}{'exact%':>8}{'PSNR':>7}{'MB/s':>7}"
    print(hdr)
    for r in rows:
        print(f"{r['dataset']:<20}{r['bytes_in']:>10}{r['ksdz_bytes']:>7}{r['zlib9_bytes']:>10}"
              f"{str(r['ksdz_lossless']):>10}{100*r['exact_byte_frac']:>8.2f}{r['psnr_db']:>7}{r['ksdz_encode_MBps_best']:>7}")
    print(json.dumps(meta))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"meta": meta, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
