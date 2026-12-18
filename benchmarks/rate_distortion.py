# Copyright (C) 2025 Senior AI Architect.
# Licensed under AGPLv3. For commercial licensing, contact the author.
#
# Rate-distortion benchmark: KSDZ vs ZFP vs a trivial quantize+zlib baseline.
#
#   python benchmarks/rate_distortion.py --all --sizes 65536 --output rd.json
#
# benchmark_runner.py keeps KSDZ apart from the lossless coders because a lossy
# "ratio" is not comparable to a lossless one. Between LOSSY codecs, the
# comparable quantity is the rate-distortion curve: distortion (PSNR, NRMSE,
# max error) as a function of rate (bits per value, bpv). This module sweeps
# each codec over operating points on the same uint8 inputs (datasets.py) and
# reports, for every KSDZ point, whether another codec reaches at least the
# same PSNR at no more bits per value (i.e. whether KSDZ is dominated).
#
# Codecs (all decode back to uint8, so every metric uses the same domain):
#   ksdz_topk         KSDZ top-k FFT; operating points = top_k.
#   zfp_accuracy      ZFP fixed-accuracy mode (zfpy, LLNL), absolute tolerance,
#                     on float32 copies of the bytes (cheaper than float64 for
#                     ZFP); output rounded to uint8. ZFP is built for 2-D/3-D
#                     fields: in 1-D its per-block cost is a few bits per value
#                     even at a huge tolerance. zfpy's fixed-rate mode is not
#                     used: in zfpy 1.0.1 it aborted the process (heap
#                     corruption) on 1-D input in our container.
#   quant_zlib        uniform scalar quantization with step q, then zlib -9.
#   quant_delta_zlib  same quantization, then first differences (a 1-D Lorenzo
#                     predictor, the core idea of SZ), then zlib -9.
#   mean_only         one byte: the rounded mean. The zero-information anchor;
#                     a codec below its PSNR has learned nothing useful.
#
# zfpy is optional: without it, ZFP rows are recorded as 'unavailable' and the
# dominance verdict says so instead of silently dropping the comparison.

import argparse
import json
import os
import sys
import zlib

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import datasets as ds
import ksdz_adapter
import metrics as mx
from benchmark_runner import capture_environment

DEFAULT_SIZES = [65536]
RIVALS = ("zfp_accuracy", "quant_zlib", "quant_delta_zlib", "mean_only")
KSDZ_TOPK = [1, 3, 10, 30, 100, 300, 1000, 3000]
ZFP_TOL = [0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256]
QUANT_STEP = [2, 4, 8, 16, 32, 64, 128]


def _to_uint8(x):
    return np.clip(np.rint(np.asarray(x, dtype=np.float64)), 0, 255).astype(np.uint8)


class KsdzPoint:
    family = "ksdz_topk"

    def __init__(self, top_k):
        self.param = {"top_k": top_k}
        self._codec = ksdz_adapter.KsdzTransform(top_k=top_k)

    def run(self, arr):
        enc = self._codec.encode(arr.tobytes())
        recon = np.frombuffer(self._codec.decode(enc), dtype=np.uint8)
        return len(enc), recon


class ZfpPoint:
    family = "zfp_accuracy"

    def __init__(self, tol):
        import zfpy  # raises ImportError when missing; caller records it
        self._zfpy = zfpy
        self.param = {"tolerance": tol}
        self._tol = tol

    def run(self, arr):
        enc = self._zfpy.compress_numpy(arr.astype(np.float32), tolerance=self._tol)
        return len(enc), _to_uint8(self._zfpy.decompress_numpy(enc))


class QuantZlibPoint:
    family = "quant_zlib"

    def __init__(self, step):
        self.param = {"step": step}
        self._q = step

    def run(self, arr):
        idx = (arr.astype(np.int32) // self._q).astype(np.uint8)
        enc = zlib.compress(idx.tobytes(), 9)
        idx_back = np.frombuffer(zlib.decompress(enc), dtype=np.uint8)
        # Reconstruct at the bin centre.
        recon = idx_back.astype(np.float64) * self._q + (self._q - 1) / 2.0
        return len(enc), _to_uint8(recon)


class QuantDeltaZlibPoint:
    family = "quant_delta_zlib"

    def __init__(self, step):
        self.param = {"step": step}
        self._q = step

    def run(self, arr):
        idx = (arr.astype(np.int32) // self._q).astype(np.uint8)
        # First differences mod 256 (wrap-around), exactly invertible.
        d = np.diff(idx, prepend=np.uint8(0)).astype(np.uint8)
        enc = zlib.compress(d.tobytes(), 9)
        d_back = np.frombuffer(zlib.decompress(enc), dtype=np.uint8)
        idx_back = np.cumsum(d_back, dtype=np.uint64).astype(np.uint8)
        recon = idx_back.astype(np.float64) * self._q + (self._q - 1) / 2.0
        return len(enc), _to_uint8(recon)


class MeanOnlyPoint:
    family = "mean_only"
    param = {"bytes": 1}

    def run(self, arr):
        m = np.uint8(np.clip(np.rint(arr.mean()), 0, 255))
        return 1, np.full(arr.shape, m, dtype=np.uint8)


def build_points(top_ks=KSDZ_TOPK, tols=ZFP_TOL, steps=QUANT_STEP):
    """Return (points, unavailable_families)."""
    points = [KsdzPoint(k) for k in top_ks]
    unavailable = {}
    try:
        points += [ZfpPoint(t) for t in tols]
    except Exception as e:  # pragma: no cover - environment dependent
        unavailable["zfp_accuracy"] = repr(e)
    points += [QuantZlibPoint(s) for s in steps]
    points += [QuantDeltaZlibPoint(s) for s in steps]
    points.append(MeanOnlyPoint())
    return points, unavailable


def measure(dataset, point):
    arr = dataset.array
    nbytes, recon = point.run(arr)
    m = mx.reconstruction_metrics(arr, recon)
    return {
        "dataset": dataset.name,
        "N": dataset.N,
        "seed": dataset.seed,
        "input_sha256": dataset.sha256,
        "codec": point.family,
        "params": point.param,
        "compressed_size": nbytes,
        "bpv": 8.0 * nbytes / dataset.N,
        "psnr_db": m["psnr_db"],
        "nrmse": m["nrmse"],
        "linf_error": m["linf_error"],
        "exact_byte_frac": m["exact_byte_frac"],
    }


def dominance(rows, rival_families):
    """One verdict per KSDZ row:
      dominated      a rival reaches >= PSNR at <= bpv (cheapest such rival kept);
      not_dominated  rivals exist at <= bpv, but all have lower PSNR;
      no_rival_at_rate  no rival point at <= bpv, so the sweep says nothing.
    The third case must not be read as a KSDZ win."""
    out = []
    for r in rows:
        if r["codec"] != "ksdz_topk":
            continue
        cheaper = [s for s in rows
                   if s["codec"] in rival_families
                   and s["dataset"] == r["dataset"] and s["N"] == r["N"]
                   and s["bpv"] <= r["bpv"]]
        rivals = [s for s in cheaper if s["psnr_db"] >= r["psnr_db"]]
        best = min(rivals, key=lambda s: s["bpv"]) if rivals else None
        verdict = ("dominated" if best else
                   "not_dominated" if cheaper else "no_rival_at_rate")
        # PSNR lead over the best cheaper rival; a lead of a few hundredths of
        # a dB over mean_only is a tie, not a useful result.
        margin = (r["psnr_db"] - max(c["psnr_db"] for c in cheaper)) if cheaper else None
        out.append({
            "verdict": verdict,
            "margin_db": margin,
            "dataset": r["dataset"],
            "N": r["N"],
            "top_k": r["params"]["top_k"],
            "ksdz_bpv": r["bpv"],
            "ksdz_psnr_db": r["psnr_db"],
            "dominated": best is not None,
            "by": None if best is None else {
                "codec": best["codec"], "params": best["params"],
                "bpv": best["bpv"], "psnr_db": best["psnr_db"]},
        })
    return out


def run_rd(dataset_names, sizes, seed, top_ks=KSDZ_TOPK, tols=ZFP_TOL, steps=QUANT_STEP):
    points, unavailable = build_points(top_ks, tols, steps)
    rows = []
    for name in dataset_names:
        for N in sizes:
            dataset = ds.build_dataset(name, N, seed)
            for p in points:
                rows.append(measure(dataset, p))
    rivals = [f for f in RIVALS if f not in unavailable]
    verdicts = dominance(rows, rivals)
    env = capture_environment()
    env["packages"]["zfpy"] = None if "zfp_accuracy" in unavailable else _zfpy_version()
    return {
        "schema_version": "rd-1.0",
        "environment": env,
        "config": {"seed": seed, "sizes": sizes, "datasets": dataset_names,
                   "ksdz_top_k": list(top_ks), "zfp_tolerance": list(tols),
                   "quant_step": list(steps)},
        "unavailable": unavailable,
        "results": rows,
        "dominance": verdicts,
        "summary": {
            "ksdz_points": len(verdicts),
            "ksdz_dominated": sum(v["dominated"] for v in verdicts),
            "ksdz_not_dominated": sum(v["verdict"] == "not_dominated" for v in verdicts),
            "ksdz_no_rival_at_rate": sum(v["verdict"] == "no_rival_at_rate" for v in verdicts),
            "ksdz_lead_ge_1db": sum(v["verdict"] == "not_dominated" and v["margin_db"] >= 1.0
                                    for v in verdicts),
            "rivals": rivals,
        },
    }


def _zfpy_version():
    try:
        import zfpy
        return getattr(zfpy, "__version__", "unknown")
    except Exception:
        return None


def print_report(report):
    print(f"{'dataset':<20}{'N':>8}  {'codec':<14}{'param':>10}{'bpv':>9}{'PSNR':>8}{'Linf':>7}")
    for r in sorted(report["results"], key=lambda r: (r["dataset"], r["N"], r["codec"], r["bpv"])):
        (pv,) = r["params"].values()
        print(f"{r['dataset']:<20}{r['N']:>8}  {r['codec']:<14}{pv:>10}"
              f"{r['bpv']:>9.4f}{r['psnr_db']:>8.1f}{r['linf_error']:>7.0f}")
    print("\n== KSDZ dominance (rival with >= PSNR at <= bpv) ==")
    for v in report["dominance"]:
        by = v["by"]
        tag = (f"DOMINATED by {by['codec']} {by['params']} "
               f"({by['bpv']:.4f} bpv, {by['psnr_db']:.1f} dB)") if by else (
            v["verdict"] if v["margin_db"] is None
            else f"{v['verdict']} (lead {v['margin_db']:+.2f} dB)")
        print(f"{v['dataset']:<20}{v['N']:>8}  top_k={v['top_k']:<6}"
              f"{v['ksdz_bpv']:>9.4f} bpv {v['ksdz_psnr_db']:>6.1f} dB  {tag}")
    s = report["summary"]
    print(f"\n[*] KSDZ points: {s['ksdz_points']}; dominated {s['ksdz_dominated']}, "
          f"not dominated {s['ksdz_not_dominated']}, no rival at rate "
          f"{s['ksdz_no_rival_at_rate']}; lead >= 1 dB: {s['ksdz_lead_ge_1db']} "
          f"(rivals: {', '.join(s['rivals']) or 'none'})")
    for fam, why in report["unavailable"].items():
        print(f"[!] {fam} unavailable: {why}")


def main(argv=None):
    p = argparse.ArgumentParser(description="KSDZ rate-distortion benchmark vs ZFP.")
    p.add_argument("--all", action="store_true", help="Run every dataset (default).")
    p.add_argument("--datasets", nargs="+", choices=ds.dataset_names())
    p.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--output", default="rd.json")
    args = p.parse_args(argv)
    names = args.datasets or ds.dataset_names()
    report = run_rd(names, args.sizes, args.seed)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print_report(report)
    print(f"[*] Wrote {len(report['results'])} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
