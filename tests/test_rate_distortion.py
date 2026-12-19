# Copyright (C) 2025 Senior AI Architect.
# Licensed under AGPLv3. For commercial licensing, contact the author.

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks"))

import datasets as ds  # noqa: E402
import metrics as mx  # noqa: E402
import rate_distortion as rd  # noqa: E402


def _arr(name="random_walk", N=4096, seed=7):
    return ds.build_dataset(name, N, seed).array


def test_quant_delta_matches_quant_distortion():
    # Delta coding is lossless on the quantized indices, so both coders must
    # reconstruct identically; only the rate may differ.
    a = _arr()
    for step in (2, 16, 128):
        _, r1 = rd.QuantZlibPoint(step).run(a)
        _, r2 = rd.QuantDeltaZlibPoint(step).run(a)
        assert np.array_equal(r1, r2)
        assert np.max(np.abs(a.astype(int) - r1.astype(int))) <= step // 2


def test_quant_delta_cheaper_on_smooth_signal():
    a = _arr("sinusoidal_mixture", 65536, 1234)
    n1, _ = rd.QuantZlibPoint(4).run(a)
    n2, _ = rd.QuantDeltaZlibPoint(4).run(a)
    assert n2 < n1


def test_mean_only_analytic_anchor():
    # Non-circular anchor: for i.i.d. uniform bytes, predicting the mean gives
    # MSE = Var(U{0..255}) = (256^2 - 1) / 12, so PSNR = 10 log10(255^2 / Var).
    a = ds.build_dataset("uniform_bytes", 1 << 18, 1234).array
    nbytes, recon = rd.MeanOnlyPoint().run(a)
    assert nbytes == 1 and len(set(recon.tolist())) == 1
    expected = 10 * math.log10(255.0 ** 2 / ((256 ** 2 - 1) / 12.0))
    assert abs(mx.psnr_db(a, recon) - expected) < 0.05


def test_zfp_tolerance_is_respected():
    zfpy = pytest.importorskip("zfpy")  # noqa: F841
    a = _arr()
    for tol in (1, 8, 64):
        _, recon = rd.ZfpPoint(tol).run(a)
        # ZFP bounds the float error by tol; rounding to uint8 adds <= 0.5.
        assert np.max(np.abs(a.astype(float) - recon)) <= tol + 0.5


def _row(codec, bpv, psnr, top_k=None):
    return {"dataset": "d", "N": 1, "codec": codec, "bpv": bpv, "psnr_db": psnr,
            "params": {"top_k": top_k} if top_k is not None else {"step": 1}}


def test_dominance_three_verdicts():
    rows = [
        _row("ksdz_topk", 1.0, 20.0, top_k=1),   # dominated: rival 0.5 bpv, 25 dB
        _row("ksdz_topk", 0.6, 30.0, top_k=2),   # rival cheaper but worse
        _row("ksdz_topk", 0.1, 10.0, top_k=3),   # no rival at <= 0.1 bpv
        _row("quant_zlib", 0.5, 25.0),
    ]
    v = {x["top_k"]: x for x in rd.dominance(rows, ["quant_zlib"])}
    assert v[1]["verdict"] == "dominated" and v[1]["by"]["bpv"] == 0.5
    assert v[2]["verdict"] == "not_dominated" and v[2]["by"] is None
    assert v[2]["margin_db"] == 5.0 and v[3]["margin_db"] is None
    assert v[3]["verdict"] == "no_rival_at_rate"


def test_run_rd_small_report():
    rep = rd.run_rd(["sinusoidal_mixture", "uniform_bytes"], [4096], 1234,
                    top_ks=[1, 10], tols=[8], steps=[16])
    fams = {r["codec"] for r in rep["results"]}
    assert {"ksdz_topk", "quant_zlib", "quant_delta_zlib", "mean_only"} <= fams
    if "zfp_accuracy" in rep["unavailable"]:
        assert "zfp_accuracy" not in rep["summary"]["rivals"]
    else:
        assert "zfp_accuracy" in fams
    for r in rep["results"]:
        assert r["bpv"] > 0 and math.isfinite(r["bpv"])
        assert r["input_sha256"]
    s = rep["summary"]
    assert s["ksdz_points"] == 4
    assert s["ksdz_dominated"] + s["ksdz_not_dominated"] + s["ksdz_no_rival_at_rate"] == 4


def test_cli_writes_json(tmp_path):
    out = tmp_path / "rd.json"
    assert rd.main(["--datasets", "random_walk", "--sizes", "2048", "--output", str(out)]) == 0
    import json
    rep = json.loads(out.read_text())
    assert rep["schema_version"] == "rd-1.0" and rep["dominance"]
