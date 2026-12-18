# Copyright (C) 2025 Senior AI Architect.
# Licensed under AGPLv3. For commercial licensing, contact the author.
"""Tests for the benchmarks/ suite: class separation, schema, anchors."""
import json
import os
import sys

import numpy as np
import pytest

BENCH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks")
sys.path.insert(0, BENCH)

import benchmark_runner as br  # noqa: E402
import datasets as ds  # noqa: E402
import metrics as mx  # noqa: E402


@pytest.fixture(scope="module")
def report():
    return br.run_suite(ds.dataset_names(), [4096], seed=1234, top_k=10, repeat=1)


def test_every_dataset_and_codec_has_a_row(report):
    rows = {(r["dataset"], r["codec"]) for r in report["results"]}
    assert len(rows) == len(ds.dataset_names()) * len(report["config"]["codecs"])


def test_lossless_rows_roundtrip_exactly(report):
    ok = [r for r in report["results"] if r["class"] == "lossless" and r["status"] == "ok"]
    assert ok and all(r["roundtrip_ok"] for r in ok)
    assert {"zlib_l6", "zlib_l9"} <= {r["codec"] for r in ok}


def test_classes_never_mix(report):
    br.assert_no_class_mixing(report)
    bad = json.loads(json.dumps(report))
    lossy = next(r for r in bad["results"] if r["class"] == "lossy_transform")
    lossy["compression_ratio"] = 0.99
    with pytest.raises(AssertionError):
        br.assert_no_class_mixing(bad)


def test_report_validates_against_schema(report):
    jsonschema = pytest.importorskip("jsonschema")
    with open(os.path.join(BENCH, "results_schema.json")) as f:
        schema = json.load(f)
    jsonschema.validate(json.loads(json.dumps(report)), schema)


def test_uniform_bytes_anchor(report):
    """Analytic anchors: lossless coders cannot shrink i.i.d. uniform bytes;
    KSDZ recovers them only at chance level (1/256)."""
    rows = [r for r in report["results"] if r["dataset"] == "uniform_bytes" and r["status"] == "ok"]
    for r in rows:
        if r["class"] == "lossless":
            assert r["compression_ratio"] <= 0.01
        else:
            assert not r["lossless_roundtrip"]
            assert r["exact_byte_frac"] < 0.02


def test_datasets_are_deterministic():
    for name in ds.dataset_names():
        assert ds.build_dataset(name, 1000, 3).sha256 == ds.build_dataset(name, 1000, 3).sha256


def test_metrics_exact_reconstruction():
    x = np.arange(256, dtype=np.uint8).tobytes()
    assert mx.exact_byte_frac(x, x) == 1.0
    assert mx.psnr_db(x, x) == float("inf")
    assert mx.rmse(x, x) == 0.0


def test_metrics_known_psnr():
    a = np.zeros(100, dtype=np.uint8).tobytes()
    b = np.full(100, 1, dtype=np.uint8).tobytes()
    assert mx.psnr_db(a, b) == pytest.approx(20 * np.log10(255), rel=1e-12)  # MSE = 1


def test_cli_writes_json(tmp_path):
    out = tmp_path / "r.json"
    assert br.main(["--datasets", "sinusoidal_mixture", "--sizes", "512", "--repeat", "1",
                    "--output", str(out)]) == 0
    assert json.loads(out.read_text())["config"]["repeat"] == 1
