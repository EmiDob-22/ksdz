# Copyright (C) 2025 Senior AI Architect.
# Licensed under AGPLv3. For commercial licensing, contact the author.
"""metrics.py against values worked out by hand.

The README table prints these metrics. Before this file only PSNR was compared
with a known non-zero value."""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks"))
import metrics as mx  # noqa: E402

X = bytes([10, 20, 30, 40])
Y = bytes([13, 20, 26, 40])          # differences -3, 0, 4, 0


def test_error_metrics():
    assert mx.l2_error(X, Y) == pytest.approx(5.0)                # sqrt(9 + 16)
    assert mx.linf_error(X, Y) == 4.0
    assert mx.rmse(X, Y) == pytest.approx(2.5)                    # sqrt(25 / 4)
    assert mx.nrmse(X, Y) == pytest.approx(2.5 / 30)              # range of X is 30
    assert mx.exact_byte_frac(X, Y) == 0.5
    assert mx.psnr_db(X, Y) == pytest.approx(10 * math.log10(255 ** 2 / 6.25))


def test_spectral_distortion():
    """A constant c of length 4 has one non-zero FFT bin: 4c."""
    a, b = bytes([5] * 4), bytes([2] * 4)
    assert mx.spectral_distortion(a, b) == pytest.approx(12.0)             # |20 - 8|
    assert mx.spectral_distortion_normalized(a, b) == pytest.approx(0.6)   # 12 / 20


def test_compression_ratio():
    assert mx.compression_ratio(100, 25) == 0.75
    assert mx.compression_ratio(100, 110) == pytest.approx(-0.1)
    assert mx.compression_ratio(1, 1) == 0.0


def test_report_holds_every_metric_of_the_same_pair():
    assert mx.reconstruction_metrics(X, Y) == {
        "l2_error": mx.l2_error(X, Y), "linf_error": mx.linf_error(X, Y), "rmse": mx.rmse(X, Y),
        "nrmse": mx.nrmse(X, Y), "spectral_distortion": mx.spectral_distortion(X, Y),
        "spectral_distortion_normalized": mx.spectral_distortion_normalized(X, Y),
        "exact_byte_frac": 0.5, "psnr_db": mx.psnr_db(X, Y), "length_match": 1}


@pytest.mark.parametrize("name", ["l2_error", "linf_error", "rmse", "nrmse", "spectral_distortion",
                                  "spectral_distortion_normalized", "exact_byte_frac", "psnr_db"])
def test_lengths(name):
    f = getattr(mx, name)
    assert math.isnan(f(b"", b"")) and not math.isnan(f(b"\x07", b"\x09"))
    assert f(X, Y + b"\xff\xff") == f(X, Y) and f(X + b"\xff\xff", Y) == f(X, Y)   # cut to the common length


def test_length_mismatch_is_reported():
    assert mx.reconstruction_metrics(X, Y + b"\x00")["length_match"] == 0


def test_empty_original_has_no_ratio():
    assert math.isnan(mx.compression_ratio(0, 5))


def test_flat_signals_keep_a_positive_finite_error():
    """A flat original has range 0 (an all-zero one has an empty spectrum), so
    the small constant in the denominator decides the sign."""
    for value in (mx.nrmse(bytes([5] * 4), bytes([6] * 4)), mx.spectral_distortion_normalized(bytes(4), bytes([1] * 4))):
        assert value > 0 and math.isfinite(value)
