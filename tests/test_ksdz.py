# Copyright (C) 2025 Senior AI Architect.
# Licensed under AGPLv3. For commercial licensing, contact the author.
"""Contract tests for KSDZ_Quantum_Encoder.

KSDZ keeps the top-k FFT coefficients of the byte signal. It is a LOSSY
spectral sketch, not a lossless compressor. These tests pin down what the
code actually does, so that README claims stay tied to executable evidence.
"""
import os
import struct
import sys
import zlib

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ksdz_core import KSDZ_Quantum_Encoder  # noqa: E402

HEADER = 5 + struct.calcsize("<QHd")  # v2: b"KSDZ" + version + (N, k, DC) = 23 bytes
GENE = struct.calcsize("<Iff")   # 12 bytes
SEED = 0


@pytest.fixture
def enc():
    return KSDZ_Quantum_Encoder()


def _u8(b):
    return np.frombuffer(b, dtype=np.uint8).astype(np.float64)


def psnr(a, b):
    mse = float(np.mean((_u8(a) - _u8(b)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


# --- format contract ------------------------------------------------------

@pytest.mark.parametrize("n,k", [(64, 10), (1000, 10), (4096, 100), (6, 10)])
def test_payload_size_is_header_plus_k_genes(enc, n, k):
    data = np.random.default_rng(SEED).bytes(n)
    c = enc.compress(data, top_k=k)
    kk = min(k, n // 2)
    assert len(c) == HEADER + GENE * kk


@pytest.mark.parametrize("n", [1, 7, 1000, 100_000])
def test_roundtrip_returns_bytes_of_original_length(enc, n):
    data = np.random.default_rng(SEED).bytes(n)
    out = enc.decompress(enc.compress(data))
    assert isinstance(out, bytes)
    assert len(out) == n


def test_payload_size_independent_of_input_length(enc):
    rng = np.random.default_rng(SEED)
    sizes = {len(enc.compress(rng.bytes(n))) for n in (1_000, 10_000, 1_000_000)}
    assert sizes == {HEADER + GENE * 10}


# --- analytic anchor (non-circular) ---------------------------------------
# For x[n] = A*cos(2*pi*k0*n/N), the DFT has exactly two non-zero bins,
# k0 and N-k0, each with magnitude A*N/2. This is textbook, not derived
# from KSDZ, so it independently checks the spectral selection.

def test_single_tone_selects_analytic_bin(enc):
    N, k0 = 4096, 37
    n = np.arange(N)
    data = np.round(127.5 + 100 * np.cos(2 * np.pi * k0 * n / N)).astype(np.uint8).tobytes()
    c = enc.compress(data, top_k=1)
    idx, re, im = struct.unpack("<Iff", c[HEADER:HEADER + GENE])
    assert idx in (k0, N - k0)
    expected = (100 / 127.5) * N / 2
    assert abs(np.hypot(re, im) - expected) / expected < 0.01


def test_single_tone_reconstruction_is_good(enc):
    N, k0 = 4096, 37
    n = np.arange(N)
    data = np.round(127.5 + 100 * np.cos(2 * np.pi * k0 * n / N)).astype(np.uint8).tobytes()
    out = enc.decompress(enc.compress(data, top_k=1))
    # v2 keeps DC and inverts _to_signal exactly, so absolute values survive
    # up to float32 gene precision and rounding.
    assert np.max(np.abs(_u8(data) - _u8(out))) <= 1
    assert psnr(data, out) > 50


# --- lossiness is explicit ------------------------------------------------

def test_random_data_is_not_recovered(enc):
    """High-entropy input: reconstruction is at chance level.

    Source coding theorem: i.i.d. uniform bytes cannot be losslessly
    compressed below 8 bits/byte. KSDZ's small payload therefore implies
    near-total information loss, which this test asserts.
    """
    data = np.random.default_rng(SEED).bytes(100_000)
    out = enc.decompress(enc.compress(data))
    assert out != data
    exact = float(np.mean(_u8(data) == _u8(out)))
    assert exact < 0.02          # chance level is 1/256 ~ 0.0039
    assert psnr(data, out) < 12  # dB; essentially no signal recovered


def test_zlib_is_lossless_baseline(enc):
    data = np.random.default_rng(SEED).bytes(10_000)
    assert zlib.decompress(zlib.compress(data, 9)) == data


def test_dc_component_is_kept(enc):
    """v2 stores the DC term in the header (it is never a gene), so a flat
    signal keeps its level. v1 dropped it and returned a different level."""
    data = bytes([200]) * 1024
    out = enc.decompress(enc.compress(data))
    assert out == data


@pytest.mark.parametrize("name", ["uniform", "gaussian"])
@pytest.mark.parametrize("k", [1, 10, 100])
def test_never_worse_than_mean(enc, name, k):
    """Projection argument: the reconstruction is the orthogonal projection on
    {DC} + top-k bins, so its MSE cannot exceed the mean predictor's MSE (up to
    rounding to uint8). v1 failed this on noise-like data."""
    rng = np.random.default_rng(SEED)
    if name == "uniform":
        data = rng.bytes(65536)
    else:
        data = np.clip(np.rint(127.5 + 40 * rng.standard_normal(65536)), 0, 255).astype(np.uint8).tobytes()
    out = enc.decompress(enc.compress(data, top_k=k))
    mean = bytes([int(np.rint(_u8(data).mean()))]) * len(data)
    assert psnr(data, out) >= psnr(data, mean) - 0.05


def test_v1_archive_still_decodes(enc):
    """A v1 archive ('<QH' header, no magic, no DC) decodes with the old
    min/max stretch, so files written before v2 stay readable."""
    N, k0 = 256, 5
    n = np.arange(N)
    sig = np.cos(2 * np.pi * k0 * n / N)
    X = np.fft.fft(sig)[k0]
    v1 = struct.pack("<QH", N, 1) + struct.pack("<Iff", k0, float(X.real), float(X.imag))
    out = _u8(enc.decompress(v1))
    assert out.size == N and out.min() == 0 and out.max() >= 254   # stretched
    assert np.corrcoef(out, sig)[0, 1] > 0.999


def test_v2_header_layout(enc):
    c = enc.compress(bytes(range(256)) * 4, top_k=3)
    assert c[:4] == b"KSDZ" and c[4] == 2
    N, k, dc = struct.unpack("<QHd", c[5:HEADER])
    assert (N, k) == (1024, 3)
    assert abs(dc - sum(b / 127.5 - 1.0 for b in range(256)) * 4) < 1e-6


def test_unsupported_version_raises(enc):
    bad = b"KSDZ" + bytes([9]) + struct.pack("<QHd", 4, 0, 0.0)
    with pytest.raises(ValueError, match="version"):
        enc.decompress(bad)


# --- determinism ----------------------------------------------------------

def test_compress_is_deterministic(enc):
    data = np.random.default_rng(SEED).bytes(50_000)
    assert enc.compress(data) == enc.compress(data)


# --- malformed input (from claude/test-coverage-analysis + claude/todo-implementation)

def test_decompress_out_of_bounds_index_raises_value_error(enc):
    payload = struct.pack("<QH", 4, 1) + struct.pack("<Iff", 999, 1.0, 2.0)
    with pytest.raises(ValueError, match="out of range"):
        enc.decompress(payload)


@pytest.mark.parametrize("payload", [
    b"", b"\x00\x01\x02", struct.pack("<QH", 128, 5),
    b"KSDZ\x02" + struct.pack("<QH", 128, 5),
    b"KSDZ\x02" + struct.pack("<QHd", 128, 5, 0.0)])
def test_decompress_truncated_input_raises(enc, payload):
    with pytest.raises(struct.error):
        enc.decompress(payload)


# --- imprint and _to_bytes ------------------------------------------------

def test_imprint_is_deterministic_bytes_of_same_length(enc):
    data = np.random.default_rng(SEED).bytes(64)
    a, b = enc.imprint(data), enc.imprint(data)
    assert isinstance(a, bytes) and a == b and len(a) == len(data)


def test_imprint_boosts_lotus_frequencies(enc):
    data = np.random.default_rng(SEED).bytes(64)
    spec = np.abs(np.fft.fft(enc._to_signal(enc.imprint(data))))
    spec[0] = 0
    top = set(np.argsort(spec)[-2 * len(enc.lotus_freqs):])
    for k in enc.lotus_freqs:
        assert k in top and (len(spec) - k) in top


def test_to_bytes_constant_signal_maps_to_128(enc):
    assert enc._to_bytes(np.zeros(16)) == bytes([128]) * 16


def test_to_bytes_stretches_to_full_range(enc):
    assert _u8(enc._to_bytes(np.array([-10.0, 0.0, 10.0]))).tolist() == [0, 127, 255]
