# Copyright (C) 2025 Senior AI Architect.
# Licensed under AGPLv3. For commercial licensing, contact the author.
"""Behaviour that test_ksdz.py did not check: small changes of ksdz_core.py
that break it passed the whole earlier suite."""
import os
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ksdz_core import KSDZ_Quantum_Encoder  # noqa: E402


@pytest.fixture
def enc():
    return KSDZ_Quantum_Encoder()


def _u8(b):
    return np.frombuffer(b, dtype=np.uint8).astype(np.float64)


def _tone(N, k0, phase, amplitude=100.0):
    n = np.arange(N)
    return np.rint(127.5 + amplitude * np.cos(2 * np.pi * k0 * n / N + phase)).astype(np.uint8).tobytes()


@pytest.mark.parametrize("phase", [np.pi / 4, np.pi / 2, np.pi, 3 * np.pi / 2])
@pytest.mark.parametrize("k0", [1, 37])
def test_phase_survives_the_roundtrip(enc, k0, phase):
    """Only at phase 0 is the coefficient of a cosine real and positive. Other
    phases need its sign (pi) or its imaginary part (the rest)."""
    data = _tone(4096, k0, phase)
    out = enc.decompress(enc.compress(data, top_k=1))
    assert np.max(np.abs(_u8(data) - _u8(out))) <= 1


def test_one_coefficient_restores_both_halves_of_the_spectrum(enc):
    """One stored coefficient X at index 1 of N has to give the real wave
    2|X|/N cos(2 pi n/N + arg X); textbook inverse DFT, not KSDZ code."""
    N, X = 64, 12.0 - 9.0j
    blob = b"KSDZ\x02" + struct.pack("<QHd", N, 1, 0.0) + struct.pack("<Iff", 1, X.real, X.imag)
    wave = 2 * abs(X) / N * np.cos(2 * np.pi * np.arange(N) / N + np.angle(X))
    assert _u8(enc.decompress(blob)).tolist() == np.rint((wave + 1) * 127.5).tolist()


def test_values_outside_the_range_are_clipped_not_wrapped(enc):
    """2.0 * cos overshoots [-1, 1]; the bytes have to saturate at 0 and 255."""
    N = 64
    blob = b"KSDZ\x02" + struct.pack("<QHd", N, 1, 0.0) + struct.pack("<Iff", 1, float(N), 0.0)
    wave = 2.0 * np.cos(2 * np.pi * np.arange(N) / N)
    out = _u8(enc.decompress(blob))
    assert set(out[wave > 1]) == {255.0} and set(out[wave < -1]) == {0.0}


def test_v1_archive_is_stretched_whatever_its_amplitude(enc):
    """v1 promised the min/max stretch. With amplitude 0.3 it differs from the
    v2 mapping; with amplitude 1 the two cannot be told apart."""
    N, k0 = 256, 5
    X = np.fft.fft(0.3 * np.cos(2 * np.pi * k0 * np.arange(N) / N))[k0]
    out = _u8(enc.decompress(struct.pack("<QH", N, 1) + struct.pack("<Iff", k0, float(X.real), float(X.imag))))
    assert (out.min(), out.max()) == (0, 255)


@pytest.mark.parametrize("n,k", [(1000, 0), (1, 10)])
def test_no_room_for_coefficients_means_header_only(enc, n, k):
    assert len(enc.compress(bytes(range(250)) * 4 if n == 1000 else b"\x07", top_k=k)) == 5 + struct.calcsize("<QHd")


def test_index_equal_to_the_length_is_reported_as_corrupt(enc):
    with pytest.raises(ValueError, match="out of range"):
        enc.decompress(struct.pack("<QH", 4, 1) + struct.pack("<Iff", 4, 1.0, 2.0))


def test_imprint_frequencies_and_strength_are_fixed(enc):
    """Written out on purpose: reading them from the object under test would
    accept any value."""
    N = 4096
    data = _tone(N, 300, 0.0, amplitude=20.0)
    spec = np.abs(np.fft.fft(_u8(enc.imprint(data))))[1:N // 2]
    assert sorted(1 + np.argsort(spec)[-3:]) == [1, 3, 8]
    # each mark is N * 2.0, the tone 20/127.5 * N/2, and the stretch keeps the ratio
    assert spec[2] / spec[299] == pytest.approx(2.0 / (20 / 127.5 / 2), rel=0.02)


@pytest.mark.parametrize("n,expected", [
    (1, [127]),                                     # no mark fits: -1 + 128
    (2, [255, 0]), (3, [255, 0, 0]),                # mark 1 only
    (8, [255, 128, 128, 128, 0, 128, 128, 128])])   # marks 1 and 3
def test_imprint_on_data_shorter_than_the_marks(enc, n, expected):
    assert np.max(np.abs(_u8(enc.imprint(bytes(n))) - expected)) <= 1


def test_dc_is_never_stored_as_a_coefficient(enc):
    """README: the DC bin is never counted as one of the top_k bins, not even
    when every other bin is tiny."""
    blob = enc.compress(bytes([200]) * 63 + bytes([201]), top_k=3)
    assert 0 not in [struct.unpack_from("<I", blob, 23 + 12 * i)[0] for i in range(3)]


def test_a_file_holding_index_0_is_read(enc):
    """Files of flat signals can hold bin 0: when all bins are zero the sort
    may pick any of them. Value 4 over 8 samples is the constant 0.5."""
    blob = b"KSDZ\x02" + struct.pack("<QHd", 8, 1, 0.0) + struct.pack("<Iff", 0, 4.0, 0.0)
    assert enc.decompress(blob) == bytes([191]) * 8                # rint(1.5 * 127.5)


# --- compress() after the fix: one coefficient per frequency, empty input ---

@pytest.mark.parametrize("n", [2, 3, 64, 1000, 1001])
@pytest.mark.parametrize("k", [1, 2, 10, 10_000])
def test_every_frequency_is_stored_once(enc, n, k):
    blob = enc.compress(np.random.default_rng(0).bytes(n), top_k=k)
    idx = [struct.unpack_from("<I", blob, 23 + 12 * i)[0] for i in range((len(blob) - 23) // 12)]
    assert len(idx) == min(k, n // 2) == len({min(i, n - i) for i in idx})


def test_all_frequencies_restore_the_data(enc):
    """With room for every frequency only float32 rounding is left."""
    for n in (1000, 1001):
        data = np.random.default_rng(0).bytes(n)
        assert enc.decompress(enc.compress(data, top_k=n)) == data


def test_empty_input(enc):
    assert enc.decompress(enc.compress(b"")) == b"" == enc.imprint(b"")


def test_coefficients_of_an_empty_signal_are_corrupt(enc):
    with pytest.raises(ValueError, match="out of range"):
        enc.decompress(b"KSDZ\x02" + struct.pack("<QHd", 0, 1, 0.0) + struct.pack("<Iff", 0, 1.0, 0.0))


# --- the length in the header is not trusted --------------------------------

@pytest.mark.parametrize("blob", [b"KSDZ\x02" + struct.pack("<QHd", 1000, 0, 0.0), struct.pack("<QH", 1000, 0)])
def test_max_size_is_the_longest_output_allowed(enc, blob):
    assert len(enc.decompress(blob, max_size=1000)) == 1000
    with pytest.raises(ValueError, match="claims 1000 bytes of output, more than max_size=999"):
        enc.decompress(blob, max_size=999)


def test_default_limit_is_8_mib(enc):
    """Written out on purpose: 2**23 bytes of output need up to 1.3 GB."""
    with pytest.raises(ValueError, match="claims 8388609 bytes of output, more than max_size=8388608"):
        enc.decompress(b"KSDZ\x02" + struct.pack("<QHd", 2**23 + 1, 0, 0.0))


def test_one_wrong_bit_in_the_length(enc):
    blob = bytearray(enc.compress(bytes(range(250)) * 4))
    blob[12] ^= 0x80                                               # the highest bit of N
    with pytest.raises(ValueError, match="more than max_size"):
        enc.decompress(bytes(blob))


def test_a_file_of_another_kind(enc):
    """Without the magic it is read as v1, and its first 8 bytes as the length."""
    with pytest.raises(ValueError, match="more than max_size"):
        enc.decompress(b"\x89PNG\r\n\x1a\n" + bytes(100))


def test_benchmarks_are_not_limited(enc, monkeypatch):
    """--sizes may be larger than the default limit."""
    from benchmarks.ksdz_adapter import KsdzTransform
    monkeypatch.setattr(KSDZ_Quantum_Encoder.decompress, "__defaults__", (100,))
    codec, data = KsdzTransform(top_k=5), bytes(range(250)) * 4
    assert len(codec.decode(codec.encode(data))) == 1000
    with pytest.raises(ValueError, match="max_size=100"):
        enc.decompress(enc.compress(data))


def test_flat_signals_never_store_bin_0(enc):
    """All bins are zero, so only an explicit exclusion keeps DC out."""
    for n in range(2, 300):
        blob = enc.compress(bytes(n), top_k=10)
        assert 0 not in [struct.unpack_from("<I", blob, 23 + 12 * i)[0] for i in range(min(10, n // 2))]
