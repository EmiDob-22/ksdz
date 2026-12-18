# KSDZ — top-k FFT spectral sketch (lossy)

![License: AGPLv3](https://img.shields.io/badge/License-AGPLv3-red.svg)
![CI](https://github.com/EmiDob-22/ksdz/actions/workflows/ci.yml/badge.svg)

KSDZ turns a byte stream into a real signal, takes its FFT and keeps only the
`top_k` largest-magnitude coefficients. The output is a fixed-size
**spectral sketch**: `10 + 12·top_k` bytes, whatever the input length.

> **KSDZ is lossy.** Decompression does not give back the original bytes.
> It suits signals whose energy sits in a few frequencies, as a fixed-budget
> summary. It is **not** a replacement for gzip/zstd, and on high-entropy
> data it recovers almost nothing (see the benchmark below).

## How it works

1. `x[n] = byte[n] / 127.5 − 1`
2. `X = FFT(x)`; the DC bin is zeroed, so the mean level is not stored.
3. Keep the `top_k` bins by `|X[k]|` (at most `N/2`), each stored as
   `(uint32 index, float32 re, float32 im)`, after a header `(uint64 N, uint16 k)`.
4. Decompression rebuilds a Hermitian spectrum, runs the inverse FFT and
   min-max rescales the result to `[0, 255]`. Absolute scale and offset are
   therefore not kept either.

## Usage

```python
from ksdz_core import KSDZ_Quantum_Encoder
enc = KSDZ_Quantum_Encoder()
sketch = enc.compress(data, top_k=10)   # bytes, 10 + 12*top_k long
approx = enc.decompress(sketch)         # bytes, len(approx) == len(data)
```

## Benchmark

Run `python bench/bench_ksdz.py --json results.json`. It uses a fixed seed,
best-of-k timing, and records the platform and versions.

Reference run on an x86_64 CI-style container (Python 3.13, NumPy 2.5,
N = 10⁶ bytes, top_k = 10, seed 0, best-of-3, 2026-12-18). These numbers come
from a container, not from a phone. Throughput depends on the machine. Sizes,
exactness and PSNR are deterministic.

| dataset | input | KSDZ | zlib -9 | lossless | exact bytes | PSNR |
|:--|--:|--:|--:|:--:|--:|--:|
| random uint8 | 1 000 000 | 130 | 1 000 316 | no | 0.38 % | 9.7 dB |
| sine uint8 | 1 000 000 | 130 | 5 974 | no | 1.17 % | 22.4 dB |
| noisy sine float32 | 1 000 000 | 130 | 874 840 | no | 0.50 % | 11.9 dB |

How to read the table:

- On random data, 0.38 % exact bytes is the chance level (1/256 ≈ 0.39 %).
  The source coding theorem rules out lossless compression of i.i.d. uniform
  bytes, so a 130-byte payload has to mean the information is gone.
- An earlier version of this README claimed "99.99 % compression where GZIP
  fails". That figure compared the size of a lossy sketch with the size of
  lossless gzip output, which are different quantities. The claim has been
  withdrawn.
- The earlier device label was also wrong: the Galaxy S24 SM-S921B runs an
  Exynos 2400, not a Snapdragon 8 Gen 3.

## Demo note

`omega_16d_quantum.py` calls `imprint()` before `compress()`. `imprint()`
overwrites FFT bins 1, 3 and 8 with large synthetic tones
(`strength = 2·N`), so the sketch is dominated by those injected tones, not
by the trajectory. Its printed "Ratio" is the payload size ratio, not a
fidelity measure.

## Tests and CI

```bash
pip install -r requirements-dev.txt
pytest -q
```

`tests/test_ar1_guard.py` covers the Claude Code AR1 hooks in `.claude/`. The core tests pin down the format (payload size), the round-trip type and
length, an analytic anchor (a pure cosine at bin `k0` must select `k0` with
`|X| = A·N/2`), the documented lossiness (random input stays at chance
level), the dropped DC term, and determinism. CI runs them on x86_64 and on
arm64 for Python 3.11–3.14, then runs the benchmark and uploads its JSON.

## Claude Code AR1 hooks

`.claude/` holds project hooks that enforce the AR1 / Termux rules while
Claude Code works in this repo. To enable them for every project:

```bash
python tools/install_ar1_hooks.py           # merge into ~/.claude/settings.json (backup kept)
python tools/install_ar1_hooks.py --remove  # undo
```

## License: AGPLv3

This software is licensed under the **GNU Affero General Public License v3.0
(AGPLv3)**. For proprietary or SaaS use without AGPL obligations, see
[COMMERCIAL_OFFER.md](COMMERCIAL_OFFER.md).
