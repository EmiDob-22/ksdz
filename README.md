# KSDZ — top-k FFT spectral sketch (lossy)

![License: AGPLv3](https://img.shields.io/badge/License-AGPLv3-red.svg)
![CI](https://github.com/EmiDob-22/ksdz/actions/workflows/ci.yml/badge.svg)

KSDZ turns a byte stream into a real signal, takes its FFT and keeps only the
`top_k` largest-magnitude coefficients. The output is a fixed-size
**spectral sketch**: `23 + 12·top_k` bytes, whatever the input length.

> **KSDZ is lossy.** Decompression does not give back the original bytes.
> It suits signals whose energy sits in a few frequencies, as a fixed-budget
> summary. It is **not** a replacement for gzip/zstd, and on high-entropy
> data it recovers almost nothing (see the benchmark below).

## How it works

1. `x[n] = byte[n] / 127.5 − 1`
2. `X = FFT(x)`. The DC bin (the mean level) is stored in the header and is
   never counted as one of the `top_k` bins.
3. Keep the `top_k` bins by `|X[k]|` (at most `N/2`), each stored as
   `(uint32 index, float32 re, float32 im)`.
4. Decompression rebuilds a Hermitian spectrum, runs the inverse FFT and maps
   back with the exact inverse of step 1, rounded and clipped to `[0, 255]`.
   Absolute scale and offset are kept.

Format v2: `b"KSDZ"`, version byte `2`, header `'<QHd'` (N, gene count, DC),
then the genes. Archives in format v1 (header `'<QH'`, no DC, min-max stretch
on decode) are still readable, and they decode exactly as before.

## Usage

```python
from ksdz_core import KSDZ_Quantum_Encoder
enc = KSDZ_Quantum_Encoder()
sketch = enc.compress(data, top_k=10)   # bytes, 23 + 12*top_k long
approx = enc.decompress(sketch)         # bytes, len(approx) == len(data)
```

## Benchmark

The `benchmarks/` suite compares KSDZ with lossless coders (zlib, zstd, lz4)
on five deterministic datasets, keeping the two classes apart: lossless coders
report a compression ratio and must round-trip exactly; KSDZ reports fidelity
(NRMSE, PSNR, exact-byte fraction, spectral distortion) and only a *pseudo*
size ratio. Every `results.json` records the seed, input SHA256, versions,
git commit and time, and validates against `benchmarks/results_schema.json`.

```bash
pip install -r benchmarks/requirements.txt
python benchmarks/benchmark_runner.py --all --repeat 3 --output results.json
```

Reference run on an x86_64 container (Python 3.13.18, NumPy 2.5.3, zstandard
0.26.0, N = 10⁶ bytes, top_k = 10, seed 1234, best-of-3, 2026-12-18, format
v2). These numbers come from a container, not from a phone. Throughput
depends on the machine; sizes and fidelity are deterministic. Sizes in bytes.

| dataset | KSDZ | zlib -9 | zstd -9 | KSDZ exact bytes | KSDZ PSNR | KSDZ NRMSE |
|:--|--:|--:|--:|--:|--:|--:|
| uniform_bytes | 143 | 1 000 316 | 1 000 033 | 0.40 % | 10.8 dB | 0.290 |
| gaussian_noise | 143 | 856 096 | 855 196 | 1.49 % | 19.6 dB | 0.104 |
| lorenz_trajectory | 143 | 346 219 | 185 457 | 0.74 % | 13.8 dB | 0.203 |
| random_walk | 143 | 127 513 | 136 360 | 2.82 % | 21.7 dB | 0.082 |
| sinusoidal_mixture | 143 | 6 714 | 6 209 | 1.34 % | 21.4 dB | 0.085 |

How to read the table:

- The KSDZ payload is 143 bytes everywhere because it is fixed by `top_k`,
  not by the data. Its quality is in the fidelity columns.
- On uniform bytes, 0.40 % exact bytes is the chance level (1/256 ≈ 0.39 %).
  The source coding theorem rules out lossless compression of i.i.d. uniform
  bytes, so a 143-byte payload has to mean the information is gone.
- An earlier version of this README claimed "99.99 % compression where GZIP
  fails". That figure compared the size of a lossy sketch with the size of
  lossless gzip output, which are different quantities. The claim has been
  withdrawn.
- The earlier device label was also wrong: the Galaxy S24 SM-S921B runs an
  Exynos 2400, not a Snapdragon 8 Gen 3.

### Rate–distortion against other lossy coders

Between lossy coders the fair comparison is quality (PSNR) at a given rate
(bits per value, bpv). `benchmarks/rate_distortion.py` sweeps each coder over
operating points on the same uint8 inputs:

- `ksdz_topk`: top_k ∈ {1, 3, 10, …, 3000};
- `zfp_accuracy`: [ZFP](https://github.com/LLNL/zfp) (`zfpy`) fixed-accuracy
  mode on float32, tolerance 0.5 … 256;
- `quant_zlib`: uniform quantization with step q, then zlib;
- `quant_delta_zlib`: the same quantization, then first differences (a 1-D
  Lorenzo predictor, the core idea of SZ), then zlib;
- `mean_only`: one byte, the rounded mean. This is the zero-information anchor.

For every KSDZ point the report gives a verdict:

- `dominated`: some rival reaches the same PSNR or better at the same rate or
  lower;
- `not_dominated`: cheaper rivals exist, but all of them have lower PSNR;
- `no_rival_at_rate`: the sweep has nothing as cheap, so it says nothing either
  way.

```bash
pip install -r benchmarks/requirements.txt -r benchmarks/requirements-zfp.txt
python benchmarks/rate_distortion.py --all --sizes 1000000 --output rd.json
```

Reference run: x86_64 container, Python 3.13.18, NumPy 2.5.3, zfpy 1.0.1,
N = 10⁶, seed 1234, 2026-12-18, KSDZ format v2. Sizes and PSNR are
deterministic. At N = 10⁶, KSDZ top_k = 10 costs 0.001 bpv and top_k = 1000
costs 0.096 bpv. Each verdict also records `margin_db`, the PSNR lead over the
best cheaper rival.

| dataset | KSDZ top_k=10 | KSDZ top_k=1000 | mean only | quant+delta+zlib, q=16 | ZFP, tol=256 |
|:--|--:|--:|--:|--:|--:|
| uniform_bytes | 10.8 dB | 0.096 bpv / 10.8 dB | 10.8 dB | 5.063 bpv / 34.8 dB | 4.92 bpv / 16.3 dB |
| gaussian_noise | 19.6 dB | 0.096 bpv / 19.7 dB | 19.6 dB | 3.580 bpv / 34.8 dB | 4.32 bpv / 18.8 dB |
| lorenz_trajectory | 13.8 dB | 0.096 bpv / 14.8 dB | 13.8 dB | 0.432 bpv / 34.8 dB | 3.92 bpv / 21.3 dB |
| random_walk | 21.7 dB | 0.096 bpv / 41.1 dB | 12.6 dB | 0.085 bpv / 34.9 dB | 3.80 bpv / 21.3 dB |
| sinusoidal_mixture | 21.4 dB | 0.096 bpv / 44.4 dB | 12.0 dB | 0.011 bpv / 35.0 dB | 3.72 bpv / 21.8 dB |

Out of 40 KSDZ points, 7 are dominated, 33 are not dominated and 0 have no
rival at their rate. Only 12 of the 33 lead the best cheaper rival by 1 dB or
more. What the run shows:

- **Format v2 fixed the loss to the mean.** In format v1, 30 of 40 points
  were dominated, 24 of them by a single byte holding the mean. The cause was
  that v1 dropped the DC bin and stretched the reconstruction to the full
  0–255 range. v2 stores DC and inverts the byte mapping exactly, so its
  output is an orthogonal projection and its MSE cannot exceed the mean's (up
  to rounding). A test now asserts this.
- **Most "not dominated" points on noise are a tie with the mean.** On uniform
  bytes, Gaussian noise and the Lorenz trajectory, KSDZ leads the mean by less
  than 1 dB, so it carries almost no information there.
- **Where KSDZ really wins.** Its 12 points with a lead of 1 dB or more are
  all on the random walk (top_k 1–1000, up to +19.2 dB) and the sinusoid
  (top_k 1–100, up to +16.7 dB), at ≤ 0.1 bpv. This is the low-rate regime of
  smooth or periodic signals. Above that, quantization with delta coding and
  zlib wins (4 of the 7 dominated points).
- **ZFP is the wrong rival for 1-D data.** ZFP works on 4-value blocks in 1-D,
  so even at a tolerance of 256 it costs 3.7–4.9 bpv. It is built for 2-D and
  3-D fields. A fair 1-D state-of-the-art comparison needs SZ3, which has no
  pip wheel; that comparison is still to be done.
- zfpy 1.0.1's fixed-rate mode aborted the process on 1-D input in our
  container, so only fixed-accuracy mode is used.
- zfpy has no Termux wheel, so it lives in `requirements-zfp.txt`. Without
  it, ZFP rows are reported as `unavailable`.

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
level), the kept DC term and v1 compatibility, the never-worse-than-mean bound, malformed input, `imprint()` and determinism.
`tests/test_benchmarks.py` checks the benchmark suite (class separation,
schema, uniform-bytes anchor) and `tests/test_omega_16d_quantum.py` the demo.
CI runs them on x86_64 and on arm64 for Python 3.11–3.14, then runs the
benchmark and uploads its JSON.

## Research notes

`docs/` holds a mathematical study of KSDZ: an operator model
(`operator_model.md`), a rate–distortion sweep over `top_k`
(`rate_distortion.md`), whether the decay exponent α is meaningful
(`spectral_compressibility.md`), its mapping to best k-term approximation in
the literature (`literature_mapping.md`), and a retrospective of which claims
were verified or falsified (`research_retrospective.md`).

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
