# CLAUDE.md

Guidance for AI assistants (Claude Code and others) working in this repository.

## What this is

**KSDZ** is a small Python library that treats bytes as a 1-D signal, takes its
FFT and keeps only the `top_k` largest-magnitude bins ("genes"). The output is a
fixed-size **lossy spectral sketch** (`23 + 12·top_k` bytes, format v2). For signals with a
few dominant frequencies it is a compact summary; for general or high-entropy
data almost nothing survives. It is not a lossless compressor.

The README once advertised "99.99% compression where GZIP fails" and "~9.2 MB/s
on S24". Both were withdrawn: the first compared a lossy sketch with lossless
output, the second had no procedure (see `docs/research_retrospective.md`). Do
not reintroduce a headline number that is not backed by a `results.json` run.

This is a research / demonstration codebase, not a production-hardened library.

## Layout

| Path | Purpose |
| :--- | :--- |
| `ksdz_core.py` | Core engine: `KSDZ_Quantum_Encoder` (imprint / compress / decompress). |
| `omega_16d_quantum.py` | Demo: `Omega16D_Quantum_System` evolves a 16-D oscillator system and archives the trajectory through the encoder. |
| `benchmarks/` | Reproducible evaluation suite (see "Benchmark suite"), incl. `rate_distortion.py` (KSDZ vs ZFP and simple lossy coders). |
| `docs/` | Research notes: operator model, rate–distortion, spectral compressibility, literature mapping, retrospective. |
| `tests/` | pytest suite for the core, the demo, the benchmark suite and the AR1 hooks. |
| `.github/workflows/ci.yml` | CI: pytest + benchmark on x86_64 and arm64, Python 3.11–3.14. |
| `.claude/` | Claude Code project hooks (AR1 / Termux guard). |
| `tools/install_ar1_hooks.py` | Installs the same hooks into `~/.claude/settings.json`. |
| `README.md`, `COMMERCIAL_OFFER.md`, `LICENSE` | Overview, dual-licensing offer, AGPLv3. |

There is no package structure (`setup.py`/`pyproject.toml`); modules are run directly.

## Running

```bash
pip install -r requirements-dev.txt -r benchmarks/requirements.txt
pytest -q                                   # pytest.ini sets pythonpath and testpaths
python benchmarks/benchmark_runner.py --all --repeat 3 --output results.json
python omega_16d_quantum.py                 # writes trajectory_2025.ksdz (100 000 steps)
```

## Benchmark suite

`benchmarks/` measures; it does not assert numbers. The hard rule it enforces:
**two metric classes, never mixed.**

- `lossless` (`zlib` l6/l9, `zstd` l3/l9, `lz4`): metric is compression ratio;
  exact round-trip is asserted. Lives in `baselines.py`.
- `lossy_transform` (KSDZ): metrics are RMSE/NRMSE, PSNR, exact-byte fraction,
  L2/L∞ and spectral distortion; its size ratio is only a
  `pseudo_compression_ratio`, flagged non-comparable. Lives in `ksdz_adapter.py`
  behind `LossyTransformCodec` (`encode`/`decode`, not `compress`/`decompress`).

The separation is enforced in code (`assert_no_class_mixing`) and in
`results_schema.json`. Datasets: sinusoidal mixture, gaussian noise, Lorenz
trajectory, random walk (quantized to uint8) and `uniform_bytes` (raw i.i.d.
bytes, the chance-level anchor: lossless ratio ≈ 0, KSDZ exact bytes ≈ 1/256).
Prefer the normalized metrics (`nrmse`, `spectral_distortion_normalized`,
`psnr_db`) across datasets. Timing is best-of-`--repeat`; the slowest run is
kept as `encode_seconds_max`.

`benchmarks/rate_distortion.py` compares lossy coders with each other, which
is a different question from `benchmark_runner.py`. It reports PSNR against
bits per value for `ksdz_topk`, `zfp_accuracy` (zfpy, optional, in
`requirements-zfp.txt` because there is no Termux wheel), `quant_zlib`,
`quant_delta_zlib` and `mean_only`. Each KSDZ point gets a verdict:
`dominated`, `not_dominated` or `no_rival_at_rate`. Never present
`no_rival_at_rate` as a KSDZ win. Do not use zfpy's fixed-rate mode: in 1.0.1
it aborted the process on 1-D input.

## Architecture

`KSDZ_Quantum_Encoder` (in `ksdz_core.py`):

- `_to_signal(data_bytes)`: uint8 bytes → float signal in `[-1, 1]`.
- `_to_bytes(signal)`: min/max stretch of a float signal back to uint8 `bytes`
  (absolute scale and offset are not preserved).
- `imprint(data_bytes, strength_factor=2.0)`: overwrites the "lotus" bins
  `[1, 3, 8]` with magnitude `strength_factor·N`, then inverse-FFTs. A
  watermark / shaping step, not compression; it dominates any later sketch.
- `_from_signal(signal)`: exact inverse of `_to_signal` (rounded, clipped);
  used by v2 decode.
- `compress(data_bytes, top_k=10)`: real FFT, store the DC term in the header,
  keep the `top_k` largest bins of `1 … N/2` as genes. Never store `X[N−k]`:
  it is the conjugate of `X[k]`, and `decompress` restores it. Until
  2027-01-01 both were stored; those files still decode.
- `decompress(ksdz_bytes, max_size=MAX_SIZE)`: reads v2 or v1, rebuilds a
  Hermitian spectrum (plus DC for v2) and inverse-FFTs. v2 → `_from_signal`;
  v1 → the old `_to_bytes` min/max stretch. Raises `ValueError` for a length
  above `max_size` (default `2**23` bytes), a gene index outside `[0, N)` or an
  unknown version, and `struct.error` for truncated input. Check the length
  before any allocation: Android grants every request and then closes the app.

Empty input is valid for `imprint`, `compress` and the round trip.

Binary format v2: `MAGIC = b"KSDZ"`, version byte `2`, then
`struct.pack('<QHd', original_size, gene_count, dc)`, then genes `'<Iff'`
(uint32 index, float32 re, float32 im), little-endian: 23 + 12·k bytes.
Format v1 (no magic, `'<QH'`, 10 + 12·k bytes) must stay decodable. A v1 file
is misread as v2 only if the low 4 bytes of its N spell `KSDZ`, which needs
N ≥ ~1.5·10⁹. Bump `VERSION` for any layout change; never change v2 in place.

## Conventions

- Python 3 + NumPy, terse, comment-light style; helpers prefixed `_`.
- Every source file carries the AGPLv3 copyright header. Preserve it.
- Never describe `compress`/`decompress` as lossless or quote the KSDZ pseudo
  ratio without the fidelity columns next to it.
- Every number in docs states dataset, N, `top_k`, seed, hardware, versions,
  date, and whether it came from a container or the target device.
- AR1 evidence tags apply in discussion: `[PEWNY]` = run on the target device,
  `[PEWNY-CT]` = verified in a container, `[H]` = hypothesis with mechanism,
  `[NIEZWER.]` = unverified, `[ODRZ.]` = refuted. The `.claude/` hooks block
  known-bad Termux patterns and ask for tags on untagged measurements.

## Verification status

- **Verified (container, CI):** lossy round-trip and payload format; analytic
  single-tone anchor; chance-level recovery on uniform bytes; DC term kept (v2);
  `imprint()` boosts the lotus bins; malformed-input errors, including a length
  above `max_size`; Omega16D demo shape and snapshot size; benchmark class
  separation and schema validity;
  dataset determinism (same `(name, N, seed)` → same SHA256); rate–distortion
  verdicts. At N = 10⁶, format v1 had 30/40 KSDZ points dominated (24 by
  the mean) and v2 had 7/40 while it stored both bins of each pair. With one
  bin per frequency v2 has 5/40, with 13 points leading by ≥ 1 dB, all on the
  random walk and the sinusoid at ≤ 0.29 bpv (x86_64 container, seed 1234,
  NumPy 2.6.0, zfpy 1.0.1, 2027-01-01). The never-worse-than-mean property is
  tested. v1 archives still decode. Also tested: the phase of every
  coefficient, clipping, `imprint()` strength and bins, and every metric
  against values worked out by hand.
- **Unverified on the target device:** all throughput numbers. Device runs
  (Samsung S24, Exynos 2400) must be pinned to the X4 core with best-of-3.
- **Open questions:** intended ranges for `top_k` and `strength_factor`;
  whether `.ksdz` archives are meant to be portable (format is little-endian).

Update these lists when you verify or invalidate an item.

## Git workflow

- Default branch: `main`. Work on a `claude/<topic>` branch.
- Commit with clear messages; push with `git push -u origin <branch>`.
- Do **not** open a pull request unless the user explicitly asks.

## Licensing (context, not legal advice)

AGPLv3 with a dual-licensing commercial offer (`COMMERCIAL_OFFER.md`). Keep the
per-file AGPLv3 headers intact.
