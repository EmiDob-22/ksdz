# COMMERCIAL LICENSING OFFER

## Why Buy a License?
The Commercial License allows you to:
1.  **Keep Your Source Code Private** (Bypass AGPL requirements).
2.  **Legal Indemnity** against IP litigation.
3.  **Priority Support** for integration.

## Pricing
- **Startup:** Flat Fee (up to 1k devices).
- **Enterprise:** Annual Subscription (Unlimited).
- **Data Hoarding:** Per TB processed.

## What KSDZ is (and is not)
KSDZ produces a **lossy, fixed-size spectral sketch** (`23 + 12·top_k` bytes, format v2)
of a signal. It is useful where a few dominant frequencies summarise the
data, such as periodic telemetry, and a bounded payload matters more than
exact reconstruction.

KSDZ does **not** replace lossless compression (gzip, zstd). Original bytes
cannot be recovered, and on high-entropy data almost nothing is preserved.
Earlier wording promised "90% savings on cloud storage". That claim is
withdrawn: storage savings depend on how much loss your use case tolerates.

## Evaluate before you buy
Run `python benchmarks/benchmark_runner.py --all --output results.json`, add
your own data as a dataset, and check `nrmse`, `psnr_db` and `exact_byte_frac` against your fidelity requirements.
See README for reference numbers and how to read them.
