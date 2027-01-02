# Copyright (C) 2025 Senior AI Architect.
# Licensed under AGPLv3. For commercial licensing, contact the author.

import numpy as np
import struct

class KSDZ_Quantum_Encoder:
    def __init__(self):
        self.lotus_freqs = [1, 3, 8]
        self.gene_format = '<Iff' 
        self.gene_size = struct.calcsize(self.gene_format)
        
    def _to_signal(self, data_bytes):
        return (np.frombuffer(data_bytes, dtype=np.uint8) / 127.5) - 1.0

    def _to_bytes(self, signal):
        sig_min = np.min(signal)
        sig_max = np.max(signal)
        if sig_max > sig_min:
            normalized = 255 * (signal - sig_min) / (sig_max - sig_min)
        else:
            normalized = signal + 128
        return np.clip(normalized, 0, 255).astype(np.uint8).tobytes()

    def imprint(self, data_bytes, strength_factor=2.0):
        if not data_bytes:
            return b""
        sig = self._to_signal(data_bytes)
        spectrum = np.fft.fft(sig)
        N = len(spectrum)
        strength = N * strength_factor
        for k in self.lotus_freqs:
            if k < N:
                spectrum[k] = strength
                spectrum[-k] = strength
        return self._to_bytes(np.fft.ifft(spectrum).real)

    # Format v2: MAGIC, version byte, '<QHd' (N, gene count, DC real part),
    # then genes '<Iff'. v1 (no magic): '<QH' then genes; decoded with the old
    # min/max stretch for backward compatibility. A v1 archive is mistaken
    # for v2 only if its N has the low 4 bytes b"KSDZ" (N >= ~1.5e9).
    MAGIC = b"KSDZ"
    VERSION = 2
    _V2_HEAD = '<QHd'
    _V1_HEAD = '<QH'

    def _from_signal(self, signal):
        """Exact inverse of _to_signal (rounded, clipped). Keeps absolute
        scale and offset, unlike the min/max stretch of _to_bytes."""
        return np.clip(np.rint((signal + 1.0) * 127.5), 0, 255).astype(np.uint8).tobytes()

    def compress(self, data_bytes, top_k=10):
        original_size = len(data_bytes)
        # The signal is real, so X[N-k] is the conjugate of X[k]. Bins up to N/2
        # are enough: decompress() restores the other half.
        spectrum = np.fft.rfft(self._to_signal(data_bytes)) if original_size else np.zeros(1, complex)
        dc = float(spectrum[0].real)
        magnitudes = np.abs(spectrum)
        magnitudes[0] = -1  # DC is in the header; never pick it, not even on a tie
        limit = min(top_k, original_size // 2)
        top_indices = np.argsort(magnitudes)[-limit:][::-1] if limit > 0 else []

        payload = bytearray(self.MAGIC + bytes([self.VERSION]))
        payload += struct.pack(self._V2_HEAD, original_size, len(top_indices), dc)
        for idx in top_indices:
            val = spectrum[idx]
            payload += struct.pack(self.gene_format, int(idx), float(val.real), float(val.imag))
        return bytes(payload)

    def _parse(self, ksdz_bytes):
        """Return (version, original_size, gene_count, dc, genes_offset)."""
        m = len(self.MAGIC)
        if ksdz_bytes[:m] == self.MAGIC and len(ksdz_bytes) > m:
            version = ksdz_bytes[m]
            if version != self.VERSION:
                raise ValueError(f"unsupported KSDZ format version {version}")
            off = m + 1
            n, count, dc = struct.unpack(self._V2_HEAD, ksdz_bytes[off:off + struct.calcsize(self._V2_HEAD)])
            return 2, n, count, dc, off + struct.calcsize(self._V2_HEAD)
        n, count = struct.unpack(self._V1_HEAD, ksdz_bytes[:struct.calcsize(self._V1_HEAD)])
        return 1, n, count, 0.0, struct.calcsize(self._V1_HEAD)

    # The header can claim any length. decompress() needs 48 bytes of memory per
    # byte of output, and up to 160 if the length has a large prime factor:
    # 0.4 to 1.3 GB for 2**23 bytes.
    MAX_SIZE = 2**23

    def decompress(self, ksdz_bytes, max_size=MAX_SIZE):
        version, original_size, gene_count, dc, offset = self._parse(ksdz_bytes)
        if original_size > max_size:
            raise ValueError(f"KSDZ data claims {original_size} bytes of output, more than max_size={max_size}")
        spectrum = np.zeros(original_size, dtype=np.complex128)
        if original_size:
            spectrum[0] = dc
        for _ in range(gene_count):
            chunk = ksdz_bytes[offset : offset + self.gene_size]
            idx, real, imag = struct.unpack(self.gene_format, chunk)
            if not 0 <= idx < original_size:
                raise ValueError(f"corrupt KSDZ data: index {idx} out of range for size {original_size}")
            spectrum[idx] = complex(real, imag)
            if idx > 0: spectrum[-idx] = complex(real, -imag)
            offset += self.gene_size
        if not original_size:
            return b""
        signal = np.fft.ifft(spectrum).real
        return self._from_signal(signal) if version == 2 else self._to_bytes(signal)
