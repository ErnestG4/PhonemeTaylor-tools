#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Clean the remnant of a beat out of an imperfect acapella (16 kHz .npy): a steep high-pass under the voice (zero-phase Butterworth,
order 6), then a gentle spectral gate only where beats leave remnants and the voice is thin (below LOW_EDGE and above HIGH_EDGE): each
bin's noise level is its median over the quietest 15% of frames (the gaps between lines), and bins under twice that are pulled down by at
most MAX_CUT dB, smoothed over time and frequency so it doesn't chirp. The mids, where the voice lives, are left alone. The original is
kept as raw/NAME.npy beside the cleaned one.

Usage: acaclean.py TRACK.npy... [--hp 100]
"""
import os
import sys

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import butter, istft, sosfiltfilt, stft

LOW_EDGE, HIGH_EDGE, MAX_CUT = 120.0, 2000.0, 12.0


def clean(y, hp):
    y = sosfiltfilt(butter(6, hp, "high", fs=16000, output="sos"), y)
    F, _, Z = stft(y, 16000, nperseg=512, noverlap=384)
    M = np.abs(Z)
    e = (M ** 2).sum(0)
    noise = np.median(M[:, e < np.percentile(e, 15)], axis=1, keepdims=True)
    g = np.clip(M / (2 * noise + 1e-12), 10 ** (-MAX_CUT / 20), 1.0)
    g = uniform_filter(g, size=(3, 5))
    edge = ((F < LOW_EDGE) | (F > HIGH_EDGE))[:, None]
    Z = Z * np.where(edge, g, 1.0)
    _, out = istft(Z, 16000, nperseg=512, noverlap=384)
    return out[: len(y)].astype(np.float32)


def main():
    hp = float(sys.argv[sys.argv.index("--hp") + 1]) if "--hp" in sys.argv else 100.0
    for p in [a for a in sys.argv[1:] if a.endswith(".npy")]:
        raw = os.path.join(os.path.dirname(p), "raw", os.path.basename(p))
        os.makedirs(os.path.dirname(raw), exist_ok=True)
        if not os.path.exists(raw):
            os.replace(p, raw)
        np.save(p, clean(np.load(raw), hp))
        print("cleaned", p, "(original in", raw + ")")


if __name__ == "__main__":
    main()
