#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Acapellas to 16 kHz mono float32 .npy for the study tools, numbered in name order (dNN.npy with --prefix d), with names.json saying which
file is which. Also a rough check that each is an acapella and not a full mix: the share of 50 ms frames more than 35 dB under the track's
loud frames (an acapella breathes between lines; a mix with drums rarely drops that low), and the share of energy under 120 Hz (kicks, bass).

Usage: acadecode.py SRC_DIR OUT_DIR [--prefix t]
"""
import glob
import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def main():
    src, dst = sys.argv[1], sys.argv[2]
    prefix = sys.argv[sys.argv.index("--prefix") + 1] if "--prefix" in sys.argv else "t"
    os.makedirs(dst, exist_ok=True)
    names = {}
    for i, f in enumerate(sorted(glob.glob(os.path.join(src, "*.mp3")) + glob.glob(os.path.join(src, "*.wav")) + glob.glob(os.path.join(src, "*.flac"))), 1):
        out = f"{prefix}{i:02d}.npy"
        names[out] = os.path.basename(f)
        x, sr = sf.read(f, dtype="float32", always_2d=True)
        m = x.mean(1)
        g = np.gcd(16000, sr)
        y = resample_poly(m, 16000 // g, sr // g).astype(np.float32)
        np.save(os.path.join(dst, out), y)
        fr = y[: len(y) // 800 * 800].reshape(-1, 800)
        db = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
        quiet = float((db < np.percentile(db, 90) - 35).mean())
        spec = np.abs(np.fft.rfft(fr * np.hanning(800), axis=1)) ** 2
        low = float(spec[:, :7].sum() / spec.sum())            # bins below ~120 Hz at 16 kHz / 800
        print(f"{out}  {len(y) / 16000 / 60:5.2f} min  quiet frames {100 * quiet:4.1f}%  under 120 Hz {100 * low:4.1f}%  {names[out]}", flush=True)
    json.dump(names, open(os.path.join(dst, "names.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
