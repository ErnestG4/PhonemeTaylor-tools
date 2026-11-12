#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Autoscats' LPC codec: speech to Speak & Spell style frames and back.

Frames follow the layout Plaits decodes in plaits/dsp/speech/lpc_speech_synth_controller.cc: 40 per second, 8 kHz, energy,
period and 10 reflection coefficients, quantized to the same coding tables. The tables are numbers from Emilie Gillet's Plaits
(MIT, Copyright 2016 Emilie Gillet; the notice is in scat_tables.py, which keeps it). No TI word data is used: every frame here
is encoded from a recording.

Pitch is stored in the frame but the synth need not use it, so a frame's vowel and its note are separate.
"""
import math

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from scat_tables import ENERGY, K, PERIOD, PULSE

RATE = 8000
FPS = 40
HOP = RATE // FPS
WINDOW = 240
ORDER = 10
PREEMPH = 0.9373
PERIOD_REF = 80  # energies are stored as if the voice were at 100 Hz
_P = float(np.sum((np.asarray(PULSE[::32], dtype=float) / 128.0) ** 2))


def to_8k(x, rate):
    """Mono float to 8 kHz, without rumble."""
    if rate != RATE:
        g = math.gcd(rate, RATE)
        x = resample_poly(x, RATE // g, rate // g)
    return sosfiltfilt(butter(4, 70, "hp", fs=RATE, output="sos"), x)


def levinson(r):
    """Reflection coefficients, A(z) = 1 + sum a z^-i convention, which is Plaits' sign, and the residual energy."""
    a = np.zeros(ORDER + 1)
    a[0] = 1.0
    err = r[0]
    k = np.zeros(ORDER)
    for i in range(1, ORDER + 1):
        if err <= 0:
            break
        ki = -float(np.dot(a[:i], r[i:0:-1])) / err
        k[i - 1] = ki
        prev = a.copy()
        for j in range(1, i + 1):
            a[j] = prev[j] + ki * prev[i - j]
        err *= 1 - ki * ki
    return k, err


def pitch_track(x):
    """Period in 8 kHz samples per frame, 0 when unvoiced. Normalized difference with a smooth path through the candidates."""
    lp = sosfiltfilt(butter(4, 1000, "lp", fs=RATE, output="sos"), x)
    n_frames = len(x) // HOP
    lo, hi = 20, 160  # 400 to 50 Hz
    width = 320
    cands = []
    for f in range(n_frames):
        c = f * HOP + HOP // 2
        a = max(0, c - width // 2)
        s = lp[a:a + width + hi]
        if len(s) < width + hi:
            cands.append(np.ones(hi + 1))
            continue
        base = s[:width]
        d = np.empty(hi + 1)
        d[0] = 1
        e0 = float(np.dot(base, base)) + 1e-9
        for lag in range(lo, hi + 1):
            t = s[lag:lag + width]
            e = float(np.dot(t, t)) + 1e-9
            d[lag] = 1 - float(np.dot(base, t)) / math.sqrt(e0 * e)
        d[:lo] = 1
        cands.append(d)
    if not cands:
        return np.zeros(0)
    # Viterbi over lag, with "unvoiced" as lag 0.
    cost = np.array(cands)
    cost[:, 0] = 0.35  # threshold on 1 - correlation
    lags = np.arange(hi + 1, dtype=float)
    best = cost[0].copy()
    back = np.zeros(cost.shape, dtype=np.int32)
    rel = np.abs(np.log2(np.maximum(lags[lo:], 1))[:, None] - np.log2(np.maximum(lags[lo:], 1))[None, :])
    for t in range(1, len(cost)):
        new = np.empty_like(best)
        trans = best[lo:][:, None] + rel * 1.2
        m = np.argmin(trans, axis=0)
        v = trans[m, np.arange(len(m))]
        from_u = best[0] + 0.08
        use_u = from_u < v
        new[lo:] = np.where(use_u, from_u, v) + cost[t, lo:]
        back[t, lo:] = np.where(use_u, 0, m + lo)
        vu = best[lo:] + 0.08
        i = int(np.argmin(vu))
        if vu[i] < best[0]:
            new[0] = vu[i] + cost[t, 0]
            back[t, 0] = i + lo
        else:
            new[0] = best[0] + cost[t, 0]
            back[t, 0] = 0
        best = new
    out = np.zeros(len(cost))
    j = int(np.argmin(best))
    for t in range(len(cost) - 1, -1, -1):
        out[t] = j
        j = back[t, j]
    return out


def analyse(x):
    """Unquantized frames for 8 kHz audio: dict of k (n, 10), gain (n), period (n)."""
    y = np.append(x[0], x[1:] - PREEMPH * x[:-1])
    win = np.hanning(WINDOW)
    norm = float(np.sum(win * win))
    period = pitch_track(x)
    n = len(period)
    ks = np.zeros((n, ORDER))
    gains = np.zeros(n)
    for f in range(n):
        c = f * HOP + HOP // 2
        a = c - WINDOW // 2
        s = np.zeros(WINDOW)
        lo, hi = max(a, 0), min(a + WINDOW, len(y))
        if hi > lo:
            s[lo - a:hi - a] = y[lo:hi]
        s = s * win
        r = np.correlate(s, s, "full")[WINDOW - 1:WINDOW + ORDER]
        r[0] = r[0] * 1.0003 + 1e-6
        k, err = levinson(r)
        ks[f] = k
        gains[f] = math.sqrt(max(err, 0.0) / norm)
    return dict(k=ks, gain=gains, period=period)


class Codebook:
    """Nearest-entry quantizers on Plaits' tables."""

    def __init__(self):
        self.k = [np.asarray(t, dtype=float) / (32768.0 if i < 2 else 128.0) for i, t in enumerate(K)]
        self.energy = np.asarray(ENERGY, dtype=float) / 256.0
        self.period = np.asarray(PERIOD, dtype=float)

    def k_index(self, kv):
        return [int(np.argmin(np.abs(self.k[i] - kv[i]))) for i in range(ORDER)]

    def energy_index(self, e):
        # Log-nearest, never picks the stop code 15 for a real frame above the table: 14 is the loudest usable.
        if e <= 0:
            return 0
        t = np.log(np.maximum(self.energy[1:15], 1e-6))
        return 1 + int(np.argmin(np.abs(t - math.log(e))))

    def period_index(self, p):
        if p <= 0:
            return 0
        return 1 + int(np.argmin(np.abs(self.period[1:] - p)))


BOOK = Codebook()


def voiced_energy(gain):
    """Pulse level that makes this residual energy at the reference period."""
    return gain * math.sqrt(PERIOD_REF / _P)


# Unvoiced frames keep all ten reflection coefficients. TI's coding kept four for them to save bits, but every frame here takes six bytes
# either way, and the four-coefficient version lost a consonant's colour: with Whisper as the listener, 40 ARCTIC sentences went from 10.9%
# of words wrong to 2.9% (the original, band-limited to 8 kHz: 3.5%). ENERGY_FLOOR: quieter frames are silence; a third of what it was, so
# a quiet consonant inside a syllable levelled to its vowel survives.
ENERGY_FLOOR = 0.002


def quantize(frames, scale):
    """Coded frames as (energy, period, k-index list, repeat) with an estimate of the bits they take."""
    out = []
    bits = 0
    prev = None
    for f in range(len(frames["gain"])):
        p = frames["period"][f]
        g = frames["gain"][f] * scale
        e = voiced_energy(g) if p > 0 else g
        ei = BOOK.energy_index(e if e > ENERGY_FLOOR else 0)
        pi = BOOK.period_index(p)
        if ei == 0:
            out.append((0, 0, prev[2] if prev else [0] * ORDER, True))
            bits += 4
            continue
        ki = BOOK.k_index(frames["k"][f])
        repeat = False
        if prev is not None and (prev[1] != 0) == (pi != 0):
            # An unchanged filter costs only energy, repeat bit and period.
            dist = float(np.sum(np.abs(np.array(ki) - np.array(prev[2]))))
            repeat = dist <= 1
        if repeat:
            ki = list(prev[2])
        out.append((ei, pi, ki, repeat))
        bits += 11 if repeat else (11 + 18 + (21 if pi else 0))
        prev = out[-1]
    return out, bits


def _k_values(ki):
    return np.array([BOOK.k[i][ki[i]] for i in range(ORDER)])


def synth(coded=None, period_for=None, shift=1.0, seed=1, interp=8):
    """Lattice with Plaits' excitation, at 8 kHz times shift. coded: quantized frames. period_for(frame_position, frame) gives the
    pulse period in 8 kHz samples, or None for what the frame says. Returns float audio at 8000 * shift Hz (the formants move
    because the clock does; the caller resamples)."""
    rng = np.random.default_rng(seed)
    n = len(coded)
    samples = HOP * max(n - 1, 0)
    out = np.zeros(samples)
    s = [0.0] * (ORDER + 1)
    lat = [0.0] * (ORDER + 1)
    k = None
    phase = 0.0
    pulse_i = len(PULSE)
    pulse = PULSE
    pos = 0
    block = HOP // interp
    noise_tab = rng.choice([-1.0, 1.0], size=samples + 1)
    for b in range(0, samples, block):
        fp = b / HOP
        i = min(int(fp), n - 2)
        t = fp - i
        f1, f2 = coded[i], coded[i + 1]
        k = (1 - t) * _k_values(f1[2]) + t * _k_values(f2[2])
        e1, e2 = BOOK.energy[f1[0]], BOOK.energy[f2[0]]
        v1, v2 = f1[1] != 0, f2[1] != 0
        pe = (1 - t) * (e1 if v1 else 0) + t * (e2 if v2 else 0)
        ne = (1 - t) * (0 if v1 else e1) + t * (0 if v2 else e2)
        p = BOOK.period[f1[1]] if v1 else (BOOK.period[f2[1]] if v2 else 80.0)
        if v1 and v2:
            p = (1 - t) * BOOK.period[f1[1]] + t * BOOK.period[f2[1]]
        if period_for is not None:
            q = period_for(fp, i)
            if q:
                p = q
        p = max(float(p), 8.0)
        freq = 1.0 / p
        # Keep level steady when the note moves away from the frame's reference period.
        pe = pe * math.sqrt(p / PERIOD_REF)
        for j in range(b, min(b + block, samples)):
            phase += freq
            if phase >= 1.0:
                phase -= 1.0
                pulse_i = int(32.0 * (phase / freq))
            e = ne * noise_tab[j]
            if pulse_i < len(pulse):
                e += pulse[pulse_i] / 128.0 * pe
                pulse_i += 32
            # The lattice, in Plaits' order.
            lat[ORDER] = e * 1.5
            for m in range(ORDER - 1, -1, -1):
                lat[m] = lat[m + 1] - k[m] * s[m]
            lat[0] = max(-2.0, min(2.0, lat[0]))
            for m in range(ORDER - 1, 0, -1):
                s[m] = s[m - 1] + k[m - 1] * lat[m - 1]
            s[0] = lat[0]
            out[pos] = lat[0]
            pos += 1
    return out


def write_wav(path, x, rate=44100, peak=0.9):
    import wave

    x = np.asarray(x, dtype=float)
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    if m > 0:
        x = x / m * peak
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def read_wav(path):
    import wave

    with wave.open(str(path)) as w:
        rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"{path}: expected 16-bit")
    x = np.frombuffer(raw, dtype="<i2").astype(float) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, rate
