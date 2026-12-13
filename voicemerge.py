#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Several speakers' aligned syllables made into one voice's material: each speaker's vocal tract and recording are evened out toward
their average, then everything is pooled for scatkit.py, which picks the best take of each syllable, whoever said it.

1. Vowels: every aligned syllable's vowel (t1 to t2), its spectrum averaged per speaker (log power, 0 to 4 kHz).
2. Vocal tract: the formants themselves. In the middle of every vowel, LPC (order 18 at 16 kHz) gives the first three resonances; per
   speaker and per vowel, their medians. A speaker's factor alpha is the geometric mean, over the vowels everyone has and over F2 and F3
   (F1 moves with how open the mouth is and with pitch), of the average speaker's formant over his; the factors' geometric mean is 1.
   Applied by resampling: y(t) = x(alpha t) moves every formant by alpha (the pitch moves too, but PhonemeTaylor's keys set the pitch) and
   changes durations by 1/alpha, so the aligned times are scaled to match.
3. Recording colour: what's left between a speaker's stretched spectrum and the average, smoothed over a third of an octave and held
   within 6 dB, is undone by an equaliser on that speaker's audio.
4. Loudness: each speaker's audio is scaled so the median level of his vowels matches the speakers' median (a hot mix doesn't jump out).

Usage: voicemerge.py OUT_DIR NAME=ALIGNED.json [NAME=ALIGNED.json ...]
Writes OUT_DIR/NAME/*.wav (16 kHz), OUT_DIR/aligned.json (everyone, paths and times rewritten; each syllable gains "speaker") and
OUT_DIR/merge.json (the factors and how far apart the speakers were before and after).
"""
import json
import os
import sys
from fractions import Fraction

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 16000
NFFT = 512
F = np.fft.rfftfreq(NFFT, 1 / RATE)
BAND = (F >= 200) & (F <= 3800)


def vowel_level(items, limit=4000):
    """The median RMS (dB) of the vowels of up to `limit` syllables."""
    lv = []
    for it in items:
        x, r = sf.read(it["path"], dtype="float64")
        for s in it["syllables"]:
            v = x[int(s["t1"] * RATE):int(s["t2"] * RATE)]
            if len(v) > 160 and (v ** 2).mean() > 1e-6:
                lv.append(10 * np.log10((v ** 2).mean()))
        if len(lv) >= limit:
            break
    return float(np.median(lv))


def vowel_ltas(items, limit=4000):
    """Mean log power spectrum over the vowels of up to `limit` syllables."""
    acc, n = np.zeros(len(F)), 0
    win = np.hanning(NFFT)
    for it in items:
        x, r = sf.read(it["path"], dtype="float64")
        assert r == RATE, it["path"]
        for s in it["syllables"]:
            a, b = int(s["t1"] * RATE), int(s["t2"] * RATE)
            for i in range(a, b - NFFT, NFFT // 2):
                fr = x[i:i + NFFT]
                if (fr ** 2).mean() < 1e-5:
                    continue
                acc += np.abs(np.fft.rfft(fr * win)) ** 2
                n += 1
        if n >= limit * 4:
            break
    return 10 * np.log10(acc / max(n, 1) + 1e-12)


VOWELS = {"aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw"}


def formants(fr):
    """The first three formants (Hz) of a 16 kHz frame, from LPC roots, or None."""
    fr = np.append(fr[0], fr[1:] - 0.95 * fr[:-1]) * np.hamming(len(fr))
    p = 18
    r = np.correlate(fr, fr, "full")[len(fr) - 1:len(fr) + p]
    if r[0] <= 0:
        return None
    a = np.array([1.0]); e = r[0]
    for i in range(1, p + 1):                    # Levinson-Durbin
        k = -(r[i] + np.dot(a[1:], r[i - 1:0:-1])) / e
        a = np.append(a, 0) + k * np.append(0, a[::-1])
        e *= 1 - k * k
        if e <= 0:
            return None
    roots = [z for z in np.roots(a) if z.imag > 0]
    fs = sorted((np.angle(z) * RATE / (2 * np.pi), -np.log(abs(z)) * RATE / np.pi) for z in roots)
    f = [hz for hz, bw in fs if 200 < hz < 4500 and bw < 500]
    return f[:3] if len(f) >= 3 else None


def vowel_formants(items, limit=6000):
    """Per vowel: the medians of F1, F2 and F3 over up to `limit` syllables' vowel middles (30 ms)."""
    got, n = {}, 0
    for it in items:
        x, r = sf.read(it["path"], dtype="float64")
        for s in it["syllables"]:
            v = next(((p, t0, t1) for p, t0, t1 in s.get("phones", []) if p in VOWELS), None)
            if not v or v[2] - v[1] < 0.05:
                continue
            m = int((v[1] + v[2]) / 2 * RATE)
            fr = x[m - 240:m + 240]
            if len(fr) < 480 or (fr ** 2).mean() < 1e-5:
                continue
            f = formants(fr)
            if f:
                got.setdefault(v[0], []).append(f)
                n += 1
        if n >= limit:
            break
    return {v: np.median(np.array(fs), axis=0) for v, fs in got.items() if len(fs) >= 20}


def shape(l):
    """The formant pattern: the band only, tilt (a line in log frequency) and level removed."""
    x = np.log(F[BAND])
    y = l[BAND]
    return y - np.polyval(np.polyfit(x, y, 1), x)


def warp(l, alpha):
    """The spectrum of y(t) = x(alpha t): what was at f is now at alpha f."""
    return np.interp(F / alpha, F, l)


def main():
    out = sys.argv[1]
    speakers = [a.split("=", 1) for a in sys.argv[2:]]
    data = {name: json.load(open(path)) for name, path in speakers}
    ltas = {name: vowel_ltas(items) for name, items in data.items()}
    fm = {name: vowel_formants(items) for name, items in data.items()}
    common = sorted(set.intersection(*[set(f) for f in fm.values()]))
    logs = {n: np.array([np.log(fm[n][v][1:3]) for v in common]) for n in data}   # F2, F3 per common vowel
    mean = np.mean(list(logs.values()), axis=0)
    alphas = {n: float(np.exp(np.mean(mean - logs[n]))) for n in data}
    g = float(np.exp(np.mean(np.log(list(alphas.values())))))
    alphas = {n: a / g for n, a in alphas.items()}

    def spread(al):                              # how far apart the speakers' F2 and F3 are, in percent, after factors al
        sh = [logs[n] + np.log(al[n]) for n in data]
        m = np.mean(sh, axis=0)
        return float(np.sqrt(np.mean([np.mean((s - m) ** 2) for s in sh])) * 100)

    before, after = spread({n: 1.0 for n in data}), spread(alphas)
    for n in data:
        print(f"{n}: F1 F2 F3 medians over {len(common)} vowels: " + " ".join(f"{np.exp(np.mean(np.log([fm[n][v][i] for v in common]))):.0f}" for i in range(3)) + " Hz")
    # Recording colour, after the stretch: each speaker's full spectrum against the average (level removed), smoothed, within 6 dB.
    warped = {n: warp(ltas[n], alphas[n]) for n in data}
    avg = np.mean([w - w[BAND].mean() for w in warped.values()], axis=0)
    eq = {}
    for n, w in warped.items():
        d = avg - (w - w[BAND].mean())
        sm = np.array([d[(F >= f / 2 ** (1 / 6)) & (F <= f * 2 ** (1 / 6))].mean() if f > 0 else d[0] for f in F])
        eq[n] = np.clip(sm, -6, 6)

    levels = {n: vowel_level(items) for n, items in data.items()}
    mid = float(np.median(list(levels.values())))
    level_gain = {n: mid - levels[n] for n in data}
    merged = []
    os.makedirs(out, exist_ok=True)
    for n, items in data.items():
        a = alphas[n]
        frac = Fraction(1 / a).limit_denominator(200)            # y = x(alpha t): resample by 1/alpha
        gain = 10 ** ((eq[n] + level_gain[n]) / 20)
        d = os.path.join(out, n)
        os.makedirs(d, exist_ok=True)
        for it in items:
            x, r = sf.read(it["path"], dtype="float64")
            y = resample_poly(x, frac.numerator, frac.denominator)
            spec = np.fft.rfft(y, n=len(y))                       # the equaliser, zero phase, over the whole chunk
            fy = np.fft.rfftfreq(len(y), 1 / RATE)
            y = np.fft.irfft(spec * np.interp(fy, F, gain), n=len(y))
            y = np.clip(y, -1, 1)
            path = os.path.join(d, os.path.basename(it["path"]))
            sf.write(path, y, RATE, subtype="PCM_16")
            k = frac.numerator / frac.denominator                   # time scale
            new = dict(it, path=os.path.abspath(path), name=f"{n}:{it['name']}", syllables=[])
            for s in it["syllables"]:
                s2 = dict(s, speaker=n)
                for key in ("t0", "t1", "t2"):
                    s2[key] = round(s[key] * k, 4)
                if "phones" in s:
                    s2["phones"] = [[p, round(t0 * k, 4), round(t1 * k, 4)] for p, t0, t1 in s["phones"]]
                new["syllables"].append(s2)
            merged.append(new)
        print(f"{n}: alpha {a:.3f} (formants x{a:.3f}, durations x{1 / a:.3f}), level {level_gain[n]:+.1f} dB, equaliser {eq[n][BAND].min():+.1f} to {eq[n][BAND].max():+.1f} dB,"
              f" {len(items)} chunks", flush=True)
    json.dump(merged, open(os.path.join(out, "aligned.json"), "w"))
    json.dump(dict(alphas=alphas, level_gain_db=level_gain, formant_spread_pct_before=round(before, 2), formant_spread_pct_after=round(after, 2), vowels=common,
                   eq_db={n: [round(float(v), 2) for v in e] for n, e in eq.items()}), open(os.path.join(out, "merge.json"), "w"), indent=1)
    print(f"F2 and F3 apart between speakers (rms, per vowel): {before:.1f}% before, {after:.1f}% after the stretch")


if __name__ == "__main__":
    main()
