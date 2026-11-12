#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learns a rapper's flow from acapellas, without transcripts: where the syllables sit on the beat.

1. Syllables: peaks of voiced energy in the vowel band, after de Jong and Wempe's speech-rate method (2009): a peak counts when it rises
   enough above the dips on both sides, is loud enough for the track, and is voiced. Its onset is where the rise into it crosses halfway,
   close to where a listener hears the syllable land.
2. Tempo and grid: the standard way, from an onset-strength envelope (spectral flux in mel bands, which catches consonant attacks), scored
   against a comb of the quarter, eighth and sixteenth note over the whole track (a rap is recorded to a fixed beat, so the right tempo lines
   thousands of attacks up and a slightly wrong one smears them). The comb's phase places the beat; the bar is placed by where the lines
   end, since a line usually ends late in the bar with a breath after it. Each syllable's onset is the strongest attack before its vowel.
3. Flow: onsets per sixteenth of the bar, gaps between them, line lengths and rests, swing within the sixteenth, and a triplet check.

Usage: flowlearn.py OUT.json TRACK.npy...      (16 kHz mono float32 arrays, as from a decoder; run with python3 -I on others' audio)
       flowlearn.py --check OUT.json RAW...     (the same on scat_host renders, 44.1 kHz 16-bit raw: their tempo is known)
"""
import json
import os
import sys

import numpy as np

SR = 16000
HOP = 80                     # 5 ms
WIN = 400                    # 25 ms


def frames(y, win=WIN, hop=HOP):
    n = 1 + max(0, len(y) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return y[idx]


def envelope(y):
    """Vowel-band level in dB every 5 ms, smoothed over 30 ms, and a voicing strength per frame."""
    f = frames(y) * np.hanning(WIN)
    spec = np.abs(np.fft.rfft(f, n=512, axis=1)) ** 2
    hz = np.fft.rfftfreq(512, 1 / SR)
    band = spec[:, (hz >= 300) & (hz <= 3000)].sum(1)
    db = 10 * np.log10(band + 1e-10)
    k = np.hanning(7)
    db = np.convolve(db, k / k.sum(), mode="same")
    # Voicing: normalised autocorrelation peak for 70-400 Hz, on 40 ms frames centred on the same 5 ms grid.
    w = 640
    pad = np.pad(y, (w // 2, w // 2))
    g = frames(pad, w, HOP)[: len(db)]
    g = g - g.mean(1, keepdims=True)
    F = np.fft.rfft(g, n=2 * w, axis=1)
    ac = np.fft.irfft(np.abs(F) ** 2, axis=1)[:, :w]
    lo, hi = SR // 400, SR // 70
    r = ac[:, lo:hi].max(1) / (ac[:, 0] + 1e-9)
    return db, r


def onset_strength(y):
    """Spectral flux in 40 mel-spaced bands, every 5 ms: how much new energy arrives."""
    f = frames(y) * np.hanning(WIN)
    spec = np.abs(np.fft.rfft(f, n=512, axis=1)) ** 2
    hz = np.fft.rfftfreq(512, 1 / SR)
    mel = 2595 * np.log10(1 + hz / 700)
    edges = np.linspace(mel[1], mel[-1], 42)
    bands = np.stack([spec[:, (mel >= edges[i]) & (mel < edges[i + 2])].sum(1) for i in range(40)], 1)
    L = 10 * np.log10(bands + 1e-10)
    flux = np.maximum(0, np.diff(L, axis=0, prepend=L[:1])).sum(1)
    flux -= np.convolve(flux, np.ones(61) / 61, mode="same")    # take away the slow part
    return np.maximum(0, flux)


def syllables(y, dip_db=3.0, floor_db=28.0, voiced=0.35):
    """[(onset s, nucleus s, peak dB, prominence dB)] for every syllable found."""
    db, r = envelope(y)
    top = np.percentile(db, 97)
    n = len(db)
    peaks = [i for i in range(1, n - 1) if db[i] >= db[i - 1] and db[i] > db[i + 1] and db[i] > top - floor_db]
    out = []
    last = -1
    for p in peaks:
        # Dips on each side, as far as the next higher ground.
        lo = p
        while lo > 0 and db[lo - 1] <= db[lo] + 0.5 and p - lo < 80:
            lo -= 1
        hi = p
        while hi < n - 1 and db[hi + 1] <= db[hi] + 0.5 and hi - p < 80:
            hi += 1
        left, right = db[p] - db[lo:p + 1].min(), db[p] - db[p:hi + 1].min()
        if min(left, right) < dip_db or r[max(0, p - 2):p + 3].max() < voiced:
            continue
        m = lo + int(np.argmin(db[lo:p + 1]))
        half = db[m] + 0.5 * (db[p] - db[m])
        o = m + int(np.argmax(db[m:p + 1] >= half))
        if o <= last + 10:                       # within 50 ms of the last one: the same syllable
            continue
        out.append((o, p, float(db[p]), float(min(left, right))))
        last = o
    # The onset: the strongest attack between the last nucleus (or 150 ms back) and this one's halfway rise.
    fl = onset_strength(y)
    res = []
    prev_p = -1000
    for o, p, pk, prom in out:
        a = max(prev_p + 8, o - 30, 0)
        b = max(a + 1, min(p, o + 4))
        k = a + int(np.argmax(fl[a:b])) if fl[a:b].max() > 0 else o
        res.append((k * HOP / SR, p * HOP / SR, pk, prom))
        prev_p = p
    return res


def comb_tempo(fl, lo=68.0, hi=118.0):
    """(bpm, beat phase s, score) from the onset-strength envelope: quarter, eighth and sixteenth together."""
    env = fl[: len(fl) // 2 * 2].reshape(-1, 2).sum(1)           # 100 Hz
    env = env / (env.std() + 1e-9)
    n = np.arange(len(env)) / 100.0
    def score(bpm):
        Tb = 60.0 / bpm[:, None]
        tot = 0
        parts = []
        for h, w in ((1, 1.0), (2, 1.0), (4, 0.6)):
            z = (env[None, :] * np.exp(2j * np.pi * h * n[None, :] / Tb)).sum(1) / len(env)
            tot = tot + w * np.abs(z)
            parts.append(z)
        return tot, parts[0]
    best = None
    for step, span in ((0.05, None), (0.002, 0.1)):
        grid = np.arange(lo, hi, step) if span is None else np.arange(best[0] - span, best[0] + span, step)
        for c in range(0, len(grid), 64):
            b = grid[c:c + 64]
            sc, z1 = score(b)
            i = int(np.argmax(sc))
            if best is None or sc[i] > best[2]:
                best = (float(b[i]), float((np.angle(z1[i]) / (2 * np.pi)) % 1.0 * 60.0 / b[i]), float(sc[i]))
    return best


def tempo(onsets, lo=68.0, hi=118.0, weights=None):
    """(bpm, phase of the sixteenth grid in s, coherence 0..1). The beat is folded into lo..hi (double time reads as its half)."""
    t = np.asarray(onsets)
    w = np.ones_like(t) if weights is None else np.asarray(weights)
    best = (0, 0, 0)
    for step in (0.05, 0.002):
        grid = np.arange(lo, hi, step) if step == 0.05 else np.arange(best[0] - 0.08, best[0] + 0.08, step)
        for b0 in range(0, len(grid), 400):
            bpm = grid[b0:b0 + 400]
            T = 15.0 / bpm
            z = (w[None, :] * np.exp(2j * np.pi * t[None, :] / T[:, None])).sum(1) / w.sum()
            i = int(np.argmax(np.abs(z)))
            if abs(z[i]) > best[2]:
                best = (float(bpm[i]), float((np.angle(z[i]) / (2 * np.pi)) % 1.0 * T[i]), float(abs(z[i])))
    return best


def refine(t, bpm, span=0.4, weights=None):
    """The comb finds the tempo to about 0.05 BPM; over minutes the grid needs it to 0.001, so the syllable onsets' own sixteenth
    coherence picks it, near the comb's answer, at its half and its double (an eighth read as a sixteenth) as well."""
    t = np.asarray(t)
    w = np.ones_like(t) if weights is None else np.asarray(weights)
    best = (bpm, 0.0)
    for centre in (bpm, bpm * 2, bpm / 2):
        grid = np.arange(centre - span, centre + span, 0.001)
        for c in range(0, len(grid), 200):
            b = grid[c:c + 200]
            z = np.abs((w[None, :] * np.exp(2j * np.pi * t[None, :] * b[:, None] / 15.0)).sum(1)) / w.sum()
            i = int(np.argmax(z))
            if z[i] > best[1]:
                best = (float(b[i]), float(z[i]))
    b = best[0]
    while b > 118: b /= 2
    while b < 68: b *= 2
    return b, best[1]


def phase_drift(t, bpm, span=30.0):
    """The grid's phase in each 30 s window, in sixteenths: steady if one tempo and one grid hold the whole track."""
    t = np.asarray(t)
    T = 15.0 / bpm
    out = []
    for a in np.arange(t[0], t[-1], span):
        sel = t[(t >= a) & (t < a + span)]
        if len(sel) > 40:
            z = np.exp(2j * np.pi * sel / T).mean()
            out.append((round(float(a), 1), round(float(np.angle(z) / (2 * np.pi)), 3), round(float(abs(z)), 3)))
    return out


def grid_phase(t, bpm):
    """Where the sixteenth grid lies, from the syllable onsets themselves (their circular mean on a sixteenth)."""
    T = 15.0 / bpm
    z = np.exp(2j * np.pi * np.asarray(t) / T).mean()
    return float((np.angle(z) / (2 * np.pi)) % 1.0 * T)


def beat_phase(t, bpm, phase, weight):
    """Which of the four sixteenths is on the beat: the one where the stronger syllables land most."""
    T = 15.0 / bpm
    k = np.round((np.asarray(t) - phase) / T).astype(int)
    counts = np.bincount(k % 4, weights=weight, minlength=4)
    return int(np.argmax(counts)), np.round(counts / counts.sum(), 3)


def flow(syl, bpm, phase):
    """Everything on the sixteenth grid of one track."""
    T = 15.0 / bpm
    t = np.array([s[0] for s in syl])
    k = np.round((t - phase) / T).astype(int)
    dev = (t - phase) / T - k                    # where in its sixteenth it lands, -0.5..0.5
    b4, beat_counts = beat_phase(t, bpm, phase, np.array([s[3] for s in syl]))
    k = k - b4                                   # step 0 is now on a beat
    gaps = np.diff(k)
    # Lines: a gap of a beat or more ends one. The bar is placed by the breaths: the rests between lines straddle the barline, so the
    # barline is the circular mean of the rests' middles (weighted by their length), snapped to the beat grid.
    ends = k[:-1][gaps >= 4]
    starts = k[1:][gaps >= 4]
    rest = gaps >= 3
    mids = (k[:-1][rest] + gaps[rest] / 2.0)
    if len(mids):
        z = (gaps[rest] * np.exp(2j * np.pi * mids / 16)).sum()
        barline = (np.angle(z) / (2 * np.pi) * 16) % 16
    else:
        barline = 0.0
    best_shift = int(round(barline / 4.0)) * 4 % 16
    k = k - best_shift
    pos = k % 16
    on = np.bincount(pos, minlength=16)
    total_steps = (k.max() - k.min() + 1) if len(k) else 1
    # Triplet check: does an eighth-note triplet grid (6 a beat) fit better than sixteenths where the syllables are dense?
    T3 = 60.0 / bpm / 6
    z16 = abs(np.exp(2j * np.pi * t / T).mean())
    z3 = abs(np.exp(2j * np.pi * t / T3).mean())
    runs = []
    run = 1
    for g in gaps:
        if g < 4:
            run += 1
        else:
            runs.append(run)
            run = 1
    runs.append(run)
    return dict(
        bpm=round(bpm, 3), syllables=len(t), per_bar=round(16 * len(t) / total_steps, 2), per_second=round(len(t) / max(1e-9, t[-1] - t[0]), 2),
        onsets_by_step=on.tolist(), onset_share_by_step=[round(x / max(1, on.sum()), 4) for x in on],
        beat_counts=beat_counts.tolist(), line_end_steps=np.bincount((ends - best_shift) % 16, minlength=16).tolist(),
        line_start_steps=np.bincount((starts - best_shift) % 16, minlength=16).tolist(),
        gap_steps=np.bincount(np.clip(gaps, 0, 16), minlength=17).tolist(), syllables_per_line=np.bincount(np.clip(runs, 0, 64), minlength=65).tolist(),
        landing_mean=round(float(dev.mean()), 4), landing_spread=round(float(dev.std()), 4),
        landing_by_step=[round(float(dev[pos == s].mean()), 4) if (pos == s).any() else 0.0 for s in range(16)],
        coherence_16th=round(float(z16), 4), coherence_triplet=round(float(z3), 4))


def windowed_bpm(y, span=30.0):
    """The tempo found in each 30 s stretch, to see whether one tempo holds the whole track."""
    out = []
    for a in range(0, max(1, len(y) - int(span * SR) // 2), int(span * SR)):
        seg = y[a:a + int(span * SR)]
        if len(seg) > 10 * SR:
            b, _, c = comb_tempo(onset_strength(seg))
            out.append((round(a / SR, 1), round(b, 2), round(c, 3)))
    return out


def read_raw(path):
    x = np.fromfile(path, dtype="<i2").astype(np.float32) / 32768.0
    from scipy.signal import resample_poly
    return resample_poly(x, 160, 441).astype(np.float32)


def main():
    check = sys.argv[1] == "--check"
    args = sys.argv[2:] if check else sys.argv[1:]
    dest, paths = args[0], args[1:]
    result = {}
    for path in paths:
        y = read_raw(path) if check else np.load(path)
        syl = syllables(y)
        t = [s[0] for s in syl]
        comb_bpm, _, coh = comb_tempo(onset_strength(y))
        bpm, fine = refine(t, comb_bpm)
        phase = grid_phase(t, bpm)
        f = flow(syl, bpm, phase)
        f.update(name=os.path.basename(path), minutes=round(len(y) / SR / 60, 2), phase=round(phase, 4), coherence=round(coh, 4), comb_bpm=round(comb_bpm, 3), drift=phase_drift(t, bpm))
        f["onset_times"] = [round(x, 4) for x in t]
        result[os.path.basename(path)] = f
        ph = np.array([d[1] for d in f["drift"]])
        steady = float(np.abs(np.exp(2j * np.pi * ph).mean())) if len(ph) else 0.0
        print(f"{f['name']:14s} {f['minutes']:5.2f} min  {f['syllables']:5d} syllables  {f['per_second']:4.2f}/s  comb {comb_bpm:7.2f} -> {bpm:8.3f} BPM  "
              f"16th coherence {f['coherence_16th']:.2f} (windows {np.mean([d[2] for d in f['drift']]) if f['drift'] else 0:.2f}, phase steadiness {steady:.2f})  "
              f"{f['per_bar']:5.2f} a bar  beat weights {f['beat_counts']}")
    with open(dest, "w") as fh:
        json.dump(result, fh)


if __name__ == "__main__":
    main()
