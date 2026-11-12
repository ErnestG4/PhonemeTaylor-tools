#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""How a rapper rhymes, from acapellas without transcripts: which line ends share a vowel, and how far back the match runs.

1. A vowel space, learned from labelled speech (CMU ARCTIC voices and their Festival labels): 12 MFCCs at the loudest frame of each vowel,
   with each voice's mean taken away (so a voice's colour cancels), projected by LDA onto the directions that tell vowels apart.
2. A same-vowel test in that space, checked on a voice it wasn't trained on: how often two vowels are judged the same when they are, and
   different when they aren't.
3. On the acapellas: syllable nuclei from flowlearn.py, lines split at breaths (a gap of 250 ms or more), and for each line end, whether
   it shares a vowel with the previous line's end, and whether the syllables before them do too (multisyllable rhymes). Against chance:
   the same test on line ends paired at random.

Usage: rhymelearn.py OUT.json --arctic VOICE_DIR [VOICE_DIR...] --tracks TRACK.npy... [--check HOST]
  --check HOST: also run step 3 on scat_host renders (PhonemeTaylor's phrases, whose vowels are known) at POETRY 0 and 20.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flowlearn as F          # noqa: E402
import scatarctic as A         # noqa: E402

SR = 16000
VOWEL_GROUP = {"aa": "aa", "ae": "ae", "ah": "ah", "ax": "ah", "ao": "ao", "aw": "aw", "ay": "ay", "eh": "eh", "er": "er", "ey": "ey",
               "ih": "ih", "iy": "iy", "ow": "ow", "oy": "oy", "uh": "uh", "uw": "uw"}


def mel_matrix(n_fft=512, bands=26, lo=100.0, hi=6000.0):
    hz = np.fft.rfftfreq(n_fft, 1 / SR)
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    pts = np.linspace(mel(lo), mel(hi), bands + 2)
    edges = 700 * (10 ** (pts / 2595) - 1)
    m = np.zeros((bands, len(hz)))
    for i in range(bands):
        a, c, b = edges[i], edges[i + 1], edges[i + 2]
        m[i] = np.clip(np.minimum((hz - a) / (c - a), (b - hz) / (b - c)), 0, None)
    return m


MEL = mel_matrix()
DCT = np.cos(np.pi / 26 * (np.arange(26)[None, :] + 0.5) * np.arange(13)[:, None])


def mfcc_at(y, centres_s):
    """12 MFCCs (c1..c12), averaged over 30 ms around each centre."""
    out = []
    for c in centres_s:
        i = int(c * SR)
        seg = y[max(0, i - 400):i + 400]
        if len(seg) < 800:
            seg = np.pad(seg, (0, 800 - len(seg)))
        fr = F.frames(seg, 400, 80)[2:7] * np.hanning(400)
        p = np.abs(np.fft.rfft(fr, n=512, axis=1)) ** 2
        c13 = (np.log(p @ MEL.T + 1e-9)) @ DCT.T
        out.append(c13.mean(0)[1:])
    return np.array(out)


def arctic_vowels(voice, limit=None):
    """(features, vowel labels) for every vowel in a voice, at its loudest frame."""
    feats, labels = [], []
    utts = sorted(glob.glob(os.path.join(voice, "festival", "utts", "*.utt")))[:limit]
    for utt in utts:
        wav = os.path.join(voice, "wav", os.path.basename(utt)[:-4] + ".wav")
        if not os.path.exists(wav):
            continue
        y = np.frombuffer(open(wav, "rb").read()[44:], dtype="<i2").astype(np.float32) / 32768.0
        try:
            syl = A.syllables(utt)
        except (ValueError, KeyError, IndexError):
            continue
        db, _ = F.envelope(y)
        centres, labs = [], []
        for phones, _stress in syl:
            for name, t0, t1 in phones:
                if name in VOWEL_GROUP and t1 - t0 >= 0.04:
                    a, b = int(t0 * SR / 80), max(int(t0 * SR / 80) + 1, int(t1 * SR / 80))
                    k = a + int(np.argmax(db[a:b])) if b <= len(db) else a
                    centres.append(k * 80 / SR)
                    labs.append(VOWEL_GROUP[name])
        if centres:
            feats.append(mfcc_at(y, centres))
            labels += labs
    X = np.concatenate(feats)
    return X - X.mean(0), np.array(labels)


def lda(X, y, dims=8):
    classes = sorted(set(y))
    mu = X.mean(0)
    Sw = np.zeros((X.shape[1],) * 2)
    Sb = np.zeros_like(Sw)
    for c in classes:
        Xc = X[y == c]
        m = Xc.mean(0)
        Sw += (Xc - m).T @ (Xc - m)
        Sb += len(Xc) * np.outer(m - mu, m - mu)
    w, V = np.linalg.eig(np.linalg.solve(Sw + 1e-6 * np.eye(len(Sw)), Sb))
    order = np.argsort(-w.real)
    W = V[:, order[:dims]].real
    Z = X @ W
    return W / Z.std(0)


def same_vowel_check(Ztr, ytr, Zte, yte, rng):
    """Pick the distance threshold on the training voice, then score pairs on the other voice."""
    def pairs(Z, y, n=20000):
        i, j = rng.integers(0, len(Z), n), rng.integers(0, len(Z), n)
        same = y[i] == y[j]
        # balance: as many same pairs as different ones
        idx_same = np.nonzero(same)[0]
        idx_diff = np.nonzero(~same)[0][:len(idx_same)]
        k = np.concatenate([idx_same, idx_diff])
        return np.linalg.norm(Z[i[k]] - Z[j[k]], axis=1), same[k]
    d, s = pairs(Ztr, ytr)
    ths = np.quantile(d, np.linspace(0.05, 0.95, 91))
    acc = [((d < t) == s).mean() for t in ths]
    th = float(ths[int(np.argmax(acc))])
    d2, s2 = pairs(Zte, yte)
    return th, float(((d2 < th) == s2).mean()), float((d2[s2] < th).mean()), float((d2[~s2] >= th).mean())


def lines_of(syl, gap=0.25):
    """Split syllable nuclei into lines at breaths."""
    lines, cur = [], []
    for i, s in enumerate(syl):
        if cur and s[0] - syl[i - 1][1] > gap + (syl[i - 1][1] - syl[i - 1][0]):
            lines.append(cur)
            cur = []
        cur.append(s)
    if cur:
        lines.append(cur)
    return [l for l in lines if len(l) >= 3]


def rhyme_stats(lines_z, same):
    """For consecutive lines: does the end match, and how many syllables back does the match run? And the same for random pairs."""
    def run_back(a, b):
        n = 0
        while n < min(len(a), len(b)) and same(a[-1 - n], b[-1 - n]):
            n += 1
        return n
    runs = [run_back(lines_z[i - 1], lines_z[i]) for i in range(1, len(lines_z))]
    rng = np.random.default_rng(1)
    rand = []
    for _ in range(4 * len(lines_z)):
        i, j = rng.integers(0, len(lines_z), 2)
        if abs(int(i) - int(j)) > 3:
            rand.append(run_back(lines_z[i], lines_z[j]))
    r, q = np.array(runs), np.array(rand)
    return dict(lines=len(lines_z), end_match=round(float((r >= 1).mean()), 3), two_back=round(float((r >= 2).mean()), 3),
                three_back=round(float((r >= 3).mean()), 3), chance_end=round(float((q >= 1).mean()), 3), chance_two=round(float((q >= 2).mean()), 3),
                chance_three=round(float((q >= 3).mean()), 3), mean_run=round(float(r.mean()), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--arctic", nargs="+", required=True)
    ap.add_argument("--tracks", nargs="*", default=[])
    ap.add_argument("--check")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    voices = [arctic_vowels(v) for v in a.arctic]
    for v, (X, y) in zip(a.arctic, voices):
        print(f"{os.path.basename(v.rstrip('/'))}: {len(y)} vowels")
    result = {}
    # Cross-voice check: train on one, test on the other.
    if len(voices) >= 2:
        for tr, te in ((0, 1), (1, 0)):
            W = lda(*voices[tr])
            th, acc, hit, rej = same_vowel_check(voices[tr][0] @ W, voices[tr][1], voices[te][0] @ W, voices[te][1], rng)
            print(f"same-vowel test, trained on voice {tr}, tested on voice {te}: {100*acc:.0f}% right ({100*hit:.0f}% of same pairs, {100*rej:.0f}% of different)")
            result[f"check_{tr}_{te}"] = dict(accuracy=acc, same=hit, different=rej)
    X = np.concatenate([v[0] for v in voices])
    y = np.concatenate([v[1] for v in voices])
    W = lda(X, y)
    th, acc, hit, rej = same_vowel_check(X @ W, y, X @ W, y, rng)
    same = lambda p, q: np.linalg.norm(p - q) < th
    def analyse(name, yaudio):
        syl = F.syllables(yaudio)
        ls = lines_of(syl)
        Z = mfcc_at(yaudio, [s[1] for s in syl])
        Z = (Z - Z.mean(0)) @ W
        where = {s[1]: i for i, s in enumerate(syl)}
        lz = [[Z[where[s[1]]] for s in l] for l in ls]
        st = rhyme_stats(lz, same)
        print(f"{name:20s} {st['lines']:4d} lines: ends share a vowel {100*st['end_match']:3.0f}% (chance {100*st['chance_end']:3.0f}%), "
              f"two back {100*st['two_back']:3.0f}% ({100*st['chance_two']:3.0f}%), three back {100*st['three_back']:3.0f}% ({100*st['chance_three']:3.0f}%)")
        return st
    for path in a.tracks:
        result[os.path.basename(path)] = analyse(os.path.basename(path), np.load(path))
    if a.check:
        import subprocess
        import tempfile
        d = tempfile.mkdtemp()
        for poetry in (0, 20):
            for flow in (0, 1):
                raw = os.path.join(d, f"p{poetry}_f{flow}.raw")
                subprocess.run([a.check, raw, "45", "48", "90", "0", "0", "11", "3", "8", "240", "120", "0", "0", "2", "1", str(poetry), str(flow)], capture_output=True)
                result[f"render_poetry{poetry}_flow{flow}"] = analyse(f"render P{poetry} {'rap' if flow else 'scat'}", F.read_raw(raw))
                os.remove(raw)
    json.dump(result, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
