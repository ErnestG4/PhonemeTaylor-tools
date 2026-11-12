#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A small forced aligner for one speaker: find where each syllable and phone starts in read Mandarin.

Trains on the speaker's own sentences with no outside model: 3-state left-to-right monophones, diagonal Gaussians, flat start,
Viterbi re-estimation, then splits to a few mixtures. Tones are ignored while aligning, so the pitch of the aligned syllables
can check the alignment afterwards. Single voice, read speech: it has to be good enough to cut with, not to publish.

Usage: scatalign.py DATA_DIR SPEAKER_NUMBER OUT.json
"""
import collections
import glob
import json
import os
import sys
import wave

import numpy as np

RATE = 16000
HOP = 160
WIN = 400
N_MEL = 26
N_CEP = 13
STATES = 3


def mel_bank():
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = imel(np.linspace(mel(60), mel(7600), N_MEL + 2))
    bins = np.floor((512 + 1) * pts / RATE).astype(int)
    fb = np.zeros((N_MEL, 257))
    for i in range(N_MEL):
        a, b, c = bins[i:i + 3]
        fb[i, a:b] = (np.arange(a, b) - a) / max(1, b - a)
        fb[i, b:c] = (c - np.arange(b, c)) / max(1, c - b)
    return fb


FB = mel_bank()
DCT = np.cos(np.pi * np.arange(N_CEP)[:, None] * (np.arange(N_MEL) + 0.5) / N_MEL)


def features(x):
    y = np.append(x[0], x[1:] - 0.97 * x[:-1])
    n = 1 + (len(y) - WIN) // HOP
    idx = HOP * np.arange(n)[:, None] + np.arange(WIN)
    fr = y[idx] * np.hamming(WIN)
    p = np.abs(np.fft.rfft(fr, 512)) ** 2
    m = np.log(p @ FB.T + 1e-8)
    c = m @ DCT.T
    d = np.zeros_like(c)
    d[2:-2] = (2 * (c[4:] - c[:-4]) + (c[3:-1] - c[1:-3])) / 10
    dd = np.zeros_like(c)
    dd[2:-2] = (2 * (d[4:] - d[:-4]) + (d[3:-1] - d[1:-3])) / 10
    f = np.hstack([c, d, dd])
    return (f - f.mean(0)) / (f.std(0) + 1e-6)


def read(path):
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float) / 32768.0


def parse_trn(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [l.strip() for l in f if l.strip()]
    if len(lines) < 3:
        return None
    return lines[0], lines[1].split(), lines[2].split()


def strip_tone(ph):
    return ph[:-1] if ph[-1:].isdigit() else ph


class Model:
    def __init__(self, phones, dim):
        self.index = {}
        for p in phones:
            self.index[p] = len(self.index)
        self.n = len(self.index) * STATES + 1  # the last state is the optional pause
        self.dim = dim
        self.mix = 1
        self.means = np.zeros((self.n, 1, dim))
        self.vars = np.ones((self.n, 1, dim))
        self.w = np.ones((self.n, 1))

    def sequence(self, syllables):
        """(state list, syllable owner, phone position) with an optional pause after each syllable."""
        sil = [self.index["sil"] * STATES + i for i in range(STATES)]
        pause = self.n - 1
        seq, owner, pos = list(sil), [-1] * STATES, [0] * STATES
        for s, phs in enumerate(syllables):
            for pi, ph in enumerate(phs):
                b = self.index[ph] * STATES
                for i in range(STATES):
                    seq.append(b + i)
                    owner.append(s)
                    pos.append(pi)
            seq.append(pause)
            owner.append(-2)
            pos.append(0)
        seq += sil
        owner += [-1] * STATES
        pos += [0] * STATES
        return np.array(seq), np.array(owner), np.array(pos)

    def loglik(self, feats, states):
        """Frames by unique states, best-mixture log likelihood."""
        u, inv = np.unique(states, return_inverse=True)
        m = self.means[u]  # (U, M, D)
        v = self.vars[u]
        lw = np.log(self.w[u] + 1e-12)
        const = -0.5 * np.sum(np.log(2 * np.pi * v), axis=2) + lw
        d = feats[:, None, None, :] - m[None, :, :, :]
        ll = const[None] - 0.5 * np.sum(d * d / v[None], axis=3)
        return ll.max(axis=2)[:, inv]


def viterbi(ll, is_pause):
    """Left to right; pauses may be skipped. Returns the state position per frame, and the score."""
    T, S = ll.shape
    INF = -1e30
    delta = np.full(S, INF)
    delta[0] = ll[0, 0]
    back = np.zeros((T, S), dtype=np.int32)
    idx = np.arange(S)
    # Fixed transition scores, which do little beyond keeping states from being skipped.
    for t in range(1, T):
        stay = delta
        step = np.empty(S)
        step[0] = INF
        step[1:] = delta[:-1]
        best = stay.copy()
        bp = idx.copy()
        better = step > best
        best[better] = step[better]
        bp[better] = idx[better] - 1
        # Jump over a pause.
        hop = np.full(S, INF)
        hop[2:] = np.where(is_pause[1:-1], delta[:-2], INF)
        better = hop > best
        best[better] = hop[better]
        bp[better] = idx[better] - 2
        delta = best + ll[t]
        back[t] = bp
    path = np.zeros(T, dtype=np.int32)
    path[-1] = S - 1
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path, float(delta[-1])


def reestimate(model, accum):
    for s, frames in accum.items():
        if not frames:
            continue
        x = np.vstack(frames)
        if model.mix == 1:
            model.means[s, 0] = x.mean(0)
            model.vars[s, 0] = np.maximum(x.var(0), 0.02)
            continue
        # Hard EM, one pass per iteration.
        m = model.means[s]
        v = model.vars[s]
        lw = np.log(model.w[s] + 1e-12)
        d = x[:, None, :] - m[None]
        ll = lw - 0.5 * np.sum(np.log(2 * np.pi * v), axis=1) - 0.5 * np.sum(d * d / v[None], axis=2)
        lab = ll.argmax(1)
        for c in range(model.mix):
            xc = x[lab == c]
            if len(xc) < 8:
                continue
            m[c] = xc.mean(0)
            v[c] = np.maximum(xc.var(0), 0.02)
            model.w[s, c] = len(xc) / len(x)


def split(model):
    m = model.means
    v = model.vars
    e = np.sqrt(v) * 0.2
    model.means = np.concatenate([m - e, m + e], axis=1)
    model.vars = np.concatenate([v, v], axis=1)
    model.w = np.concatenate([model.w / 2, model.w / 2], axis=1)
    model.mix *= 2


def main():
    data, speaker, out = sys.argv[1], sys.argv[2], sys.argv[3]
    wavs = []
    for p in glob.glob(os.path.join(data, "**", f"*{speaker}_*.wav"), recursive=True):
        name = os.path.basename(p)
        if name.split("_")[0][1:] == speaker:
            wavs.append(p)
    wavs = sorted(set(wavs), key=os.path.basename)
    seen = {}
    for p in wavs:
        seen.setdefault(os.path.basename(p), p)
    trn_dir = glob.glob(os.path.join(data, "**", "data"), recursive=True)
    items = []
    phones = collections.Counter()
    for name, p in sorted(seen.items()):
        utt = name[:-4].split("_")[1]
        trn = None
        for d in trn_dir:
            c = os.path.join(d, name + ".trn")
            if os.path.exists(c):
                trn = c
                break
        if trn is None:
            continue
        parsed = parse_trn(trn)
        if parsed is None:
            continue
        han, pin, ph = parsed
        # Group the phones into syllables: each syllable is initial (or glide) then final.
        if len(ph) != 2 * len(pin):
            continue
        syl = [[strip_tone(ph[2 * i]), strip_tone(ph[2 * i + 1])] for i in range(len(pin))]
        for s in syl:
            phones.update(s)
        items.append(dict(name=name, path=p, utt=utt, han=han, pinyin=pin, phones=ph, syl=syl))
    print(f"{len(items)} sentences of {len(seen)} wavs, {sum(len(i['pinyin']) for i in items)} syllables, {len(phones)} phones", flush=True)
    feats = {}
    for it in items:
        feats[it["name"]] = features(read(it["path"]))
    print("features", sum(len(v) for v in feats.values()) / 100 / 60, "minutes", flush=True)
    dim = next(iter(feats.values())).shape[1]
    model = Model(["sil"] + sorted(phones), dim)
    seqs = {it["name"]: model.sequence(it["syl"]) for it in items}
    # Global variance floor start, then a flat start.
    allf = np.vstack(list(feats.values()))
    model.vars[:] = allf.var(0)
    accum = collections.defaultdict(list)
    for it in items:
        f = feats[it["name"]]
        seq = seqs[it["name"]][0]
        keep = np.array([s != model.n - 1 for s in seq])
        s2 = seq[keep]
        # 12% silence at each end of a flat start.
        n = len(f)
        edge = int(n * 0.12)
        mid = n - 2 * edge
        marks = np.concatenate([np.linspace(0, edge, STATES + 1)[:-1], edge + np.linspace(0, mid, len(s2) - 2 * STATES + 1)[:-1], n - edge + np.linspace(0, edge, STATES + 1)])
        for i, s in enumerate(s2):
            a, b = int(marks[i]), int(marks[i + 1])
            if b > a:
                accum[s].append(f[a:b])
    pause = model.n - 1
    sil = model.index["sil"] * STATES
    accum[pause] = list(accum[sil + 1])
    reestimate(model, accum)
    schedule = [1] * 6 + [2] * 3 + [4] * 3 + [8] * 3
    path = {}
    for it_no, mix in enumerate(schedule):
        while model.mix < mix:
            split(model)
        accum = collections.defaultdict(list)
        total = 0.0
        for it in items:
            f = feats[it["name"]]
            seq, _, _ = seqs[it["name"]]
            if len(f) < len(seq):
                continue
            ll = model.loglik(f, seq)
            pth, score = viterbi(ll, seq == pause)
            total += score
            path[it["name"]] = pth
            st = seq[pth]
            for s in np.unique(st):
                accum[int(s)].append(f[st == s])
        reestimate(model, accum)
        print(f"iteration {it_no} mix {mix}: log likelihood per frame {total / len(allf):.3f}", flush=True)
    # Syllable and phone edges in seconds.
    result = []
    for it in items:
        if it["name"] not in path:
            continue
        seq, owner, pos = seqs[it["name"]]
        pth = path[it["name"]]
        own = owner[pth]
        pp = pos[pth]
        syl = []
        for s in range(len(it["pinyin"])):
            w = np.nonzero(own == s)[0]
            if len(w) == 0:
                syl.append(None)
                continue
            final = w[pp[w] == 1]
            syl.append(dict(py=it["pinyin"][s], ini=it["phones"][2 * s], fin=it["phones"][2 * s + 1], t0=int(w[0]) / 100,
                            t1=(int(final[0]) if len(final) else int(w[-1])) / 100, t2=(int(w[-1]) + 1) / 100))
        result.append(dict(name=it["name"], han=it["han"], path=it["path"], syllables=syl))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
