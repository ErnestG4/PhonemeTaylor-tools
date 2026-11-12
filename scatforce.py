#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""An English forced aligner for PhonemeTaylor: given audio and its words, where every phone and syllable starts.

The model is scatalign.py's (3-state left-to-right monophones, diagonal Gaussians, up to 8 mixtures, Viterbi re-estimation), started from
labelled speech instead of a flat start: CMU ARCTIC voices come with Festival's phone labels, so each phone's frames are known from the
outset. New audio is aligned from its words through the CMU Pronouncing Dictionary (its unstressed AH0 is Festival's schwa, ax), with an
optional pause between words. A new voice can then adapt: a few passes re-estimating the model on that voice's own audio and words.

  scatforce.py train MODEL.npz VOICE_DIR...                       train on ARCTIC voices (festival/utts and wav)
  scatforce.py check MODEL.npz CMUDICT VOICE_DIR [--adapt N]      align a voice from its sentences only, and score against its labels
  scatforce.py align MODEL.npz CMUDICT OUT.json ITEMS.json [--adapt N]
        ITEMS.json: [{"name", "path" (16-bit WAV), "words": "the text"}]; writes the aligned format scatkit.py reads, with words, word
        times and every phone's times besides.
"""
import collections
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scatalign as S              # noqa: E402
import scatarctic as A             # noqa: E402
from scatwordalign import VOWELS, load_dict, norm_word, syllabify   # noqa: E402

FRAME_S = S.HOP / S.RATE


def read16k(path):
    import wave
    from math import gcd
    from scipy.signal import resample_poly
    with wave.open(path) as w:
        rate, ch, width, raw = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.readframes(w.getnframes())
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(float) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        x = ((b[:, 0].astype(np.int32) | b[:, 1].astype(np.int32) << 8 | b[:, 2].astype(np.int32) << 16) << 8 >> 8) / 8388608.0
    else:
        raise ValueError(f"{path}: 16 or 24-bit WAV please")
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    if rate != S.RATE:
        g = gcd(rate, S.RATE)
        x = resample_poly(x, S.RATE // g, rate // g)
    return x


def arctic_items(voice):
    """[(name, wav path, syllables as [(phones, stress)], phone times)] from Festival's labels."""
    out = []
    for utt in sorted(glob.glob(os.path.join(voice, "festival", "utts", "*.utt"))):
        name = os.path.basename(utt)[:-4]
        wav = os.path.join(voice, "wav", name + ".wav")
        if not os.path.exists(wav):
            continue
        try:
            syl = A.syllables(utt)
        except (ValueError, KeyError, IndexError):
            continue
        out.append((name, wav, syl))
    return out


def save(model, path):
    np.savez(path, phones=np.array(list(model.index)), means=model.means, vars=model.vars, w=model.w, mix=model.mix)


def load(path):
    z = np.load(path)
    m = S.Model(list(z["phones"]), int(z["means"].shape[2]))
    m.means, m.vars, m.w, m.mix = z["means"], z["vars"], z["w"], int(z["mix"])
    return m


def embedded(model, items, feats, schedule, quiet=False):
    """Viterbi re-estimation over (name, syllable phone lists) items; returns the paths of the last pass."""
    pause = model.n - 1
    paths = {}
    for it_no, mix in enumerate(schedule):
        while model.mix < mix:
            S.split(model)
        accum = collections.defaultdict(list)
        total, frames = 0.0, 0
        for name, syls in items:
            f = feats[name]
            seq, _, _ = model.sequence(syls)
            if len(f) < len(seq):
                continue
            pth, score = S.viterbi(model.loglik(f, seq), seq == pause)
            total += score
            frames += len(f)
            paths[name] = pth
            st = seq[pth]
            for s in np.unique(st):
                accum[int(s)].append(f[st == s])
        S.reestimate(model, accum)
        if not quiet:
            print(f"  pass {it_no} mix {mix}: log likelihood per frame {total / max(1, frames):.3f}", flush=True)
    return paths


def train(dest, voices):
    data = [it for v in voices for it in arctic_items(v)]
    feats = {n: S.features(read16k(w)) for n, w, _ in data}
    phones = sorted({p for _, _, syl in data for ph, _ in syl for p, _, _ in ph})
    model = S.Model(["sil"] + phones, next(iter(feats.values())).shape[1])
    print(f"{len(data)} labelled sentences, {sum(len(f) for f in feats.values()) / 6000:.1f} minutes, {len(phones)} phones", flush=True)
    # The labels' own frames: each phone split in three for its states, and what no phone covers is silence.
    accum = collections.defaultdict(list)
    allf = np.vstack(list(feats.values()))
    model.vars[:] = allf.var(0)
    sil = model.index["sil"] * S.STATES
    for name, _, syl in data:
        f = feats[name]
        covered = np.zeros(len(f), bool)
        for ph, _ in syl:
            for p, t0, t1 in ph:
                a, b = int(t0 / FRAME_S), min(len(f), max(int(t0 / FRAME_S) + 3, int(t1 / FRAME_S)))
                covered[a:b] = True
                cuts = np.linspace(a, b, S.STATES + 1).astype(int)
                for i in range(S.STATES):
                    if cuts[i + 1] > cuts[i]:
                        accum[model.index[p] * S.STATES + i].append(f[cuts[i]:cuts[i + 1]])
        if (~covered).any():
            accum[sil + 1].append(f[~covered])
    for i in (0, 2):
        accum[sil + i] = list(accum[sil + 1])
    accum[model.n - 1] = list(accum[sil + 1])
    S.reestimate(model, accum)
    items = [(n, [[p for p, _, _ in ph] for ph, _ in syl]) for n, _, syl in data]
    embedded(model, items, feats, [1, 1, 2, 2, 4, 4, 8, 8])
    save(model, dest)
    print("wrote", dest)


def word_syllables(text, cmu, model):
    """[(word, [(phones, stress)])] for the words the dictionary and the model know; None if any word is unknown."""
    out = []
    for raw in re.findall(r"[A-Za-z'’]+", text):
        w = norm_word(raw)
        if w not in cmu:
            return None
        sy = []
        for onset, nucleus, coda, stress in syllabify(cmu[w]):
            ph = onset + [nucleus] + coda
            ph = ["ax" if (q == "ah" and stress == 0 and "ax" in model.index) else q for q in ph]
            if any(q not in model.index for q in ph):
                return None
            sy.append((ph, stress))
        out.append((w, sy))
    return out


def align_items(model, cmu, items, adapt=0):
    """items: [(name, audio, text)] -> {name: [(word, syllable index, phones, stress, [(phone, t0, t1)])]}"""
    feats, plans = {}, {}
    for name, x, text in items:
        ws = word_syllables(text, cmu, model)
        if not ws:
            continue
        feats[name] = S.features(x)
        plans[name] = ws
    syl_items = [(n, [ph for _, sy in ws for ph, _ in sy]) for n, ws in plans.items()]
    if adapt:
        print(f"adapting to the voice: {adapt} passes over {len(syl_items)} items", flush=True)
        embedded(model, syl_items, feats, [model.mix] * adapt)
    paths = embedded(model, syl_items, feats, [model.mix], quiet=True)   # (one more pass: the final paths)
    out = {}
    for name, syls in syl_items:
        if name not in paths:
            continue
        seq, owner, pos = model.sequence(syls)
        pth = paths[name]
        own, pp = owner[pth], pos[pth]
        res, k = [], 0
        for w, sy in plans[name]:
            for si, (ph, stress) in enumerate(sy):
                frames = np.nonzero(own == k)[0]
                times = []
                for j, p in enumerate(ph):
                    fj = frames[pp[frames] == j]
                    times.append((p, float(fj[0] * FRAME_S) if len(fj) else None, float((fj[-1] + 1) * FRAME_S) if len(fj) else None))
                res.append((w, si, ph, stress, times))
                k += 1
        out[name] = res
    return out


def to_aligned(name, path, res):
    """scatkit.py's format: py (phones and a stress digit), ini, fin, t0 (start), t1 (vowel start), t2 (end)."""
    syl = []
    for w, si, ph, stress, times in res:
        nuc = next((i for i, p in enumerate(ph) if p in VOWELS or p == "ax"), None)
        if nuc is None or times[0][1] is None or times[-1][2] is None or times[nuc][1] is None:
            continue
        names = ["ah" if p == "ax" else p for p in ph]
        syl.append(dict(py=".".join(names) + ("1" if stress else "2"), ini=".".join(names[:nuc]), fin=".".join(names[nuc:]),
                        t0=times[0][1], t1=times[nuc][1], t2=times[-1][2], word=w, at=times[0][1],
                        phones=[[p, a, b] for p, a, b in times]))
    return dict(name=name, han="", path=os.path.abspath(path), syllables=syl)


def check(model_path, dict_path, voice, adapt):
    model = load(model_path)
    cmu = load_dict(dict_path)
    txt = dict(re.findall(r'\( (arctic_\w+) "(.*)" \)', open(os.path.join(voice, "etc", "txt.done.data"), encoding="latin-1").read()))
    data = arctic_items(voice)
    items = [(n, read16k(w), txt[n]) for n, w, _ in data if n in txt]
    labels = {n: syl for n, _, syl in data}
    got = align_items(model, cmu, items, adapt)
    d0, d1, used = [], [], 0
    for name, res in got.items():
        lab = labels[name]
        if len(lab) != len(res):
            continue            # the dictionary and Festival split this sentence differently: compare only like with like
        used += 1
        for (ph, _), (w, si, aph, stress, times) in zip(lab, res):
            nuc_l = next((i for i, (p, _, _) in enumerate(ph) if p in VOWELS or p == "ax"), None)
            nuc_a = next((i for i, (p, _, _) in enumerate(times) if p in VOWELS or p == "ax"), None)
            if times[0][1] is not None:
                d0.append(abs(times[0][1] - ph[0][1]))
            if nuc_l is not None and nuc_a is not None and times[nuc_a][1] is not None:
                d1.append(abs(times[nuc_a][1] - ph[nuc_l][1]))
    d0, d1 = np.array(d0) * 1000, np.array(d1) * 1000
    print(f"{used} of {len(items)} sentences comparable; syllable starts: median {np.median(d0):.0f} ms, {100*(d0 <= 20).mean():.0f}% within 20 ms, "
          f"{100*(d0 <= 50).mean():.0f}% within 50 ms; vowel starts: median {np.median(d1):.0f} ms, {100*(d1 <= 20).mean():.0f}% within 20 ms, "
          f"{100*(d1 <= 50).mean():.0f}% within 50 ms")


def align(model_path, dict_path, dest, items_path, adapt):
    model = load(model_path)
    cmu = load_dict(dict_path)
    spec = json.load(open(items_path))
    items = [(it["name"], read16k(it["path"]), it["words"]) for it in spec]
    got = align_items(model, cmu, items, adapt)
    paths = {it["name"]: it["path"] for it in spec}
    out = [to_aligned(n, paths[n], res) for n, res in got.items()]
    extra = {it["name"]: it for it in spec}
    for o in out:                       # a chunk of a longer track: where its syllables are in the whole track, for grid studies
        it = extra[o["name"]]
        if "track" in it:
            for sy in o["syllables"]:
                sy["track"], sy["at"] = it["track"], round(it.get("offset", 0.0) + sy["t0"], 4)
    json.dump(out, open(dest, "w"))
    print(f"aligned {len(out)} of {len(items)} items ({len(items) - len(out)} had words the dictionary doesn't know), "
          f"{sum(len(o['syllables']) for o in out)} syllables")


def main():
    cmd = sys.argv[1]
    adapt = int(sys.argv[sys.argv.index("--adapt") + 1]) if "--adapt" in sys.argv else 0
    args = [a for i, a in enumerate(sys.argv[2:]) if a != "--adapt" and (i == 0 or sys.argv[2:][i - 1] != "--adapt")]
    if cmd == "train":
        train(args[0], args[1:])
    elif cmd == "check":
        check(args[0], args[1], args[2], adapt)
    elif cmd == "align":
        align(args[0], args[1], args[2], args[3], adapt)


if __name__ == "__main__":
    main()
