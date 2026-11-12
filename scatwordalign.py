#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Syllables with times for audio that comes with words but no phone labels: an acapella transcribed by scatwords.py, say. Writes the same
aligned format as scatalign.py and scatarctic.py, so scatkit.py builds a kit from it.

Each word is looked up in the CMU Pronouncing Dictionary (BSD-style licence, used here as a tool, not shipped) and split into syllables,
consonants going to the following vowel as far as English allows a syllable to start with them. Then each syllable is pinned to a vowel
nucleus found in the audio (flowlearn.py's detector): a word is kept only when the nuclei inside its time span (widened by 80 ms) number
exactly its syllables, which keeps the cuts honest. A syllable starts a consonant's worth (about 60 ms each, never before the last syllable's
end) ahead of its vowel, its vowel starts where the rise into the nucleus crosses halfway, and it ends where the next starts or after its
coda. Runs of four or more identical words are cut to three, since that's where Whisper tends to loop and invent times.

Each line (words between breaths of 250 ms or more) is written as its own 16 kHz WAV next to OUT.json, since scatkit.py analyses whole files.

Usage: scatwordalign.py WORDS.json CMUDICT OUT.json OUT_WAV_DIR TRACK.npy...
"""
import json
import os
import re
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flowlearn as F    # noqa: E402

SR = 16000
VOWELS = {"aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw"}
ONSETS = {"", "b", "ch", "d", "dh", "f", "g", "hh", "jh", "k", "l", "m", "n", "p", "r", "s", "sh", "t", "th", "v", "w", "y", "z", "zh",
          "b.l", "b.r", "b.y", "d.r", "d.w", "d.y", "f.l", "f.r", "f.y", "g.l", "g.r", "g.w", "hh.y", "k.l", "k.r", "k.w", "k.y", "m.y",
          "n.y", "p.l", "p.r", "p.y", "s.k", "s.l", "s.m", "s.n", "s.p", "s.t", "s.w", "sh.r", "t.r", "t.w", "th.r", "v.y", "s.k.r",
          "s.k.w", "s.p.l", "s.p.r", "s.t.r", "s.k.y", "s.p.y"}
CONS_S = 0.06


def load_dict(path):
    d = {}
    for line in open(path, encoding="latin-1"):
        parts = line.split("#")[0].split()
        if not parts:
            continue
        w = re.sub(r"\(\d+\)$", "", parts[0])
        if w not in d:
            d[w] = [p.lower() for p in parts[1:]]
    return d


def syllabify(phones):
    """[(onset, nucleus, coda, stress)] by maximal legal onsets."""
    bare = [re.sub(r"\d", "", p) for p in phones]
    nuc = [i for i, p in enumerate(bare) if p in VOWELS]
    if not nuc:
        return []
    out = []
    start = 0
    for j, v in enumerate(nuc):
        nxt = nuc[j + 1] if j + 1 < len(nuc) else None
        if nxt is None:
            end = len(bare)
        else:
            between = bare[v + 1:nxt]
            split = len(between)
            for k in range(len(between) + 1):
                if ".".join(between[k:]) in ONSETS:
                    split = k
                    break
            end = v + 1 + split
        stress = int(re.sub(r"\D", "", phones[v]) or 0)
        out.append((bare[start:v], bare[v], bare[v + 1:end], stress))
        start = end
    return out


def norm_word(w):
    w = w.lower().replace("’", "'")
    w = re.sub(r"[^a-z']", "", w)
    return w.strip("'") if w.strip("'") else w


def main():
    words_path, dict_path, dest, wav_dir = sys.argv[1:5]
    tracks = sys.argv[5:]
    os.makedirs(wav_dir, exist_ok=True)
    words_all = json.load(open(words_path))
    cmu = load_dict(dict_path)
    aligned = []
    totals = dict(words=0, known=0, kept=0, syllables=0)
    for path in tracks:
        name = os.path.basename(path)
        y = np.load(path)
        syl = F.syllables(y)
        db, _ = F.envelope(y)
        nuclei = np.array([s[1] for s in syl])
        # The halfway rise before each nucleus: where its vowel starts.
        vstart = []
        for s in syl:
            p = int(s[1] * SR / 80)
            lo = max(0, p - 40)
            m = lo + int(np.argmin(db[lo:p + 1]))
            half = db[m] + 0.5 * (db[p] - db[m])
            vstart.append((m + int(np.argmax(db[m:p + 1] >= half))) * 80 / SR)
        vstart = np.array(vstart)
        words = words_all[name]["words"]
        lines, cur, recent = [], [], []
        for w in words:
            if w["t0"] is None or w["t1"] is None:
                continue
            # Runs of four or more identical words are where Whisper loops, with times it makes up: keep the first three.
            if len(recent) >= 3 and all(r == norm_word(w["w"]) for r in recent[-3:]):
                continue
            recent.append(norm_word(w["w"]))
            if cur and w["t0"] - cur[-1]["t1"] >= 0.25:
                lines.append(cur)
                cur = []
            cur.append(w)
        if cur:
            lines.append(cur)
        for li, line in enumerate(lines):
            rec = []
            for w in line:
                totals["words"] += 1
                key = norm_word(w["w"])
                if key not in cmu:
                    continue
                totals["known"] += 1
                sy = syllabify(cmu[key])
                inside = np.nonzero((nuclei >= w["t0"] - 0.08) & (nuclei <= w["t1"] + 0.08))[0]
                if len(sy) == 0 or len(inside) != len(sy):
                    continue
                totals["kept"] += 1
                for (onset, nucleus, coda, stress), ni in zip(sy, inside):
                    t1 = float(vstart[ni])
                    prev_end = rec[-1]["t2"] if rec else w["t0"] - 0.05
                    t0 = max(prev_end, t1 - CONS_S * len(onset), w["t0"] - 0.08)
                    t2 = float(nuclei[ni]) + max(0.06, float(nuclei[ni]) - t1) + CONS_S * len(coda)
                    if ni + 1 < len(nuclei):
                        t2 = min(t2, float(vstart[ni + 1]) - CONS_S * 0.5)
                    t2 = max(t2, float(nuclei[ni]) + 0.04)
                    if t1 <= t0:
                        t1 = t0 + 0.01
                    names = onset + [nucleus] + coda
                    rec.append(dict(py=".".join(names) + ("1" if stress else "2"), ini=".".join(onset), fin=".".join([nucleus] + coda),
                                    t0=t0, t1=t1, t2=t2, word=key))
                    totals["syllables"] += 1
            if not rec:
                continue
            a = max(0.0, rec[0]["t0"] - 0.1)
            b = rec[-1]["t2"] + 0.1
            # Whisper's times can run backwards across a chunk's edge: keep the syllables that run forwards, each inside its own times.
            good, last = [], -1.0
            for x in rec:
                x["t1"] = min(max(x["t1"], x["t0"] + 0.01), x["t2"] - 0.03)
                if x["t0"] >= last and x["t0"] < x["t1"] < x["t2"]:
                    good.append(x)
                    last = x["t0"]
            totals["syllables"] -= len(rec) - len(good)
            rec = good
            if not rec:
                continue
            a = max(0.0, min(x["t0"] for x in rec) - 0.1)
            b = max(x["t2"] for x in rec) + 0.1
            if b - a < 0.3 or b - a > 60:
                totals["syllables"] -= len(rec)
                continue
            seg = y[int(a * SR):int(b * SR)]
            out = os.path.join(wav_dir, f"{name[:-4]}_{li:03d}.wav")
            with wave.open(out, "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR)
                wf.writeframes((np.clip(seg, -1, 1) * 32767).astype("<i2").tobytes())
            for s in rec:
                s["track"], s["at"] = name, round(s["t0"], 4)      # where it starts in the whole track, for grid studies
                s["t0"] -= a; s["t1"] -= a; s["t2"] -= a
            aligned.append(dict(name=f"{name[:-4]}_{li:03d}", han=" ".join(w["w"] for w in line), path=os.path.abspath(out), syllables=rec))
    json.dump(aligned, open(dest, "w"))
    print(f"{totals['words']} words, {totals['known']} in the dictionary ({100*totals['known']/max(1,totals['words']):.0f}%), "
          f"{totals['kept']} kept with matching nuclei ({100*totals['kept']/max(1,totals['known']):.0f}%), {totals['syllables']} syllables in {len(aligned)} lines")


if __name__ == "__main__":
    main()
