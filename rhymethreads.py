#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rhyme threads: how many rhyme sounds a rapper keeps going at once, how they interleave, how evenly each thread's hits are spaced, and
how much consonance runs underneath. On the sixteenth grid of each track whose tempo holds (flowlearn.py), stressed syllables only, in
windows of two bars (32 sixteenths), against the same syllables with their sounds shuffled within each track.

A thread is a sound shared by two or more stressed syllables of different words in a window:
  rime        the vowel and everything after it (a full rhyme)
  vowel       the vowel alone (assonance), counted when the thread holds two or more different rimes
  consonance  the last consonant, counted when the thread holds two or more different vowels (not a rhyme)
  onset       the first consonant (alliteration), counted when the thread holds two or more different rimes
  consonant   any consonant at all, onset or coda ("sound, bounce, consonance, scene": n and s), when the thread holds two or more rimes

Measured per window: threads of each type; for the two biggest rhyme (rime or vowel) threads, the order their hits come in (alternating
ABAB, paired AABB, nested ABBA, as share of four-hit runs); evenness, the spread of gaps between a thread's hits (coefficient of
variation, lower is more even, as a Euclidean rhythm is); and the shapes threads take: (hits, span in sixteenths) and the gaps between hits.

Usage: rhymethreads.py OUT.json NAME=ALIGNED.json:FLOW.json[:COHERENCE:STEADY] ... [--shuffles 100]
"""
import collections
import json
import re
import sys

import numpy as np

WIN = 32
VOWELS = {"aa", "ae", "ah", "ao", "aw", "ax", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw"}


def threads(win, kind):
    """win: [(step, rime, vowel, last, word, onset, consonants)]. The threads of one kind: {sound: [indices]}."""
    groups = collections.defaultdict(list)
    for i, x in enumerate(win):
        st, rime, vowel, last, word, onset, cons = x
        if kind == "consonant":
            for c in cons:
                groups[c].append(i)
            continue
        key = rime if kind == "rime" else vowel if kind == "vowel" else onset if kind == "onset" else last
        if key:
            groups[key].append(i)
    out = {}
    for key, idx in groups.items():
        if len({win[i][4] for i in idx}) < 2:
            continue
        if kind == "vowel" and len({win[i][1] for i in idx}) < 2:
            continue
        if kind == "consonance" and len({win[i][2] for i in idx}) < 2:
            continue
        if kind in ("onset", "consonant") and len({win[i][1] for i in idx}) < 2:
            continue
        out[key] = idx
    return out


def measure(windows):
    m = collections.Counter()
    gaps_cv, shapes, gapc = [], collections.Counter(), collections.Counter()
    order = collections.Counter()
    for win in windows:
        m["windows"] += 1
        m["stressed"] += len(win)
        seen_c, seen_v = set(), set()           # repetition density: a sound already heard in this window
        for x in sorted(win):
            for c in x[6]:
                m["cons_tokens"] += 1
                m["cons_repeat"] += c in seen_c
            seen_c.update(x[6])
            m["vowel_tokens"] += 1
            m["vowel_repeat"] += x[2] in seen_v
            seen_v.add(x[2])
        th = {k: threads(win, k) for k in ("rime", "vowel", "consonance", "onset", "consonant")}
        for k, t in th.items():
            m[k] += len(t)
            m[k + "_members"] += sum(len(v) for v in t.values())
        rh = sorted(list(th["rime"].values()) + list(th["vowel"].values()), key=len, reverse=True)
        if len(rh) >= 2:
            a, b = set(rh[0]), set(rh[1])
            seq = "".join("A" if i in a else "B" for i in sorted(a | b))
            for j in range(len(seq) - 3):
                q = seq[j:j + 4]
                if q.count("A") == 2:
                    order["ABAB" if q in ("ABAB", "BABA") else "AABB" if q in ("AABB", "BBAA") else "ABBA"] += 1
        for t in list(th["rime"].values()) + list(th["vowel"].values()):
            steps = sorted(win[i][0] for i in t)
            g = np.diff(steps)
            g = g[g > 0]
            for x in g:
                gapc[int(x)] += 1
            if len(steps) >= 3 and len(g) >= 2:
                gaps_cv.append(float(np.std(g) / np.mean(g)))
            shapes[(len(steps), int(steps[-1] - steps[0]))] += 1
    return m, gaps_cv, shapes, gapc, order


def lag_profile(tracks, maxlag=16):
    """For pairs of stressed syllables of different words 1 .. maxlag sixteenths apart: how often they share the vowel, the rime, and
    any consonant."""
    n = np.zeros(maxlag + 1); v = np.zeros(maxlag + 1); r = np.zeros(maxlag + 1); c = np.zeros(maxlag + 1)
    for seq in tracks.values():
        for i in range(len(seq)):
            for j in range(i + 1, len(seq)):
                g = seq[j][0] - seq[i][0]
                if g > maxlag:
                    break
                if g <= 0 or seq[i][4] == seq[j][4]:
                    continue
                n[g] += 1; v[g] += seq[i][2] == seq[j][2]; r[g] += seq[i][1] == seq[j][1]; c[g] += bool(set(seq[i][6]) & set(seq[j][6]))
    return n, v, r, c


def summary(m, cv, order):
    w = max(1, m["windows"])
    tot = max(1, sum(order.values()))
    return dict(threads_rime=m["rime"] / w, threads_vowel=m["vowel"] / w, threads_consonance=m["consonance"] / w,
                threads_onset=m["onset"] / w, threads_consonant=m["consonant"] / w,
                share_in_onset=m["onset_members"] / max(1, m["stressed"]),
                consonant_repeats=m["cons_repeat"] / max(1, m["cons_tokens"]), vowel_repeats=m["vowel_repeat"] / max(1, m["vowel_tokens"]), consonant_members_per_syllable=m["consonant_members"] / max(1, m["stressed"]),
                share_in_rime=m["rime_members"] / max(1, m["stressed"]), share_in_consonance=m["consonance_members"] / max(1, m["stressed"]),
                evenness_cv=float(np.mean(cv)) if cv else None, abab=order["ABAB"] / tot, aabb=order["AABB"] / tot, abba=order["ABBA"] / tot,
                stressed_per_window=m["stressed"] / w)


def load(spec):
    name, rest = spec.split("=", 1)
    parts = rest.split(":")
    aligned, flow = parts[0], parts[1]
    coh = float(parts[2]) if len(parts) > 2 else 0.14
    steady = float(parts[3]) if len(parts) > 3 else 0.85
    good = {}
    for tr, f in json.load(open(flow)).items():
        ph = np.array([d[1] for d in f["drift"]])
        if f["coherence_16th"] >= coh and len(ph) and abs(np.exp(2j * np.pi * ph).mean()) >= steady:
            good[tr] = (15.0 / f["bpm"], f["phase"])
    tracks = collections.defaultdict(list)
    for line in json.load(open(aligned)):
        for s in line["syllables"]:
            tr = s.get("track")
            if tr in good and s["py"].endswith("1"):
                T, ph = good[tr]
                fin = s["fin"].split(".")
                coda = [p for p in fin[1:]]
                phones = re.sub(r"\d", "", s["py"]).split(".")
                onset = phones[0] if phones and phones[0] not in VOWELS else ""
                cons = tuple(sorted({p for p in phones if p not in VOWELS}))
                tracks[tr].append((int(round((s["at"] - ph) / T)), s["fin"], fin[0], coda[-1] if coda else "", s["word"], onset, cons))
    for tr in tracks:
        tracks[tr].sort()
    return name, tracks


def windows_of(tracks):
    out = []
    for seq in tracks.values():
        by = collections.defaultdict(list)
        for x in seq:
            by[x[0] // WIN].append(x)
        out += [v for v in by.values() if len(v) >= 4]
    return out


def shuffled(tracks, rng):
    """The same syllables (sound and word together, so a word said twice stays one word) moved to random places in their track."""
    out = {}
    for tr, seq in tracks.items():
        lab = [x[1:] for x in seq]
        idx = rng.permutation(len(lab))
        out[tr] = sorted((seq[i][0],) + lab[j] for i, j in enumerate(idx))
    return out


def main():
    out_path = sys.argv[1]
    shuffles = int(sys.argv[sys.argv.index("--shuffles") + 1]) if "--shuffles" in sys.argv else 100
    rng = np.random.default_rng(1)
    result = {}
    for spec in [a for a in sys.argv[2:] if "=" in a]:
        name, tracks = load(spec)
        m, cv, shapes, gapc, order = measure(windows_of(tracks))
        real = summary(m, cv, order)
        base = [summary(*[x for i, x in enumerate(measure(windows_of(shuffled(tracks, rng)))) if i in (0, 1, 4)]) for _ in range(shuffles)]
        mean = {k: float(np.mean([b[k] for b in base if b[k] is not None])) for k in real if real[k] is not None}
        beat = {k: float(np.mean([(b[k] if b[k] is not None else 0) >= real[k] for b in base])) for k in real if real[k] is not None}
        result[name] = dict(real=real, shuffled=mean, shuffled_as_high=beat, windows=m["windows"], tracks=sorted(tracks),
                            shapes=[[list(k), v] for k, v in shapes.most_common(25)], gaps=sorted(gapc.items()))
        print(f"== {name}: {m['windows']} two-bar windows, {real['stressed_per_window']:.1f} stressed syllables each, tracks {', '.join(sorted(tracks))}")
        for k in ("threads_rime", "threads_vowel", "threads_consonance", "threads_onset", "threads_consonant", "share_in_rime", "share_in_consonance",
                  "share_in_onset", "consonant_members_per_syllable", "consonant_repeats", "vowel_repeats", "evenness_cv", "abab", "aabb", "abba"):
            print(f"   {k:20s} {real[k]:6.3f}   shuffled {mean[k]:6.3f}   shuffles as high {100 * beat[k]:5.1f}%")
        print("   commonest thread shapes (hits, span):", ", ".join(f"{k[0]}/{k[1]}:{v}" for k, v in shapes.most_common(10)))
        print("   gaps between a thread's hits:", ", ".join(f"{g}:{c}" for g, c in sorted(gapc.items()) if g <= 16))
        n, v, r, c = lag_profile(tracks)
        bn = np.zeros_like(n); bv = np.zeros_like(n); br = np.zeros_like(n); bc = np.zeros_like(n)
        for _ in range(max(20, shuffles // 5)):
            a, b, cc, d = lag_profile(shuffled(tracks, rng)); bn += a; bv += b; br += cc; bc += d
        lift = lambda x, bx: [round(float((x[g] / max(n[g], 1)) / max(bx[g] / max(bn[g], 1), 1e-9)), 2) for g in range(1, len(n))]
        result[name]["lag_lift"] = dict(vowel=lift(v, bv), rime=lift(r, br), consonant=lift(c, bc))
        print("   by gap 1..16, against chance:  vowel " + " ".join(f"{x:.2f}" for x in result[name]["lag_lift"]["vowel"]))
        print("                                  rime  " + " ".join(f"{x:.2f}" for x in result[name]["lag_lift"]["rime"]))
        print("                              consonant " + " ".join(f"{x:.2f}" for x in result[name]["lag_lift"]["consonant"]))
        json.dump(result, open(out_path, "w"), indent=1)   # (each rapper saved as it finishes)


if __name__ == "__main__":
    main()
