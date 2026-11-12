#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""How a rapper rhymes, from transcribed words (scatwords.py) and the CMU Pronouncing Dictionary: line ends, how far back the vowels keep
matching (multisyllable rhymes), and rhymes inside lines, each against chance. The same measures on PhonemeTaylor's own phrases (scat_host
phrase), to see which POETRY setting comes closest.

Lines are words between breaths of 250 ms or more. A full rhyme is the same vowel and everything after it in the last syllable (stress
ignored) between different words (saying a word again is repetition, not rhyme), a vowel match is the same vowel. Runs of four or
more identical words are cut to one, since that's where Whisper tends to loop. Chance is the same test on line ends paired at random from far apart.

Usage: rhymewords.py WORDS.json CMUDICT OUT.json [--host scat_host]
"""
import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scatwordalign import load_dict, norm_word, syllabify  # noqa: E402


def line_syllables(line, cmu):
    """[(vowel, rime)] for a line's syllables; None for a word the dictionary doesn't know."""
    out = []
    for w in line:
        key = norm_word(w)
        if key not in cmu:
            out.append(None)
            continue
        for onset, nucleus, coda, stress in syllabify(cmu[key]):
            out.append((nucleus, ".".join([nucleus] + coda), key, stress))
    return out


def measures(lines):
    """lines: [[(vowel, rime) or None]]. Line ends against the previous line's, and against random far-apart lines."""
    def back(a, b):
        n = 0
        while n < min(len(a), len(b)) and a[-1 - n] and b[-1 - n] and a[-1 - n][0] == b[-1 - n][0]:
            n += 1
        return n
    def full(a, b):
        return bool(a and b and a[-1] and b[-1] and a[-1][1] == b[-1][1] and a[-1][2] != b[-1][2])
    ok = [l for l in lines if len(l) >= 3 and l[-1]]
    pairs = [(ok[i - 1], ok[i]) for i in range(1, len(ok))]
    rng = np.random.default_rng(1)
    rand = []
    for _ in range(6 * len(ok)):
        i, j = rng.integers(0, len(ok), 2)
        if abs(int(i) - int(j)) > 4:
            rand.append((ok[i], ok[j]))
    def rates(ps):
        b = np.array([back(x, y) for x, y in ps]) if ps else np.zeros(1)
        return dict(full=round(float(np.mean([full(x, y) for x, y in ps])) if ps else 0, 3), vowel=round(float((b >= 1).mean()), 3),
                    two=round(float((b >= 2).mean()), 3), three=round(float((b >= 3).mean()), 3))
    # Rhymes inside a line: how many of its syllables share a full rime with another syllable of the same line.
    inside = []
    for l in ok:
        r = [(s[1], s[2]) for s in l if s]
        if len(r) >= 4:
            inside.append(sum(1 for x in r if any(y[0] == x[0] and y[1] != x[1] for y in r)) / len(r))
    return dict(lines=len(ok), next_line=rates(pairs), chance=rates(rand), inside_line=round(float(np.mean(inside)) if inside else 0, 3),
                syllables_per_line=round(float(np.mean([len(l) for l in ok])), 2) if ok else 0)


def density(seq, n=16, seed=1):
    """seq: [(vowel, rime, word) or None]. For each syllable: does a different word in the last n syllables share its full rime, and does
    the vowel pair ending here repeat there (a two-syllable assonance)? Against the same syllables shuffled."""
    def rates(q):
        full = pair = tot = 0
        for i, x in enumerate(q):
            if not x:
                continue
            tot += 1
            win = range(max(0, i - n), i)
            if any(q[j] and q[j][1] == x[1] and q[j][2] != x[2] for j in win):
                full += 1
            if i and q[i - 1] and any(j and q[j] and q[j - 1] and q[j][0] == x[0] and q[j - 1][0] == q[i - 1][0] and q[j][2] != x[2] for j in win):
                pair += 1
        return full / max(1, tot), pair / max(1, tot)
    f, p = rates(seq)
    sh = [x for x in seq if x]
    np.random.default_rng(seed).shuffle(sh)
    fs, ps = rates(sh)
    return dict(full=round(f, 3), pair=round(p, 3), full_chance=round(fs, 3), pair_chance=round(ps, 3))


def show_density(name, d):
    print(f"{name:26s} rhyme density: {100*d['full']:4.1f}% of syllables have a full rhyme in the last 16 (shuffled {100*d['full_chance']:4.1f}%), "
          f"{100*d['pair']:4.1f}% end a repeated vowel pair ({100*d['pair_chance']:4.1f}%)")


def show(name, m):
    n, c = m["next_line"], m["chance"]
    print(f"{name:26s} {m['lines']:4d} lines of {m['syllables_per_line']:5.1f}: line ends full rhyme {100*n['full']:3.0f}% (chance {100*c['full']:2.0f}%), "
          f"same vowel {100*n['vowel']:3.0f}% ({100*c['vowel']:2.0f}%), 2 back {100*n['two']:3.0f}% ({100*c['two']:2.0f}%), "
          f"3 back {100*n['three']:3.0f}% ({100*c['three']:2.0f}%); inside lines {100*m['inside_line']:3.0f}% of syllables rhyme")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("words"); ap.add_argument("cmudict"); ap.add_argument("out")
    ap.add_argument("--host")
    a = ap.parse_args()
    cmu = load_dict(a.cmudict)
    words = json.load(open(a.words))
    result = {}
    every = []
    for name, t in sorted(words.items()):
        lines, cur, last = [], [], None
        kept = []
        for w in t["words"]:
            if len(kept) >= 3 and all(norm_word(k["w"]) == norm_word(w["w"]) for k in kept[-3:]):
                continue
            kept.append(w)
        for w in kept:
            if w["t0"] is None:
                continue
            if cur and last is not None and w["t0"] - last >= 0.25:
                lines.append(cur); cur = []
            cur.append(w["w"])
            last = w["t1"] if w["t1"] is not None else w["t0"]
        if cur:
            lines.append(cur)
        ls = [line_syllables(l, cmu) for l in lines]
        every += ls
        result[name] = measures(ls)
        result[name]["density"] = density([x for l in ls for x in l])
        show_density(name, result[name]["density"])
        result[name]["density_stressed"] = density([x for l in ls for x in l if x and x[3] > 0], n=8)
        show_density("  stressed only (last 8)", result[name]["density_stressed"])
    result["all"] = measures(every)
    result["all"]["density"] = density([x for l in every for x in l])
    show_density("all acapellas", result["all"]["density"])
    result["all"]["density_stressed"] = density([x for l in every for x in l if x and x[3] > 0], n=8)
    show_density("  stressed only (last 8)", result["all"]["density_stressed"])
    if a.host:
        # PhonemeTaylor's phrases: lines are its half bars; its labels give vowel group and rime directly.
        for flow in (0, 1):
            for poetry in (0, 7, 10, 14, 20):
                ls = []
                stream = []
                for seed in range(1, 301):
                    out = subprocess.run([a.host, "phrase", "1", str(seed), str(poetry), "3", "8", str(flow)], capture_output=True, text=True).stdout
                    for h in [h for line in out.strip().split("\n") for h in line.split("|")]:
                        sy = re.findall(r" (\S+?)\((\d+)\.(\d+)\.(\d+)/(\d+)s?\)", h)
                        if sy:
                            ls.append([(g, r, n) for n, g, _, r, _ in sy])
                            stream += ls[-1]
                key = f"phonemetaylor_en_poetry{poetry}_{'rap' if flow else 'scat'}"
                result[key] = measures(ls)
                result[key]["density"] = density(stream)
                show_density(f"PT en POETRY {poetry} {'rap' if flow else 'scat'}", result[key]["density"])
    json.dump(result, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
