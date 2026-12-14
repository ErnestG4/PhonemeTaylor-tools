#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stacking: how often a rapper's stressed syllable full-rhymes with the stressed syllable just before it (a different word, within a
second), the "droid noise void boys" habit, against the same syllables with their rimes shuffled within each track; and how long such runs
of one rime go. From scatforce.py's aligned syllables.

Usage: rhymestack.py NAME=ALIGNED.json [NAME=ALIGNED.json ...] [--shuffles 200]
"""
import collections
import json
import sys

import numpy as np


def rate(seq):
    """seq: [(at, rime, word)] stressed, in order. Share of neighbours (< 1 s, different words) with the same rime; run lengths."""
    hits = n = 0
    runs = collections.Counter()
    run = 1
    for (t0, r0, w0), (t1, r1, w1) in zip(seq, seq[1:]):
        if t1 - t0 > 1.0 or w0 == w1:
            runs[run] += 1; run = 1
            continue
        n += 1
        if r0 == r1:
            hits += 1; run += 1
        else:
            runs[run] += 1; run = 1
    runs[run] += 1
    return hits, n, runs


def main():
    shuffles = int(sys.argv[sys.argv.index("--shuffles") + 1]) if "--shuffles" in sys.argv else 200
    rng = np.random.default_rng(1)
    for arg in [a for a in sys.argv[1:] if "=" in a]:
        name, path = arg.split("=", 1)
        tracks = collections.defaultdict(list)
        for line in json.load(open(path)):
            for s in line["syllables"]:
                if s["py"].endswith("1"):
                    tracks[s.get("track", line["name"])].append((s["at"], s["fin"], s["word"]))
        H = N = 0; runs = collections.Counter(); seqs = []
        for t, seq in tracks.items():
            seq.sort()
            seqs.append(seq)
            h, n, r = rate(seq); H += h; N += n; runs += r
        base = []
        for _ in range(shuffles):
            hh = nn = 0
            for seq in seqs:
                rimes = [x[1] for x in seq]; rng.shuffle(rimes)
                h, n, _ = rate([(a, r, w) for (a, _, w), r in zip(seq, rimes)]); hh += h; nn += n
            base.append(hh / max(nn, 1))
        long = sum(v for k, v in runs.items() if k >= 3)
        print(f"{name}: neighbours on one rime {100 * H / N:.1f}% (shuffled {100 * np.mean(base):.1f}%, x{H / N / np.mean(base):.2f}); "
              f"runs of 3 or more on one rime: {long} in {N} neighbour pairs ({1000 * long / N:.1f} per 1000)")


if __name__ == "__main__":
    main()
