#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Euclidean rhyme threads fitted to a rapper: from rhymethreads.py's lifts (how much more often than chance a rime, or a vowel, comes back
a given number of sixteenths later, 1 to 16), the Euclidean patterns E(k, n) (k hits spread as evenly as can be over n sixteenths; n 8, 16
or 32) whose gaps between hits land where the lifts are highest. A pattern's score adds up, over every pair of its hits within 16
sixteenths (each to the next and to the one after), how far that gap's lift is above BAR (1.5: a rhyme forced on a syllable has to be well
above chance to be worth it), per bar. So a busy pattern scores only where its gaps really are favoured. The best, and the best second
thread with a different density. For PhonemeTaylor's styles (scat_style's threads).

Usage: threadfit.py RHYMETHREADS.json [NAME ...]
"""
import json
import sys

import numpy as np


def euclid(k, n):
    return [i for i in range(n) if (i * k) % n < k]


BAR = 1.5


def gaps(hits, n):
    """Every pair's gap (each hit to the next and the one after, round the cycle), with repeats."""
    g = []
    for a in range(len(hits)):
        for step in (1, 2):
            if step >= len(hits) and not (step == 1 and len(hits) == 1):
                continue
            b = (a + step) % len(hits)
            d = (hits[b] - hits[a]) % n or n
            if d <= 16:
                g.append(d)
    return g


def score(lift, g, n):
    return sum(lift[d - 1] - BAR for d in g) * 16 / n


def main():
    data = json.load(open(sys.argv[1]))
    names = sys.argv[2:] or list(data)
    for name in names:
        rime = data[name]["lag_lift"]["rime"]
        vowel = data[name]["lag_lift"]["vowel"]
        cands = []
        for n in (8, 16, 32):
            for k in range(1, 7):
                if k >= n:
                    continue
                h = euclid(k, n)
                g = gaps(h, n)
                for kind, lift in (("rime", rime), ("vowel", vowel)):
                    cands.append((score(lift, g, n), kind, k, n, sorted(set(g))))
        cands.sort(reverse=True)
        best = cands[0]
        dens = best[2] * 16 / best[3]
        second = max((c for c in cands if abs(c[2] * 16 / c[3] - dens) > 0.01), key=lambda c: c[0])
        print(f"{name}: thread 1 {best[1]} E({best[2]},{best[3]}) gaps {best[4]} score {best[0]:.2f};"
              f" thread 2 {second[1]} E({second[2]},{second[3]}) gaps {second[4]} score {second[0]:.2f}")
        print("    top five:", "; ".join(f"{c[1]} E({c[2]},{c[3]}) {c[0]:.2f}" for c in cands[:5]))


if __name__ == "__main__":
    main()
