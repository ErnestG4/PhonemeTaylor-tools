#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Is a rapper's rhyme lift at a distance real? rhymegrid.py's measure (full rhymes between stressed syllables of different words, by how
many sixteenths apart, against the distances around), and how often the same syllables with their rimes shuffled within each track do as
well: the share of shuffles whose lift is at least the real one.

Usage: rhymeperm.py ALIGNED.json FLOW.json [--shuffles 2000] [--coherence 0.14] [--steady 0.85]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rhymegrid import MAXLAG, lag_rates   # noqa: E402

LAGS = (8, 12, 16, 20, 24, 32)


def lifts(tracks):
    R = np.zeros(MAXLAG + 1); P = np.zeros(MAXLAG + 1)
    for sy in tracks:
        r, p = lag_rates(sy)
        R += r; P += p
    out = {}
    for c in LAGS:
        near = np.r_[c - 3:c - 1, c + 2:c + 4]
        a = R[c - 1:c + 2].sum() / max(1, P[c - 1:c + 2].sum())
        o = R[near].sum() / max(1, P[near].sum())
        out[c] = a / max(o, 1e-9)
    return out, int(R[1:].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("aligned"); ap.add_argument("flow")
    ap.add_argument("--shuffles", type=int, default=2000); ap.add_argument("--coherence", type=float, default=0.14)
    ap.add_argument("--steady", type=float, default=0.85)
    a = ap.parse_args()
    good = {}
    for name, f in json.load(open(a.flow)).items():
        ph = np.array([d[1] for d in f["drift"]])
        if f["coherence_16th"] >= a.coherence and len(ph) and abs(np.exp(2j * np.pi * ph).mean()) >= a.steady:
            good[name] = (15.0 / f["bpm"], f["phase"])
    by = {}
    for line in json.load(open(a.aligned)):
        for s in line["syllables"]:
            if s.get("track") in good and s["py"].endswith("1"):
                T, ph = good[s["track"]]
                by.setdefault(s["track"], []).append((int(round((s["at"] - ph) / T)), s["fin"], s["word"]))
    tracks = [sorted(v) for _, v in sorted(by.items())]
    real, pairs = lifts(tracks)
    rng = np.random.default_rng(1)
    beat = {c: 0 for c in LAGS}
    for _ in range(a.shuffles):
        sh = []
        for sy in tracks:
            fins = [x[1] for x in sy]
            rng.shuffle(fins)
            sh.append([(x[0], f, x[2]) for x, f in zip(sy, fins)])
        l, _ = lifts(sh)
        for c in LAGS:
            beat[c] += l[c] >= real[c]
    print(f"tracks {', '.join(sorted(by))}: {sum(len(t) for t in tracks)} stressed syllables, {pairs} full-rhyme pairs")
    for c in LAGS:
        print(f"  {c:2} sixteenths apart: lift x{real[c]:.2f}, shuffled do as well {100 * beat[c] / a.shuffles:5.1f}%")


if __name__ == "__main__":
    main()
