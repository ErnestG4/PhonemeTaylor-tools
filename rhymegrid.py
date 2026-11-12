#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where on the beat a rapper rhymes, without knowing where the bar starts: for every pair of stressed syllables from different words, how
often they are a full rhyme, by how many sixteenths apart they are. Rhymes that come back bar to bar show up as a peak at 16 (and 32),
half-bar rhymes at 8, against the rate at other distances. Uses scatwordalign.py's syllables (their "at" times), flowlearn.py's tempo and grid,
and only the tracks whose grid holds. The same measure on PhonemeTaylor's phrases (scat_host steps and phrase), for comparison.

Usage: rhymegrid.py ALIGNED.json FLOW.json OUT.json [--host scat_host] [--coherence 0.14] [--steady 0.85]
"""
import argparse
import json
import re
import subprocess

import numpy as np

MAXLAG = 40


def lag_rates(sylls):
    """sylls: [(step, rime, word)] in order. Rhyme rate by lag in sixteenths, and how many pairs each lag had."""
    rhyme = np.zeros(MAXLAG + 1)
    pairs = np.zeros(MAXLAG + 1)
    for i in range(len(sylls)):
        for j in range(i + 1, len(sylls)):
            lag = sylls[j][0] - sylls[i][0]
            if lag > MAXLAG:
                break
            if lag <= 0 or sylls[j][2] == sylls[i][2]:
                continue
            pairs[lag] += 1
            rhyme[lag] += sylls[j][1] == sylls[i][1]
    return rhyme, pairs


def summary(rhyme, pairs):
    rate = rhyme / np.maximum(pairs, 1)
    base = rhyme[1:].sum() / max(1, pairs[1:].sum())
    near = lambda c: np.r_[c - 3:c - 1, c + 2:c + 4]   # lags around c, not touching it
    def lift(c):
        r = rhyme[c - 1:c + 2].sum() / max(1, pairs[c - 1:c + 2].sum())    # c and its neighbours (a sixteenth's slack)
        o = rhyme[near(c)].sum() / max(1, pairs[near(c)].sum())
        return round(float(r / max(o, 1e-9)), 2)
    return dict(base=round(float(base), 4), rate=[round(float(x), 4) for x in rate], pairs=pairs.astype(int).tolist(),
                lift_8=lift(8), lift_16=lift(16), lift_24=lift(24), lift_32=lift(32), lift_12=lift(12), lift_20=lift(20))


def show(name, s):
    print(f"{name:30s} base {100*s['base']:4.1f}%   rhyme rate near a lag, against the lags around it: 8 x{s['lift_8']:.2f}  12 x{s['lift_12']:.2f}  "
          f"16 x{s['lift_16']:.2f}  20 x{s['lift_20']:.2f}  24 x{s['lift_24']:.2f}  32 x{s['lift_32']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("aligned"); ap.add_argument("flow"); ap.add_argument("out")
    ap.add_argument("--host"); ap.add_argument("--coherence", type=float, default=0.14); ap.add_argument("--steady", type=float, default=0.85)
    a = ap.parse_args()
    flow = json.load(open(a.flow))
    good = {}
    for name, f in flow.items():
        ph = np.array([d[1] for d in f["drift"]])
        if f["coherence_16th"] >= a.coherence and len(ph) and abs(np.exp(2j * np.pi * ph).mean()) >= a.steady:
            good[name] = (15.0 / f["bpm"], f["phase"])
    by_track = {}
    for line in json.load(open(a.aligned)):
        for s in line["syllables"]:
            if s.get("track") in good and s["py"].endswith("1"):
                T, ph = good[s["track"]]
                by_track.setdefault(s["track"], []).append((int(round((s["at"] - ph) / T)), s["fin"], s["word"]))       # the same word again is repetition, not rhyme
    R = np.zeros(MAXLAG + 1); P = np.zeros(MAXLAG + 1)
    out = {}
    for name in sorted(by_track):
        sy = sorted(by_track[name])
        r, p = lag_rates(sy)
        R += r; P += p
        out[name] = summary(r, p)
        show(f"{name} ({len(sy)} stressed)", out[name])
    out["all"] = summary(R, P)
    show("all grid tracks", out["all"])
    if a.host:
        for flow_kind in (1, 0):
            for poetry in (0, 14, 20):
                R = np.zeros(MAXLAG + 1); P = np.zeros(MAXLAG + 1)
                stream, offset = [], 0
                for seed in range(1, 401):
                    steps = [int(x) for x in subprocess.run([a.host, "steps", "1", str(seed), str(poetry), str(flow_kind)], capture_output=True, text=True).stdout.split()]
                    txt = subprocess.run([a.host, "phrase", "1", str(seed), str(poetry), "3", "8", str(flow_kind)], capture_output=True, text=True).stdout
                    sy = re.findall(r" (\S+?)\((\d+)\.(\d+)\.(\d+)/(\d+)s?\)", txt)
                    for st, (n, g, fam, rime, on) in zip(steps, sy):
                        stream.append((offset + st, rime, f"{seed}:{st}"))
                    offset += 32
                r, p = lag_rates(stream)
                key = f"phonemetaylor_en_{'rap' if flow_kind else 'scat'}_poetry{poetry}"
                out[key] = summary(r, p)
                show(f"PT {'rap' if flow_kind else 'scat'} flow, POETRY {poetry}", out[key])
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
