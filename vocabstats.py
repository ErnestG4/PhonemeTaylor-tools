#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Does a vocabulary make PhonemeTaylor talk like its rapper? Over 300 seeds of rap flow: the share of neighbouring syllable pairs (within a
# half bar) that the rapper's lyrics also have, how much the syllables used overlap the rapper's (histogram intersection), and full
# line-end rhymes. Usage: vocabstats.py HOST LANG "NAME:VOCAB:SEQFILE" ...  (vocab 0: the voice's own words)
import collections, os, re, subprocess, sys
host, lang = sys.argv[1], sys.argv[2]
rappers = [a.split(":") for a in sys.argv[3:]]
ref = {}
for name, v, seq in rappers:
    lyr = [list(map(int, l.split())) for l in open(seq)]
    ref[name] = ({(a, b) for l in lyr for a, b in zip(l, l[1:])}, collections.Counter(s for l in lyr for s in l))
for poetry in (0, 14, 20):
    for vname, v in [("own", "0")] + [(n, v) for n, v, _ in rappers]:
        pairs = []; used = collections.Counter(); rh = rp = 0
        for seed in range(1, 301):
            out = subprocess.run([host, "phrase", lang, str(seed), str(poetry), "3", "8", "1"], capture_output=True, text=True,
                                 env=dict(os.environ, PT_VOCAB=v, PT_INDEX="1")).stdout
            halves = [re.findall(r" (\d+)\((\d+)\.(\d+)\.(\d+)/(\d+)s?\)", h) for line in out.strip().split("\n") for h in line.split("|")]
            for h in halves:
                ids = [int(x[0]) for x in h]; used.update(ids); pairs += list(zip(ids, ids[1:]))
            ends = [h[-1] if h else None for h in halves]
            for a, b in ((0, 1), (2, 3), (0, 2), (1, 3)):
                if ends[a] and ends[b]: rp += 1; rh += ends[a][3] == ends[b][3]
        u = sum(used.values())
        cells = []
        for name, (pp, uni) in ref.items():
            tot = sum(uni.values())
            hit = 100 * sum(p in pp for p in pairs) / len(pairs)
            inter = 100 * sum(min(used[s] / u, uni[s] / tot) for s in used)
            cells.append(f"{name} pairs {hit:4.1f}% overlap {inter:4.1f}%")
        print(f"lang {lang} poetry {poetry:2} words {vname:6}: " + "   ".join(cells) + f"   full rhyme {100*rh/rp:3.0f}%", flush=True)
