#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""English syllables for the Autoscats, from a CMU ARCTIC voice's own labels: Festival's utterances give words, syllables with stress,
and phones with their end times. Writes the same aligned format as scatalign.py, so scatkit.py builds an English kit the same way.

A syllable's name is its phones, onset then nucleus and coda, with a stress digit: "d.uw1". Stressed syllables are tone 1 and unstressed
ones tone 2, so the kit's contours become this speaker's stressed and unstressed pitch shapes.

Usage: scatarctic.py VOICE_DIR OUT.json      (VOICE_DIR holds festival/utts and wav)
"""
import glob
import json
import os
import re
import sys

VOWELS = {"aa", "ae", "ah", "ao", "aw", "ax", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw"}


def parse_utt(path):
    with open(path, encoding="latin-1") as f:
        lines = f.read().splitlines()
    items = {}
    i = lines.index("Stream_Items") + 1
    while lines[i] != "End_of_Stream_Items":
        head, _, rest = lines[i].partition(" id ")
        feats = {}
        for part in ("id " + rest).split(" ; "):
            k, _, v = part.strip().partition(" ")
            feats[k] = v.strip().rstrip(";").strip().strip('"')
        items[int(head)] = feats
        i += 1
    rel = {}
    name = None
    for l in lines[i:]:
        if l.startswith("Relation "):
            name = l.split()[1]
            rel[name] = {}
        elif l == "End_of_Relation":
            name = None
        elif name:
            p = l.split()
            if len(p) == 6:
                rel[name][int(p[0])] = tuple(int(x) for x in p[1:])   # item, up, down, next, prev
    return items, rel


def syllables(path):
    items, rel = parse_utt(path)
    ss = rel["SylStructure"]
    seg_rel = rel["Segment"]
    # A segment's start is the previous segment's end.
    starts = {}
    for node, (item, up, down, nxt, prev) in seg_rel.items():
        starts[item] = float(items[seg_rel[prev][0]]["end"]) if prev else 0.0
    words = [n for n, v in ss.items() if v[1] == 0 and items[v[0]].get("name") not in (None, "syl")]
    # Keep word order: follow next from the first word.
    first = [n for n in words if ss[n][4] == 0]
    out = []
    n = first[0] if first else None
    while n:
        syl = ss[n][2]
        while syl:
            stress = int(items[ss[syl][0]].get("stress", "0"))
            seg = ss[syl][2]
            phones = []
            while seg:
                it = items[ss[seg][0]]
                phones.append((it["name"], starts[ss[seg][0]], float(it["end"])))
                seg = ss[seg][3]
            if phones:
                out.append((phones, stress))
            syl = ss[syl][3]
        n = ss[n][3]
    return out


def main():
    voice, dest = sys.argv[1], sys.argv[2]
    result = []
    for utt in sorted(glob.glob(os.path.join(voice, "festival", "utts", "*.utt"))):
        fid = os.path.basename(utt)[:-4]
        wav = os.path.join(voice, "wav", fid + ".wav")
        if not os.path.exists(wav):
            continue
        try:
            sy = syllables(utt)
        except (ValueError, KeyError, IndexError) as e:
            print("skipped", fid, e)
            continue
        rec = []
        for phones, stress in sy:
            names = [p[0] for p in phones]
            nuc = next((i for i, p in enumerate(names) if p in VOWELS), None)
            if nuc is None:
                continue
            key = ".".join(names) + ("1" if stress else "2")
            rec.append(dict(py=key, ini=".".join(names[:nuc]), fin=".".join(names[nuc:]), t0=phones[0][1], t1=phones[nuc][1], t2=phones[-1][2]))
        result.append(dict(name=fid, han="", path=os.path.abspath(wav), syllables=rec))
    with open(dest, "w") as f:
        json.dump(result, f)
    n = sum(len(r["syllables"]) for r in result)
    kinds = len({re.sub(r"[12]$", "", s["py"]) for r in result for s in r["syllables"]})
    print(f"{len(result)} utterances, {n} syllables, {kinds} distinct")


if __name__ == "__main__":
    main()
