#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A rapper's vocabulary for PhonemeTaylor, from their lyrics, on any English voice's kit.

A kit (scatkit.py) is a voice: which syllables it has and how they sound. Its own followers come from whatever that voice read (ARCTIC's
sentences, an acapella), so they say what that speaker said. A vocabulary is who is talking: which syllables a rapper uses, how often, and
which follows which. This learns one from lyrics and lays it over a kit, so any voice can speak in any rapper's words.

Every lyric word goes through the CMU Pronouncing Dictionary into syllables, and each syllable onto the kit's: the same syllable if the
kit has it, else the nearest by rhyme first (the vowel and what follows), then the onset, so the rhymes survive the mapping. Where a word's
consonants could go either side ("ever": e-ver or ev-er), it takes the split the kit has most of, since kits cut by different labellers
split differently (ARCTIC's Festival labels lean to codas, scatwordalign.py to onsets); ties go to the maximal onset. Then, over the mapped syllables:

  followers   each syllable's six most common next syllables in the lyrics, within a line, as the kit's table (scat_next, weights
              1..127), blended with a little of the voice's own so a rarely seen syllable doesn't always lead to the same next one;
              syllables the lyrics never use keep the voice's followers
  often       how often the rapper says each syllable, log scaled to 0..255 (0: never), which the rhyme search weighs by instead of the
              voice's corpus order

and a report of what didn't fit: the rapper's syllables the voice lacks (recording targets, with example words) and words the dictionary
doesn't know. Whisper transcripts loop sometimes ("wait, wait, wait..."): runs of four or more of the same word keep two.

--sheet OUT.txt writes a recording sheet from the same counts: the rapper's most used syllables, most used first, each as a one-syllable word
that says it (or the word it came from), eight to a bar, so a voice records its syllables whole, the way they're said, before the kit is
cut. --sheet-n: how many (default 384, 48 bars).

KIT is scatkit.py's JSON or the kit's header (scat_kit_en.h).

Usage: scatvocab.py KIT.json CMUDICT OUT.h REPORT.json --name NAME --kit PREFIX LYRICS... [--sheet OUT.txt [--sheet-n N]]
  LYRICS: text files, one line per bar or breath if possible, or scatwords.py's words.json (Whisper; each track's text, split on its
  punctuation). NAME: the vocabulary's name on the screen (up to 7 letters); PREFIX: the kit's C prefix (EN, RAP). The C arrays are
  SCAT_VOCAB_<NAME>_<PREFIX>_NEXT and _OFTEN.
"""
import argparse
import collections
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scatkit import EN_VOWELS, display_name, en_parts, sound_features   # noqa: E402
from scatwordalign import ONSETS, load_dict, norm_word, syllabify   # noqa: E402

NEXT_K = 6
OWN_SHARE = 0.15            # how much of the voice's own followers goes into each row the lyrics fill


def load_kit(path):
    """A kit as scatkit.py's JSON, or straight from its C header (the names from each syllable row's comment, the followers from _NEXT):
    {"syl": [{"name"}], "next": [[[syllable, weight]]]}."""
    if not path.endswith(".h"):
        return json.load(open(path))
    text = open(path).read()
    syl_block = re.search(r"_SYL\[\d+\] = \{(.*?)\n\};", text, re.S).group(1)
    names = re.findall(r"\},\s*// ([a-z.]+),", syl_block)
    next_block = re.search(r"_NEXT\[\d+\]\[SCAT_NEXT_K\] = \{(.*?)\n\};", text, re.S).group(1)
    rows = [[[int(i), int(w)] for i, w in re.findall(r"\{(\d+), (\d+)\}", line)] for line in next_block.strip().split("\n")]
    assert len(names) == len(rows), (len(names), len(rows))
    return {"syl": [{"name": n} for n in names], "next": rows}


def lyric_lines(paths):
    """Lines of lyrics; a run of four or more identical lines (Whisper looping on "breathing, breathing, ...", split at its commas) keeps two."""
    def raw():
        for p in paths:
            if p.endswith(".json"):
                d = json.load(open(p))
                for track in sorted(d):
                    text = d[track]["text"] if isinstance(d[track], dict) else str(d[track])
                    yield from re.split(r"[.,;:!?\n]+", text)
                    yield None                  # (a track's end: runs don't carry over)
            else:
                yield from open(p, encoding="utf-8", errors="replace")
                yield None
    key = lambda line: " ".join(re.findall(r"[a-z']+", line.lower()))
    run = []
    for line in raw():
        if line is not None and run and key(line) == key(run[0]):
            run.append(line)
            continue
        yield from run if len(run) < 4 else run[:2]
        run = [line] if line is not None else []
    yield from run if len(run) < 4 else run[:2]


def unloop(words):
    out = []
    for w, run in ((w, len(list(g))) for w, g in __import__("itertools").groupby(words)):
        out += [w] * (run if run < 4 else 2)
    return out


def base_of(onset, nucleus, coda, stress, kit_has_ax):
    v = "ax" if nucleus == "ah" and stress == 0 and kit_has_ax else nucleus
    return ".".join(onset + [v] + coda)


def plain(base):
    return base.replace("ax", "ah")


def splits(phones):
    """Every legal syllabification of a word, maximal onsets first: [[(onset, nucleus, coda, stress)]]."""
    first = syllabify(phones)
    if len(first) < 2:
        return [first] if first else []
    bare = [re.sub(r"\d", "", p) for p in phones]
    nuc = [i for i, p in enumerate(bare) if p in EN_VOWELS]
    stress = [int(re.sub(r"\D", "", phones[v]) or 0) for v in nuc]
    choices = []
    for j in range(len(nuc) - 1):
        between = bare[nuc[j] + 1:nuc[j + 1]]
        choices.append([k for k in range(len(between) + 1) if k == len(between) or ".".join(between[k:]) in ONSETS])
    out = [[]]
    for c in choices:
        out = [o + [k] for o in out for k in c][:64]
    result = []
    for ks in out:
        syl, start = [], 0
        for j, v in enumerate(nuc):
            end = len(bare) if j == len(nuc) - 1 else nuc[j] + 1 + ks[j]
            syl.append((bare[start:v], bare[v], bare[v + 1:end], stress[j]))
            start = end
        result.append(syl)
    return result


class Mapper:
    """Lyric syllable (phones joined by dots) -> the kit's nearest syllable, and how near: 3 the same, 2 the same rhyme and the onset's
    first sound, 1 the same rhyme, 0 nearer by vowel or less."""

    def __init__(self, kit_names):
        self.names = kit_names
        self.exact = {}
        for i, n in enumerate(kit_names):
            self.exact.setdefault(n, i)
            self.exact.setdefault(plain(n), i)
        self.feat = [self.features(n) for n in kit_names]
        self.cache = {}

    @staticmethod
    def features(base):
        onset, nucleus, coda = en_parts(base)
        family, onset_id, hiss, rime = sound_features(base, "en")
        return dict(onset=".".join(onset), first=onset[0] if onset else "", vowel=family >> 3, family=family, rime=rime,
                    coda=".".join(coda), hiss=hiss)

    def map(self, base):
        if base in self.cache:
            return self.cache[base]
        if base in self.exact or plain(base) in self.exact:
            r = (self.exact.get(base, self.exact.get(plain(base))), 3)
        else:
            f = self.features(base)
            best, best_score = 0, -1
            for i, g in enumerate(self.feat):
                score = ((8 if g["rime"] == f["rime"] else 4 if g["family"] == f["family"] else 2 if g["vowel"] == f["vowel"] else 0)
                         + (3 if g["onset"] == f["onset"] else 1 if g["first"] == f["first"] else 0) + (g["hiss"] == f["hiss"]) * 0.5)
                if score > best_score:          # (ties: the kit is in corpus order, so the commoner syllable)
                    best, best_score = i, score
            g = self.feat[best]
            r = (best, 2 if g["rime"] == f["rime"] and g["first"] == f["first"] else 1 if g["rime"] == f["rime"] else 0)
        self.cache[base] = r
        return r


def write_sheet(path, said, said_in, cmu, n, name, lines):
    top = said.most_common(n)
    total = sum(said.values())
    cover = sum(k for _, k in top)
    items = []
    for base, _ in top:
        whole = [w for w, _ in said_in[base].most_common() if len(syllabify(cmu[w])) == 1 and (len(w) > 1 or w in "ai")]   # a one-syllable word of the lyrics' own (not a letter)
        items.append(whole[0] if whole else f"{display_name(base, 'en')}({said_in[base].most_common(1)[0][0]})")
    head = [f"# Whole syllables, the way rap says them: the {n} used most by {name} ({100 * cover / total:.0f}% of every syllable in {lines} lines",
            "# of lyrics), most used first, each as a one-syllable word that says it, or spelled out with a word it comes from:",
            "# ver(never) is the ver of never. Eight to a bar on eighth notes, plain and clear, as in 1_syllables."]
    out = head + [" ".join(items[i:i + 8]) for i in range(0, len(items), 8)]
    open(path, "w").write("\n".join(out) + "\n")
    print(f"  sheet: {len(items)} syllables in {len(out) - len(head)} bars, {100 * cover / total:.0f}% of the lyrics' syllables -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kit"); ap.add_argument("cmudict"); ap.add_argument("header"); ap.add_argument("report")
    ap.add_argument("lyrics", nargs="+")
    ap.add_argument("--name", required=True); ap.add_argument("--kit-prefix", "--kit", dest="prefix", required=True)
    ap.add_argument("--dump", help="also write the lyrics as the kit's syllable numbers, a line per line (for measuring)")
    ap.add_argument("--sheet"); ap.add_argument("--sheet-n", type=int, default=384)
    a = ap.parse_args()
    kit = load_kit(a.kit)
    names = [s["name"] for s in kit["syl"]]
    n = len(names)
    has_ax = any(re.search(r"(^|\.)ax(\.|$)", s) for s in names)
    cmu = load_dict(a.cmudict)
    m = Mapper(names)

    uni = collections.Counter()
    big = collections.defaultdict(collections.Counter)
    quality = collections.Counter()
    missing = collections.defaultdict(collections.Counter)    # lyric syllable the kit lacks -> words it came from
    unknown = collections.Counter()
    lines = words_n = 0
    best_split = {}
    dump = []
    said = collections.Counter()                # every lyric syllable as said (phones, ax as ah), for the sheet
    said_in = collections.defaultdict(collections.Counter)
    for line in lyric_lines(a.lyrics):
        ws = unloop([norm_word(w) for w in re.findall(r"[A-Za-z'’]+", line)])
        ws = [w for w in ws if w]
        if not ws:
            continue
        lines += 1
        prev = None
        dump.append([])
        for w in ws:
            words_n += 1
            if w not in cmu:
                unknown[w] += 1
                prev = None                     # (a gap: don't join across a word we can't hear)
                continue
            for onset, nucleus, coda, stress in syllabify(cmu[w]):   # (the sheet: split as scatforce.py will cut the new voice)
                said[".".join(onset + [nucleus] + coda)] += 1
                said_in[".".join(onset + [nucleus] + coda)][w] += 1
            if w not in best_split:
                options = splits(cmu[w])
                scored = [(sum(m.map(base_of(*x, has_ax))[1] for x in o), -i, o) for i, o in enumerate(options)]
                best_split[w] = max(scored)[2] if scored else []
            for onset, nucleus, coda, stress in best_split[w]:
                base = base_of(onset, nucleus, coda, stress, has_ax)
                s, q = m.map(base)
                quality[q] += 1
                if q < 3:
                    missing[plain(base)][w] += 1
                uni[s] += 1
                dump[-1].append(s)
                if prev is not None:
                    big[prev][s] += 1
                prev = s
    total = sum(quality.values())
    if not total:
        sys.exit("no syllables: are the lyrics English, and the dictionary CMUdict?")

    own = kit["next"]
    rows = []
    for s in range(n):
        c = big.get(s)
        if not c:
            rows.append([(i, w) for i, w in own[s]][:NEXT_K])
            continue
        score = collections.Counter()
        top = max(c.values())
        for t, k in c.items():
            score[t] += k / top
        otop = max((w for _, w in own[s]), default=1)
        for t, w in own[s]:
            score[t] += OWN_SHARE * w / otop
        best = score.most_common(NEXT_K)
        hi = best[0][1]
        row = [(t, max(1, int(round(127 * v / hi)))) for t, v in best]
        for t, w in own[s]:                     # short rows: fill from the voice, weakly
            if len(row) >= NEXT_K:
                break
            if all(t != r[0] for r in row):
                row.append((t, 1))
        rows.append(row)
    cmax = max(uni.values())
    often = [0 if not uni[s] else 1 + int(round(254 * math.log1p(uni[s]) / math.log1p(cmax))) for s in range(n)]

    name = a.name.upper()[:7]
    P = f"SCAT_VOCAB_{re.sub(r'[^A-Z0-9]', '_', name)}_{a.prefix.upper()}"
    used = sum(1 for s in range(n) if uni[s])
    head = ["// SPDX-License-Identifier: AGPL-3.0-or-later",
            f"// Generated by tools/scatvocab.py: {name}'s vocabulary on the {a.prefix.upper()} kit, from {lines} lines, {words_n} words, "
            f"{total} syllables",
            f"// ({100 * quality[3] / total:.1f}% the kit's own syllable, {100 * quality[2] / total:.1f}% the same rhyme and onset, "
            f"{100 * quality[1] / total:.1f}% the same rhyme, {100 * quality[0] / total:.1f}% nearer by vowel). {used} of the kit's {n} syllables used.",
            f"// Lyrics are their writer's: whether a vocabulary learned from them is shared is the writer's call.",
            f"static const scat_next {P}_NEXT[{n}][SCAT_NEXT_K] = {{"]
    for s, row in enumerate(rows):
        head.append("    {" + ", ".join(f"{{{i}, {w}}}" for i, w in row) + "},")
    head += ["};", f"static const uint8_t {P}_OFTEN[{n}] = {{"]
    for i in range(0, n, 24):
        head.append("    " + ",".join(str(v) for v in often[i:i + 24]) + ",")
    head += ["};", ""]
    open(a.header, "w").write("\n".join(head))

    gaps = sorted(missing.items(), key=lambda kv: -sum(kv[1].values()))
    rep = dict(name=name, kit=a.kit, lines=lines, words=words_n, syllables=total,
               exact=round(quality[3] / total, 4), same_rhyme_and_onset=round(quality[2] / total, 4), same_rhyme=round(quality[1] / total, 4),
               nearer=round(quality[0] / total, 4), kit_syllables_used=used, kit_syllables=n,
               top=[dict(syl=names[s], count=k) for s, k in uni.most_common(60)],
               missing=[dict(syl=b, count=sum(c.values()), words=[w for w, _ in c.most_common(6)],
                             mapped_to=names[m.map(b)[0]]) for b, c in gaps[:200]],
               unknown_words=[dict(word=w, count=k) for w, k in unknown.most_common(200)])
    json.dump(rep, open(a.report, "w"), indent=1)
    if a.sheet:
        write_sheet(a.sheet, said, said_in, cmu, a.sheet_n, a.name, lines)
    if a.dump:
        open(a.dump, "w").write("\n".join(" ".join(map(str, d)) for d in dump) + "\n")
    print(f"{name} on {a.prefix.upper()}: {lines} lines, {words_n} words ({sum(unknown.values())} not in the dictionary), {total} syllables")
    print(f"  {100 * quality[3] / total:.1f}% the kit's own syllable, {100 * quality[2] / total:.1f}% same rhyme and onset, "
          f"{100 * quality[1] / total:.1f}% same rhyme, {100 * quality[0] / total:.1f}% nearer by vowel; {used} of {n} kit syllables used")
    print("  most missed:", ", ".join(f"{b} ({sum(c.values())}: {'/'.join(w for w, _ in c.most_common(2))})" for b, c in gaps[:12]))


if __name__ == "__main__":
    main()
