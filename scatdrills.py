#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sheets for recording a voice for PhonemeTaylor: every consonant before every vowel, every closing consonant, the common clusters, and
rhyme families of real words, laid out a bar to a line (eight syllables on eighth notes) to chant over a click; plus a phonetically balanced
reading list (CMU ARCTIC's prompts, which keep CMU's notice).

Usage: scatdrills.py OUT_DIR CMUDICT ARCTIC_TXT_DONE_DATA
"""
import collections
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scatwordalign import load_dict, syllabify  # noqa: E402

# How to spell each sound so it reads at a glance (for drills, not dictionaries).
VOWEL_SPELL = [("aa", "ah"), ("iy", "ee"), ("uw", "oo"), ("ey", "ay"), ("ay", "eye"), ("ow", "oh"), ("ae", "a"), ("eh", "eh"),
               ("ih", "ih"), ("ah", "uh"), ("ao", "aw"), ("aw", "ow"), ("oy", "oy"), ("uh", "uu"), ("er", "er")]
ONSET_SPELL = [("b", "b"), ("d", "d"), ("g", "g"), ("p", "p"), ("t", "t"), ("k", "k"), ("m", "m"), ("n", "n"), ("l", "l"), ("r", "r"),
               ("w", "w"), ("y", "y"), ("f", "f"), ("v", "v"), ("th", "th"), ("dh", "dh"), ("s", "s"), ("z", "z"), ("sh", "sh"),
               ("zh", "zh"), ("ch", "ch"), ("jh", "j"), ("hh", "h"), ("", "")]
CLUSTERS = ["st", "sp", "sk", "sm", "sn", "sl", "sw", "str", "spr", "skr", "pl", "pr", "bl", "br", "tr", "dr", "kl", "kr", "gl", "gr",
            "fl", "fr", "thr", "shr", "tw", "kw"]
CODA_SPELL = [("p", "p"), ("t", "t"), ("k", "k"), ("b", "b"), ("d", "d"), ("g", "g"), ("m", "m"), ("n", "n"), ("ng", "ng"), ("l", "l"),
              ("r", "r"), ("s", "s"), ("z", "z"), ("sh", "sh"), ("ch", "ch"), ("jh", "dge"), ("f", "f"), ("v", "v"), ("th", "th"),
              ("st", "st"), ("nd", "nd"), ("ks", "x"), ("ts", "ts"), ("nt", "nt")]


def bars(items, per=8):
    return [" ".join(items[i:i + per]) for i in range(0, len(items), per)]


def main():
    out, dict_path, arctic = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    cmu = load_dict(dict_path)
    vowels = [v for _, v in VOWEL_SPELL]
    # 1. Every onset before every vowel: two bars an onset.
    cv = ["# Every consonant before every vowel. One line is one bar: eight syllables on eighth notes. Spellings: ah ee oo ay eye oh a eh",
          "# ih uh aw ow oy uu er (uu as in 'book'; dh is the 'th' of 'this', zh the 's' of 'measure'). Say them plainly, clearly, the same each time."]
    for _, o in ONSET_SPELL:
        cv += [f"[{o or 'no consonant'}]"] + bars([o + v for v in vowels])
    cv += ["", "# Clusters: one bar each, on the eight most common vowels."]
    for c in CLUSTERS:
        cv += [f"[{c}] " + " ".join(c + v for v in vowels[:8])]
    # 2. Every coda after a run of vowels, onsets turning so the mouth moves.
    turn = [o for _, o in ONSET_SPELL if o and o not in ("zh", "dh")]
    coda = ["# Every closing sound. One line is one bar. Make the end of each syllable count: the t of 'bat', the s of 'bus'."]
    for i, (_, c) in enumerate(CODA_SPELL):
        coda += [f"[-{c}]"] + bars([turn[(i + j) % len(turn)] + v + c for j, v in enumerate(vowels)])
    # 3. Rhyme families of real words, the commonest rimes first (by how often they end words in the reading list).
    text = open(arctic, encoding="latin-1").read()
    prompts = re.findall(r'\( (arctic_\w+) "(.*)" \)', text)
    words = collections.Counter(w for _, p in prompts for w in re.findall(r"[a-z']+", p.lower()))
    fam = collections.defaultdict(list)
    for w, n in words.most_common():
        if w not in cmu or len(w) < 2:
            continue
        sy = syllabify(cmu[w])
        stressed = [i for i, x in enumerate(sy) if x[3] > 0]
        if not stressed:
            continue
        i = stressed[-1]                 # a true rhyme runs from the last stressed vowel to the end of the word
        key = ".".join([sy[i][1]] + sy[i][2] + [p for x in sy[i + 1:] for p in x[0] + [x[1]] + x[2]])
        fam[key].append(w)
    rhyme = ["# Rhyme families: real words that rhyme fully (from the stressed vowel to the end). Say each line as a bar, or freestyle",
             "# with them: either way the kit gets every full rhyme in your voice."]
    for r, ws in sorted(fam.items(), key=lambda kv: -sum(words[w] for w in kv[1]))[:60]:
        if len(ws) >= 4:
            rhyme.append(" ".join(ws[:8]))
    # 4. The reading list, with CMU's notice.
    read = ["# CMU ARCTIC prompts (set A first: 593 sentences chosen to cover English sounds). From the CMU ARCTIC databases, Carnegie",
            "# Mellon University, free for use for any purpose; this list keeps their notice and is used unchanged. Read in order; a short",
            "# pause between lines is enough."]
    read += [f"{pid}  {p}" for pid, p in prompts]
    for name, lines in (("1_syllables.txt", cv), ("2_endings.txt", coda), ("3_rhymes.txt", rhyme), ("6_reading.txt", read)):
        with open(os.path.join(out, name), "w") as f:
            f.write("\n".join(lines) + "\n")
        print(name, len([l for l in lines if l and not l.startswith("#")]), "lines")


if __name__ == "__main__":
    main()
