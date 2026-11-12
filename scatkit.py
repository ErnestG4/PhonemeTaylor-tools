#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Builds the Autoscats' kit from an aligned speaker (scatalign.py): one LPC syllable per sound, the speaker's own tone contours, and
which syllable follows which in the corpus. Writes a firmware header and a JSON copy for the browser.

Usage: scatkit.py ALIGNED.json DATA_DIR OUT_HEADER OUT_JSON [--budget BYTES] [--lang zh|en] [--tables SHARED_HEADER]

zh: syllables from scatalign.py (THCHS-30 style), transitions from every transcript under DATA_DIR. en: syllables from scatarctic.py
(stress as tone 1 and 2), transitions from the aligned sentences themselves; DATA_DIR is unused.

Run from a scratch folder with `python3 -I`, since it reads downloaded audio. Its findings print as it goes, including the check that the
aligned syllables' pitch shapes match their labelled tones, which says whether the alignment can be trusted.
"""
import argparse
import collections
import glob
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # (run with python3 -I: find scatlpc and scat_tables beside this file)
import scatlpc as L   # noqa: E402
from scat_tables import ENERGY, K, PERIOD, PULSE

TONE_POINTS = 16
NEXT_K = 6
MAX_FRAMES = 22
# Syllables a scat singer could plausibly use. A taste, not a rule: the SCATTY control leans on it. Open to the user's ear.
SCAT_INITIALS = {"b", "d", "g", "m", "n", "l", "w", "y", "sh", "h", ""}
SCAT_FINALS = {"a", "o", "e", "i", "u", "ai", "ao", "ou", "ei", "an", "ang", "en", "ong", "ia", "ie", "iao", "ua", "uo", "iu"}
INITIALS = sorted(["zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w"], key=len, reverse=True)


def split_pinyin(base):
    for i in INITIALS:
        if base.startswith(i):
            return i, base[len(i):]
    return "", base


def base_and_tone(py):
    m = re.fullmatch(r"(.+?)([1-5])", py)
    return (m.group(1), int(m.group(2))) if m else (None, None)


EN_VOWELS = {"aa", "ae", "ah", "ao", "aw", "ax", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw"}
EN_SCAT_ONSETS = {"b", "d", "g", "m", "n", "l", "w", "y", "sh", "hh", "jh", ""}
EN_SCAT_NUCLEI = {"aa", "ah", "ae", "iy", "uw", "ow", "ay", "aw", "ey", "eh", "ao"}
EN_SCAT_CODAS = {"", "p", "m", "n", "b"}
EN_SPELL = dict(aa="ah", ae="a", ah="uh", ao="aw", aw="ow", ax="uh", ay="i", eh="e", er="er", ey="ay", ih="i", iy="ee", ow="oh",
                oy="oy", uh="oo", uw="oo", b="b", ch="ch", d="d", dh="th", f="f", g="g", hh="h", jh="j", k="k", l="l", m="m", n="n",
                ng="ng", p="p", r="r", s="s", sh="sh", t="t", th="th", v="v", w="w", y="y", z="z", zh="zh")


def en_parts(base):
    ph = base.split(".")
    nuc = next((i for i, p in enumerate(ph) if p in EN_VOWELS), len(ph))
    return ph[:nuc], ph[nuc:nuc + 1], ph[nuc + 1:]


def scat_flag(base, lang):
    if lang == "en":
        onset, nucleus, coda = en_parts(base)
        return int(".".join(onset) in EN_SCAT_ONSETS and nucleus and nucleus[0] in EN_SCAT_NUCLEI and ".".join(coda) in EN_SCAT_CODAS)
    i, fin = split_pinyin(base)
    return int(i in SCAT_INITIALS and fin in SCAT_FINALS)


# ---- How each syllable sounds, for rhyme, assonance, alliteration and sibilance (scat.c's ties).
# family: vowel group << 3 | rhyme within it. Same family rhymes; same vowel group is assonance.
# Mandarin rhymes on the thirteen groups (十三辙) of northern folk verse, which Chinese rap still uses, gathered here by main vowel.
ZH_GROUPS = [[("a", "ia", "ua"), ("ai", "uai"), ("ao", "iao"), ("an", "ian", "uan", "van"), ("ang", "iang", "uang")],
             [("o", "e", "uo"), ("ei", "ui"), ("ou", "iu"), ("en", "in", "un", "vn"), ("eng", "ing", "ong", "iong")],
             [("i", "v", "er", "-i"), ("ie", "ve")],
             [("u",)]]
ZH_FAMILY = {f: g << 3 | r for g, rows in enumerate(ZH_GROUPS) for r, row in enumerate(rows) for f in row}
ZH_HISS = {"s", "x", "sh", "z", "zh", "c", "ch", "q", "j"}
# English: the vowel, and what kind of consonant closes the syllable, the slant rhyme rap mostly works with.
EN_NUCLEUS = ["aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw"]   # ax sounds as ah
EN_CODA = [set(), {"m", "n", "ng"}, {"p", "t", "k"}, {"b", "d", "g"}, {"s", "z", "sh", "zh", "ch", "jh"}, {"f", "v", "th", "dh"}, {"l", "r"}]
EN_HISS = {"s", "z", "sh", "zh", "ch", "jh"}
ONSETS = ["", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "zh", "ch", "sh", "y", "w",
          "v", "th", "dh", "jh", "hh", "ng"]


def zh_final(base):
    """The full final, with the spelling rules undone: yu is ü, wei is ui, ju is jü, zhi has the buzzed -i."""
    i, fin = split_pinyin(base)
    if i == "y":
        fin = {"i": "i", "in": "in", "ing": "ing", "u": "v", "ue": "ve", "uan": "van", "un": "vn", "ong": "iong", "ou": "iu"}.get(fin, "i" + fin)
    elif i == "w":
        fin = {"u": "u", "ei": "ui", "en": "un", "eng": "ong"}.get(fin, "u" + fin)
    elif i in ("j", "q", "x") and fin.startswith("u"):
        fin = "v" + fin[1:]
    elif i in ("zh", "ch", "sh", "r", "z", "c", "s") and fin == "i":
        fin = "-i"
    return i, fin.replace("ue", "ve") if i in ("j", "q", "x", "l", "n") else fin


def sound_features(base, lang):
    """(family, onset, hiss, rime): hiss bit 0 the onset hisses, bit 1 the coda does; rime is the exact rhyme as text (the vowel and
    everything after it; Mandarin: the final, with the spelling rules undone), numbered per kit later."""
    if lang == "en":
        onset, nucleus, coda = en_parts(base)
        v = "ah" if nucleus and nucleus[0] == "ax" else (nucleus[0] if nucleus else "ah")
        manner = next((m for m, c in enumerate(EN_CODA) if coda and coda[0] in c), 0) if coda else 0
        first = onset[0] if onset else ""
        hiss = (first in EN_HISS) | (bool(coda) and coda[-1] in EN_HISS) << 1
        return EN_NUCLEUS.index(v) << 3 | manner, ONSETS.index(first), int(hiss), ".".join([v] + coda)
    i, fin = zh_final(base)
    return ZH_FAMILY.get(fin, ZH_FAMILY["o"]), ONSETS.index(i), int(i in ZH_HISS), fin


def display_name(base, lang):
    """Seven letters at most, for the screen: pinyin as it is; English phones in rough spelling."""
    if lang != "en":
        return base[:7]
    return "".join(EN_SPELL.get(p, p) for p in base.split("."))[:7]


def analyse_all(aligned):
    """LPC and quantizer inputs per sentence, and token lists per base syllable."""
    tokens = collections.defaultdict(list)
    sentences = []
    for si, sent in enumerate(aligned):
        x, r = L.read_wav(sent["path"])
        y = L.to_8k(x, r)
        F = L.analyse(y)
        n = len(F["gain"])
        sentences.append(F)
        last = len(sent["syllables"]) - 1
        for pos, s in enumerate(sent["syllables"]):
            if not s:
                continue
            base, tone = base_and_tone(s["py"])
            if not base:
                continue
            a = int(s["t0"] * L.FPS)
            b = int(s["t1"] * L.FPS)
            c = int(math.ceil(s["t2"] * L.FPS))
            if not 0 <= a < c <= n or c - a < 3:
                continue
            tokens[base].append(dict(sent=si, pos=pos, last=last, a=a, ini=b, c=c, tone=tone))
    return sentences, tokens


def tone_check(sentences, tokens):
    """Mean pitch shape per labelled tone, in semitones against the speaker's median. Also returns the contours for the kit."""
    all_p = np.concatenate([F["period"][F["period"] > 0] for F in sentences])
    median = float(np.median(all_p))
    per_tone = collections.defaultdict(list)
    for toks in tokens.values():
        for t in toks:
            F = sentences[t["sent"]]
            p = F["period"][t["ini"]:t["c"]]
            v = p > 0
            if len(p) < 5 or v.mean() < 0.8:
                continue
            st = 12 * np.log2(median / np.maximum(p, 1))
            st[~v] = np.interp(np.flatnonzero(~v), np.flatnonzero(v), st[v])
            xs = np.linspace(0, len(st) - 1, TONE_POINTS)
            per_tone[t["tone"]].append(np.interp(xs, np.arange(len(st)), st))
    out = []
    print("tones, measured from the aligned syllables, in semitones against the speaker's median:")
    for tone in (1, 2, 3, 4, 5):
        arr = np.array(per_tone[tone])
        if len(arr) == 0:
            out.append(np.zeros(TONE_POINTS))
            continue
        c = np.median(arr, axis=0)
        slope = c[-3:].mean() - c[:3].mean()
        print(f"  tone {tone}: {len(arr):5d} tokens  start {c[:3].mean():+5.1f}  middle {c[6:10].mean():+5.1f}  end {c[-3:].mean():+5.1f}  change {slope:+5.1f}")
        out.append(c)
    return out, 8000.0 / median


def pick_token(base, toks, sentences):
    """The cleanest example: mid-sentence, a voiced vowel, loud, and of a typical length for this syllable."""
    lens = np.array([t["c"] - t["a"] for t in toks], dtype=float)
    want = float(np.percentile(lens, 65))
    best, best_score = None, -1e9
    for t in toks:
        F = sentences[t["sent"]]
        a, ini, c = t["a"], t["ini"], t["c"]
        fin = F["period"][ini:c]
        if len(fin) < 2:
            continue
        gain = F["gain"][a:c]
        voiced = float((fin > 0).mean())
        score = 2.0 * voiced + 0.6 * math.log(float(gain.max()) + 1e-6)
        score -= abs((c - a) - want) * 0.06
        if t["pos"] == 0 or t["pos"] == t["last"]:
            score -= 1.0
        if t["tone"] == 5:
            score -= 1.0   # the neutral tone is short and weak
        if t["tone"] == 3:
            score -= 0.4   # a dip often creaks
        if score > best_score:
            best, best_score = t, score
    return best


def code_syllable(tok, sentences, open_syllable=False):
    F = sentences[tok["sent"]]
    a, ini, c = tok["a"], tok["ini"], tok["c"]
    gain = F["gain"][a:c]
    # Level each syllable to the same peak, within reason, so that scat isn't ruled by which word was stressed.
    peak = float(gain.max())
    target = L.BOOK.energy[13] / L.voiced_energy(1.0)
    scale = target / max(peak, 1e-6)
    sub = dict(k=F["k"][a:c], gain=gain, period=F["period"][a:c])
    coded, _ = L.quantize(sub, scale)
    # A stop's closure is silence: the syllable starts at the sound.
    start = 0
    while start < len(coded) - 2 and coded[start][0] == 0:
        start += 1
    if start:
        start -= 1
    end = len(coded)
    while end > start + 2 and coded[end - 1][0] == 0:
        end -= 1
    coded = coded[start:end]
    i = max(0, min(ini - a - start, len(coded) - 1))
    if open_syllable and len(coded) > i + 2:
        # An open syllable's vowel trails off toward whatever came next ("goo" turning "goouuhh"): end it once it falls 4 energy steps
        # (about 12 dB) below its peak. A closing consonant is quieter than its vowel by nature, so closed syllables keep their ends.
        peak = max(fr[0] for fr in coded[i:])
        last = max(j for j in range(i, len(coded)) if coded[j][0] >= peak - 4)
        coded = coded[:last + 1]
    if len(coded) > MAX_FRAMES:
        # Keep the consonant and the vowel's start and end.
        drop = len(coded) - MAX_FRAMES
        keep_head = min(i + (MAX_FRAMES - i) // 2, len(coded))
        coded = coded[:keep_head] + coded[keep_head + drop:]
    return coded, i


def pack(frame):
    e, p, k, _ = frame
    v = 1 if p else 0
    return bytes([e | v << 4 | k[9] << 5, k[0] | k[7] << 5, k[1] | k[8] << 5, k[2] | k[3] << 4, k[4] | k[5] << 4, k[6]])


def chop_rows():
    """What chop.h works out in floats from its knob, as Q24 thresholds. A draw u < p with u = n / 2^24 is n < ceil(p * 2^24)."""
    f = np.float32
    tables = dict(sub=(0.70, 0.60, 0.50, 0.10, 0.05), place=(0.10, 0.25, 0.45, 0.60, 1.00), rep=(0.65, 0.55, 0.25, 0.03, 0.00),
                  rev=(0.25, 0.12, 0.03, 0.00, 0.00), cell=(0.90, 1.40, 1.90, 2.40, 2.90))
    rows = []
    q = lambda p: int(math.ceil(float(p) * (1 << 24)))
    for c in range(33):
        v = f(1.0) - f(c) / f(32.0)
        vc = f(1.0) if v > f(0.96) else v
        zi = min(3, int(vc * f(4.0)))
        zt = vc * f(4.0) - f(zi)
        lerp = lambda name: f(tables[name][zi]) + zt * (f(tables[name][zi + 1]) - f(tables[name][zi]))
        place, rep, cell = lerp("place"), lerp("rep"), lerp("cell")
        max_cell = 8 if cell >= 2.5 else 4 if cell >= 1.75 else 2 if cell >= 1.20 else 1
        share = rep / (f(1.0) - place + f(1e-6))
        cluster = (f(0.35) - vc) / f(0.35) if vc < 0.35 else f(0.0)
        if cluster <= 0.01:
            cluster = f(0.0)
        rows.append((q(lerp("sub")), q(place), q(lerp("rev")), q(share), q(cluster), max_cell))
    return rows


def sequences(data_dir, aligned, lang):
    """Syllable sequences to count: every THCHS-30 transcript for Mandarin, the aligned sentences for English."""
    if lang == "en":
        for sent in aligned:
            yield [s["py"] for s in sent["syllables"] if s]
        return
    for p in glob.glob(os.path.join(data_dir, "**", "data", "*.trn"), recursive=True):
        with open(p, encoding="utf-8", errors="replace") as f:
            lines = [l.strip() for l in f if l.strip()]
        if len(lines) >= 2:
            yield lines[1].split()


def transitions(data_dir, index, aligned, lang):
    """Top followers of each syllable, over every sentence counted."""
    counts = collections.defaultdict(collections.Counter)
    uni = collections.Counter()
    tone_counts = collections.defaultdict(collections.Counter)
    n = 0
    for seq in sequences(data_dir, aligned, lang):
        n += 1
        prev = None
        for py in seq:
            b, t = base_and_tone(py)
            if not b:
                prev = None
                continue
            uni[b] += 1
            tone_counts[b][t] += 1
            if prev and b in index and prev in index:
                counts[prev][b] += 1
            prev = b
    print(f"transitions from {n} sentences: {sum(uni.values())} syllables, {len(uni)} distinct")
    return counts, uni, tone_counts


def c_array(name, ctype, values, per=16, where=" DEM_DATA"):
    lines = [f"static const {ctype} {name}[]{where} = {{"]
    for i in range(0, len(values), per):
        lines.append("    " + ", ".join(str(v) for v in values[i:i + per]) + ",")
    lines.append("};")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("aligned")
    ap.add_argument("data")
    ap.add_argument("header")
    ap.add_argument("json")
    ap.add_argument("--budget", type=int, default=56000)
    ap.add_argument("--lang", default="zh", choices=("zh", "en"))
    ap.add_argument("--tables", help="also write the tables both kits share")
    ap.add_argument("--prefix", help="the C names' prefix after SCAT_ (default: the language, ZH or EN)")
    ap.add_argument("--tune", help="scattune.py's output: the line melody and line-final bend, for rows 2 and 3 (English-style kits)")
    a = ap.parse_args()
    with open(a.aligned, encoding="utf-8") as f:
        aligned = json.load(f)
    print(f"{len(aligned)} sentences")
    sentences, tokens = analyse_all(aligned)
    print(f"{sum(len(v) for v in tokens.values())} tokens of {len(tokens)} syllables")
    contours, median_f0 = tone_check(sentences, tokens)
    print(f"speaker's median pitch: {median_f0:.1f} Hz")
    index = set(tokens)
    counts, uni, tone_counts = transitions(a.data, index, aligned, a.lang)
    # Most common first, while the budget lasts. English has thousands of syllables, so the scat-friendly ones get a boost to make the cut.
    boost = 6 if a.lang == "en" else 1
    order = sorted(tokens, key=lambda b: -uni[b] * (boost if scat_flag(b, a.lang) else 1))
    syl = []
    frames = bytearray()
    frames_json = []
    spent = 0
    for b in order:
        tok = pick_token(b, tokens[b], sentences)
        if tok is None:
            continue
        if a.lang == "en":
            is_open = not en_parts(b)[2]
        else:
            is_open = not split_pinyin(b)[1].endswith(("n", "ng"))
        coded, ini = code_syllable(tok, sentences, is_open)
        cost = 6 * len(coded) + 4 * NEXT_K + 20
        if spent + cost > a.budget:
            print(f"budget reached at {b}, rank {order.index(b)}")
            break
        flags = scat_flag(b, a.lang)
        tc = tone_counts[b]
        total = max(1, sum(tc.values()))
        nib = 0
        for t in range(1, 6):
            w = min(15, int(round(15 * tc[t] / total)))
            nib |= w << (4 * (t - 1))
        family, onset, hiss, rime = sound_features(b, a.lang)
        syl.append(dict(name=b, show=display_name(b, a.lang), first=len(frames) // 6, frames=len(coded), ini=ini, flags=flags, tones=nib, count=uni[b], source=aligned[tok["sent"]]["name"], tone=tok["tone"],
                        family=family, onset=onset, hiss=hiss, rime_text=rime))
        for fr in coded:
            frames += pack(fr)
            frames_json.append([fr[0], 1 if fr[1] else 0] + list(fr[2]))
        spent += cost
    names = {s["name"]: i for i, s in enumerate(syl)}
    rimes = {r: i for i, r in enumerate(sorted({s["rime_text"] for s in syl}))}
    assert len(rimes) < 1024, "scat.c counts up to SCAT_RIMES_MAX rimes"
    for s in syl:
        s["rime"] = rimes[s["rime_text"]]
    # Followers.
    nx = []
    for s in syl:
        c = [(names[b], n) for b, n in counts[s["name"]].most_common(40) if b in names][:NEXT_K]
        top = c[0][1] if c else 1
        row = [(i, max(1, int(round(127 * n / top)))) for i, n in c]
        # Short rows fill with what's common, weakly, so nothing dead-ends.
        for b in order:
            if len(row) >= NEXT_K:
                break
            if b in names and all(names[b] != r[0] for r in row):
                row.append((names[b], 1))
        nx.append(row)
    scatty = sum(s["flags"] for s in syl)
    print(f"kit: {len(syl)} syllables ({scatty} marked as scat-friendly), {len(frames) // 6} frames, {len(frames)} B of frames, about {spent} B in all")
    print(f"mean syllable {np.mean([s['frames'] for s in syl]) * 25:.0f} ms; coverage of corpus syllables {100 * sum(s['count'] for s in syl) / sum(uni.values()):.1f}%")
    # The kit's header: its own arrays under a language prefix, and one scat_kit (scat.h) that names them.
    P = "SCAT_" + (a.prefix or a.lang).upper()
    head = ["// SPDX-License-Identifier: AGPL-3.0-or-later",
            f"// Generated by tools/scatkit.py --lang {a.lang}. Speech data: see the voice's terms in DEMBOIDS.md before sharing.", ""]
    head += [f"static const uint8_t {P}_FRAMES[{len(frames)}] = {{"]
    for i in range(0, len(frames), 24):
        head.append("    " + ",".join(str(b) for b in frames[i:i + 24]) + ",")
    head += ["};", f"static const scat_syl {P}_SYL[{len(syl)}] = {{"]
    for s in syl:
        head.append(f"    {{{s['first']}, {s['frames']}, {s['ini']}, {s['flags']}, {s['hiss']}, 0x{s['tones']:05X}, {s['onset']}, {s['family']}, {s['rime']}}},   // {s['name']}, {s['count']} in the corpus, from {s['source']} (tone {s['tone']})")
    head += ["};", f"static const char {P}_NAMES[{len(syl)}][8] = {{"]
    for i in range(0, len(syl), 12):
        head.append("    " + ", ".join(f'"{s["show"]}"' for s in syl[i:i + 12]) + ",")
    head += ["};", f"static const scat_next {P}_NEXT[{len(syl)}][SCAT_NEXT_K] = {{"]
    for row in nx:
        head.append("    {" + ", ".join(f"{{{i}, {w}}}" for i, w in row) + "},")
    what = ("stressed and unstressed syllables, the line melody and a line's last syllable (row 5 unused)" if a.tune else "stressed and unstressed syllables (rows 3 to 5 unused)") if a.lang == "en" else "tones 1, 2, 3, 4 and neutral"
    head += ["};", f"// This speaker's {what}: eighths of a semitone against their median, across the syllable.",
             f"static const int8_t {P}_CONTOUR[5][{TONE_POINTS}] = {{"]
    if a.lang == "en":
        # Keep each syllable's level but only a third of its glide: a full glide on every syllable is what a tone language does, and made
        # rap sound like Mandarin (the user's ear, 2026-11-08). Rap's pitch steps between syllables more than it moves within them.
        contours = [np.mean(c) + 0.35 * (np.asarray(c) - np.mean(c)) if i < 2 else c for i, c in enumerate(contours)]
    if a.tune and a.lang == "en":
        t = json.load(open(a.tune))
        contours = list(contours)
        contours[2], contours[3] = np.array(t["line"]), np.array(t["final"])
    kit_contours = []
    for c in contours:
        vals = [int(np.clip(round(float(v) * 8), -120, 120)) for v in c]
        kit_contours.append(vals)
        head.append("    {" + ", ".join(map(str, vals)) + "},")
    head += ["};", f"static const scat_kit {P}_KIT = {{{P}_FRAMES, {P}_SYL, {P}_NAMES, {P}_NEXT, {P}_CONTOUR, {len(syl)}u}};", ""]
    assert len(syl) < 0xFFFF, "scat_next holds a 16-bit syllable"
    assert len(frames) // 6 < 0xFFFF and max(s["frames"] for s in syl) < 32, "scat_syl holds 16-bit first frames (0xFFFF is a rest) and 5-bit lengths"
    fams = collections.Counter(s["family"] for s in syl)
    print(f"sounds: {len({s['rime'] for s in syl})} exact rimes, {len(fams)} rhyme families, {len({f >> 3 for f in fams})} vowel groups, {len({s['onset'] for s in syl})} onsets, {sum(1 for s in syl if s['hiss'])} hissing")
    with open(a.header, "w") as f:
        f.write("\n".join(head))
    rows = chop_rows()
    act = [min(1 << 24, int(math.ceil(math.exp(-(d / 2.5) ** 2) * (1 << 24)))) for d in range(17)]
    if a.tables:
        note = [l[2:] if l.startswith("# ") else l[1:] for l in open(os.path.join(os.path.dirname(os.path.abspath(L.__file__)), "scat_tables.py")).read().splitlines() if l.startswith("#")]
        tb = ["// SPDX-License-Identifier: AGPL-3.0-or-later", "// Generated by tools/scatkit.py: the tables every scat kit shares.",
              "// The LPC coding tables and excitation pulse come from Plaits and keep their own notice:", "/*"]
        tb += [" * " + l.replace("*/", "* /") for l in note]
        tb += [" */", "#ifndef SCAT_TABLES_H", "#define SCAT_TABLES_H", ""]
        tb += c_array("SCAT_ENERGY", "uint8_t", ENERGY)
        tb += c_array("SCAT_K0", "int16_t", K[0]) + c_array("SCAT_K1", "int16_t", K[1])
        for i in range(2, 10):
            tb += c_array(f"SCAT_K{i}", "int8_t", K[i])
        tb += [f"#define SCAT_PULSE_N {len(PULSE)}u"] + c_array("SCAT_PULSE", "int8_t", PULSE)
        tb += ["", "// Audiothurgist's Classic chop grammar, worked out per knob step (AGPL, the user's own: see chop_rows in scatkit.py).",
               "static const scat_chop_row SCAT_CHOP[33] = {"]
        tb += ["    {" + ", ".join(map(str, r)) + "}," for r in rows] + ["};"]
        tb += [f"#define SCAT_ACTIVITY_N {len(act)}u"] + c_array("SCAT_ACTIVITY", "uint32_t", act, 6) + ["", "#endif", ""]
        with open(a.tables, "w") as f:
            f.write("\n".join(tb))
    with open(a.json, "w") as f:
        json.dump(dict(frames=frames_json, syl=[dict(name=s["name"], first=s["first"], frames=s["frames"], ini=s["ini"], flags=s["flags"], tones=s["tones"], family=s["family"], onset=s["onset"], hiss=s["hiss"], rime=s["rime"]) for s in syl], next=nx,
                       contour=kit_contours, chop=rows, activity=act, energy=ENERGY, k=K, pulse=PULSE, median_f0=median_f0), f)
    print("wrote", a.header, a.json)


if __name__ == "__main__":
    main()
