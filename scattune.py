#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A voice's line melody, from aligned syllables: how pitch moves across a breath line, and how the syllable that ends a line bends. For
scatkit.py's spare contour rows (English and RAP kits use rows 0 and 1 for stressed and unstressed syllables), so PhonemeTaylor can lay the
voice's own intonation over each line.

Each syllable's pitch is the median over its vowel (scatlpc's tracker, in semitones against the voice's median). Lines are runs of syllables
with no gap of 250 ms or more (within a chunk or sentence). Row 2: mean pitch at 16 points across the line, against the line's own mean.
Row 3: the line-final syllable's contour, 16 points across its vowel, against its start.

Usage: scattune.py ALIGNED.json OUT.json
"""
import json
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import scatlpc as L   # noqa: E402

POINTS = 16


def main():
    aligned = json.load(open(sys.argv[1]))
    per_line, finals, all_p = [], [], []
    for item in aligned:
        x, r = L.read_wav(item["path"])
        y = L.to_8k(x, r)
        period = L.pitch_track(y)
        st = np.where(period > 0, 12 * np.log2(np.maximum(8000.0 / np.maximum(period, 1), 1)), np.nan)
        lines, cur = [], []
        for s in item["syllables"]:
            a, b = int(s["t1"] * L.FPS), int(np.ceil(s["t2"] * L.FPS))
            seg = st[a:b]
            if cur and s["t0"] - cur[-1][0]["t2"] >= 0.25:
                lines.append(cur); cur = []
            cur.append((s, seg))
        if cur:
            lines.append(cur)
        for line in lines:
            pitch = [np.nanmedian(seg) if len(seg) and np.isfinite(seg).sum() >= 2 else np.nan for _, seg in line]
            all_p += [p for p in pitch if np.isfinite(p)]
            if len(line) >= 4 and np.isfinite(pitch).sum() >= 3:
                per_line.append(np.array(pitch))
            seg = line[-1][1]
            if len(seg) >= 3 and np.isfinite(seg).mean() >= 0.7:
                v = seg.copy()
                v[~np.isfinite(v)] = np.interp(np.flatnonzero(~np.isfinite(v)), np.flatnonzero(np.isfinite(v)), v[np.isfinite(v)])
                finals.append(np.interp(np.linspace(0, len(v) - 1, POINTS), np.arange(len(v)), v - v[:2].mean()))
    # Row 2: pitch against the line's mean, at 16 points across the line (each line resampled by syllable position).
    rows = []
    for p in per_line:
        ok = np.isfinite(p)
        pos = np.linspace(0, 1, len(p))
        rows.append(np.interp(np.linspace(0, 1, POINTS), pos[ok], p[ok] - np.nanmean(p)))
    line = np.median(np.array(rows), axis=0) if rows else np.zeros(POINTS)
    final = np.median(np.array(finals), axis=0) if finals else np.zeros(POINTS)
    spread = float(np.nanstd(all_p)) if all_p else 0.0
    out = dict(line=[round(float(v), 3) for v in line], final=[round(float(v), 3) for v in final], lines=len(rows), finals=len(finals),
               syllable_pitch_spread=round(spread, 2))
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print(f"{len(rows)} lines, {len(finals)} line ends; syllable pitch spread {spread:.2f} semitones")
    print("across a line (semitones against its mean):", " ".join(f"{v:+.1f}" for v in line))
    print("a line's last syllable (against its start):  ", " ".join(f"{v:+.1f}" for v in final))


if __name__ == "__main__":
    main()
