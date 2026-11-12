#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Long recordings with timed words (scatwords.py) into chunks scatforce.py can align: cut at the widest gaps between words into pieces
of at most MAX_S seconds, and around any word the pronouncing dictionary doesn't know (the aligner needs every word's phones), and after
Whisper's loops (runs of four or more identical words, whose times it makes up). Writes 16 kHz chunk WAVs and an items list.

Usage: scatchunks.py WORDS.json CMUDICT OUT_DIR ITEMS.json TRACK.npy...   (16 kHz float arrays, named as in WORDS.json)
"""
import json
import os
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scatwordalign import load_dict, norm_word   # noqa: E402

MAX_S, PAD = 10.0, 0.25


def main():
    words_path, dict_path, out_dir, items_path = sys.argv[1:5]
    os.makedirs(out_dir, exist_ok=True)
    words, cmu = json.load(open(words_path)), load_dict(dict_path)
    items, dropped = [], 0
    for path in sys.argv[5:]:
        name = os.path.basename(path)
        y = np.load(path)
        ws, recent = [], []
        for w in words[name]["words"]:
            key = norm_word(w["w"])
            loop = len(recent) >= 3 and all(r == key for r in recent[-3:])
            recent.append(key)
            if w["t0"] is None or w["t1"] is None or w["t1"] <= w["t0"]:
                ws.append(None)
                continue
            ws.append(None if loop or key not in cmu else (key, w["t0"], w["t1"]))
        # Runs of known words, then each run split at its widest gaps until no piece is longer than MAX_S.
        runs, cur = [], []
        for w in ws:
            if w is None:
                if cur: runs.append(cur)
                cur = []
                dropped += 1
            else:
                if cur and w[1] < cur[-1][2] - 0.05:      # times running backwards: start again
                    runs.append(cur); cur = []
                cur.append(w)
        if cur: runs.append(cur)
        pieces = []
        def cut(run):
            if run[-1][2] - run[0][1] <= MAX_S or len(run) < 2:
                pieces.append(run); return
            gaps = [run[i + 1][1] - run[i][2] for i in range(len(run) - 1)]
            mid = len(run) // 2
            i = max(range(len(gaps)), key=lambda j: gaps[j] - 0.002 * abs(j - mid))
            cut(run[:i + 1]); cut(run[i + 1:])
        for r in runs: cut(r)
        for k, piece in enumerate(pieces):
            if len(piece) < 2:
                continue
            a = max(0.0, piece[0][1] - PAD)
            b = min(len(y) / 16000, piece[-1][2] + PAD)
            seg = y[int(a * 16000):int(b * 16000)]
            out = os.path.join(out_dir, f"{name[:-4]}_{k:03d}.wav")
            with wave.open(out, "wb") as f:
                f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000)
                f.writeframes((np.clip(seg, -1, 1) * 32767).astype("<i2").tobytes())
            items.append(dict(name=f"{name[:-4]}_{k:03d}", path=os.path.abspath(out), words=" ".join(w[0] for w in piece), track=name, offset=round(a, 4)))
    json.dump(items, open(items_path, "w"))
    print(f"{len(items)} chunks, {sum(len(i['words'].split()) for i in items)} words; {dropped} words left out (unknown, untimed or loops)")


if __name__ == "__main__":
    main()
