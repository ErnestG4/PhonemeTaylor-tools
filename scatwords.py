#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Words with times for acapellas that come without transcripts: Whisper (OpenAI's speech recogniser, MIT, run locally through Hugging Face
transformers) with word timestamps. The words are what the rhyme study and the syllable cutter need; the times are rough (Whisper's are
good to about a tenth of a second) and get refined against the syllable nuclei later.

Usage: scatwords.py OUT.json TRACK.npy...    (16 kHz mono float32 arrays)   Needs torch and transformers; a GPU helps.
Saves after every track and skips tracks already in OUT.json, so a stopped run picks up where it left off. SCAT_ASR_BATCH sets the batch
(default 2: light on memory).
"""
import json
import os
import sys

import numpy as np
import torch
from transformers import pipeline


def main():
    dest, paths = sys.argv[1], sys.argv[2:]
    dev = 0 if torch.cuda.is_available() else -1
    asr = pipeline("automatic-speech-recognition", model=os.environ.get("SCAT_ASR_MODEL", "openai/whisper-large-v3-turbo"),
                   torch_dtype=torch.float16 if dev == 0 else torch.float32, device=dev)
    out = json.load(open(dest)) if os.path.exists(dest) else {}
    for p in paths:
        if os.path.basename(p) in out:
            continue
        y = np.load(p).astype(np.float32)
        r = asr({"raw": y, "sampling_rate": 16000}, return_timestamps="word", chunk_length_s=30, batch_size=int(os.environ.get("SCAT_ASR_BATCH", "2")),
                generate_kwargs={"language": "en", "task": "transcribe"})
        words = [dict(w=c["text"].strip(), t0=c["timestamp"][0], t1=c["timestamp"][1]) for c in r["chunks"]]
        out[os.path.basename(p)] = dict(text=r["text"], words=words)
        json.dump(out, open(dest + ".tmp", "w"))
        os.replace(dest + ".tmp", dest)
        print(os.path.basename(p), len(words), "words", flush=True)
        del y, r
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
