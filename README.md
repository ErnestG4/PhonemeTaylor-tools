<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# PhonemeTaylor's voice tools

Free, made to share, not for sale.

The tools behind PhonemeTaylor (the FM-1 firmware in `../firmware/phonemetaylor-fw/`): they turn recordings with words into LPC syllable
kits, learn a rapper's vocabulary from lyrics, and measure flow and rhyme. All AGPL-3.0-or-later (`LICENSE`). Run them with `python3 -I`
(they find each other beside this file) in a Python with numpy, scipy and soundfile; `scatwords.py` also needs torch and transformers.

## From recordings to a voice

1. `acadecode.py`: audio files to 16 kHz arrays, with a check that each is an acapella and not a full mix. `acaclean.py`: a high-pass and
   a gentle gate for one with a muted beat under it.
2. `scatwords.py`: Whisper, locally, for words with times (or use the lyrics).
3. `scatchunks.py`: long takes cut into chunks of up to 10 s at the gaps between words.
4. `scatforce.py`: an English forced aligner (`scatalign.py`'s HMMs), trained from CMU ARCTIC's labels (`scatarctic.py`), adapting to a
   new voice in a few passes. `scatwordalign.py` is the older, rougher nucleus cutter; its CMUdict syllabifier is used throughout.
5. `scattune.py`: the voice's line melody. `scatkit.py`: picks, codes (`scatlpc.py`, `scat_tables.py`) and labels the kit, a C header.
6. `scatdrills.py`: recording sheets for a new voice.

## Words, flow and rhyme

- `scatvocab.py`: a rapper's vocabulary from lyrics, mapped onto any English kit, with a report of what the kit lacks and a recording sheet.
- `flowlearn.py`, `flowstats.py`: tempo, grid and flow statistics.
- `rhymewords.py`: rhyme density from the words. `rhymegrid.py`, `rhymeperm.py`: how far apart rhymes come back, in sixteenths, against
  shuffles. `rhymestack.py`: stacking, how often a stressed syllable rhymes with the one just before. `rhymethreads.py`: rhyme threads, how many
  sounds run at once in two bars, how they interleave, how evenly spaced, consonance and repetition by gap; `threadfit.py` fits Euclidean
  patterns to them. `rhymelearn.py`: an earlier attempt to hear rhymes without words (it didn't work; kept for the record).
- `vocabstats.py`: whether a vocabulary makes PhonemeTaylor talk like its rapper.
- `voicemerge.py`: several speakers made into one voice's material: vocal tract (from their formants), recording colour and loudness
  evened out toward their average, then pooled for `scatkit.py`.

## Credits, others' work in here, and data that isn't

- `scat_tables.py` holds tables from Mutable Instruments' **Plaits** by **Emilie Gillet** (MIT), with their notice kept inside this AGPL
  project. `scatlpc.py` follows Plaits' LPC coding.
- The aligner is trained from **CMU ARCTIC** (John Kominek and Alan W Black, Carnegie Mellon University) and its Festival labels; words go to
  sounds through the **CMU Pronouncing Dictionary** (Carnegie Mellon University, BSD-style). Neither is in this repository: they're fetched
  when needed and kept in `~/.cache/phonemetaylor/`, with the trained aligner.
- Transcription is **OpenAI's Whisper** (MIT), run locally through Hugging Face transformers.
- The Mandarin side uses **THCHS-30** (Dong Wang and Xuewei Zhang, Tsinghua University, via OpenSLR), not included.
- The rap studies these tools were built on learned from the acapellas and words of **El-P**, **Aesop Rock** and **MF DOOM**. Their
  recordings, transcripts, and the kits and vocabularies made from them, are private study material, kept out of this and every shared
  repository; only statistics from them appear in PhonemeTaylor.

## If something here is yours

If you hold rights in anything in this repository and want it credited differently, changed or taken down, open an issue and it will be
done.
