# 1. Tokenization and BPE: Why Models See Tokens, Not Words — Narration Script & Segment Manifest

Video: `llm01_tokenization_bpe_voiceover.mp4` (106.6s, 1920×1080@30)
Series: LLM & GenAI Interview 40, pilot #1 of 40.
Voice: a generic synthetic English voice (**Kokoro, af_heart**, speed 1.0,
en-us). It is **not** any real person's voice and not a clone of one.
Script: 237 words in 10 segments, written to be spoken (symbols spelled as
they should sound, e.g. "B P E", "I D"). Mixed loudness-normalized to about
−16 LUFS (measured −16.07 LUFS, true peak −1.37 dB).
Pronunciation was not verified by ear.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.3 | 8.58 | Title / hook: strawberry r-counting, billed per token | Why do language models struggle to count the letter r in strawberry, and why are you billed per token, not per word? Because models never see words. |
| 02 | 10.2 | 9.28 | Intuition: characters → bytes, 256 symbols | Under the hood, text starts as bytes. Every character becomes one or more byte values, a universal alphabet of just two hundred fifty-six symbols. |
| 03 | 21.4 | 9.17 | BPE: pair counts on a small corpus | Byte pair encoding, or B P E, learns merges from data. Repeatedly find the most frequent neighbouring pair, and merge it into one new symbol. |
| 04 | 31.3 | 9.60 | Merges animate: th → the → them, vocab 256→259 | Watch the vocabulary grow. Frequent pairs like t h become single tokens, then whole common chunks merge, step by step, thousands of times. |
| 05 | 42.2 | 9.02 | Common = 1 token, rare = pieces with IDs | So common words become one token, while rare words split into familiar pieces. Each piece maps to an integer I D the model actually reads. |
| 06 | 52.6 | 9.47 | Numbers/code/other languages cost more | Numbers, code, and many non-English languages split into more pieces, so they cost more tokens, more compute, and fill the context window faster. |
| 07 | 63.4 | 9.11 | Trap: token ≠ word, ~4 chars/token, whitespace | Trap: a token is not a word. English averages roughly four characters per token, and even a leading space can change the token completely. |
| 08 | 73.9 | 9.28 | Code: encode/decode round trip | In code, encoding turns text into I Ds, and decoding reverses it exactly. The round trip is lossless, even though the pieces look strange. |
| 09 | 84.5 | 8.81 | Vocab-size tradeoff slider | Vocabulary size is a tradeoff: bigger means shorter sequences, but a larger embedding table, and rarer tokens that train less often. |
| 10 | 94.6 | 9.86 | Recap + follow-up: character- vs word-level | Remember: models read token I Ds, learned by merging frequent pairs. Follow-up: why not go fully character-level, or fully word-level, instead? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.wav` … `10.wav`, matching the numbers above. The voiced final was
made by delaying each segment to its start time, mixing, loudness-normalizing
(−16 LUFS target, true-peak ceiling −1.5 dB), and copying the rendered video
stream unchanged (AAC 160k audio). Captions: `llm01_tokenization_bpe.srt`
(one cue per segment, readable form of the spoken text) plus burned-in
caption bars that follow the same beats.

## Accuracy notes

- Token splits and IDs on screen (e.g. strawberry → str/aw/berry, the code
  example's [15339, 1917]) are labeled illustrative/example on screen; exact
  splits and IDs differ by tokenizer. The BPE corpus merge sequence
  (t+h → th, th+e → the, the+m → them) is a faithful miniature of the
  algorithm; pair counts shown are for that corpus.
- "≈4 characters per token" and "100 words ≈ 130 tokens" are the standard
  English rules of thumb, presented as rough. Cost-bar token counts in
  segment 06 are labeled illustrative.
- Byte values shown are UTF-8 (c=99, a=97, t=116, é=195 169).

## Regenerating narration later

The numbered segments and this manifest are kept so the narration can be
regenerated with the same (or another) synthetic voice engine if needed:
synthesize each segment above as its own file named `01`, `02`, … `10`,
aiming roughly for the durations above (±1 second is fine), then
loudness-normalize, place each at its start time, and re-mux onto the same
video — the picture does not need to be re-rendered. No voice cloning is
set up or used. Synthetic-voice disclosure should accompany any published
video.

## Notes

- Keep this manifest with the video: it is the single source of truth for
  what is said, when, and which file replaces which segment.
- Sync is beat-level: a segment may start a second or so before or after
  the exact visual it describes; on-screen captions carry the exact beat.
- Review-before-publish only: nothing has been uploaded or published.
