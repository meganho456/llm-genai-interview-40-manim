# 4. Decoder-Only Generation and Sampling: Temperature, Top-k, Top-p — Narration Script & Segment Manifest

Video: `llm04_generation_sampling_voiceover.mp4` (131.5s, 1920×1080@30)
Series: LLM & GenAI Interview 40, pilot #4 of 40.
Voice: a generic synthetic English voice (**Kokoro, af_heart**, speed 1.0,
en-us). It is **not** any real person's voice and not a clone of one.
Script: 281 words in 10 segments, written to be spoken (numbers and
symbols spelled as they should sound). Mixed loudness-normalized to about
−16 LUFS (measured −16.06 LUFS, true peak −1.46 dB on the final file).
Pronunciation was not verified by ear.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.3 | 9.09 | Hook: same prompt, two answers | Ask the same model the same prompt twice, and you can get two different answers. Nothing changed in the weights. So where does the randomness come from? Sampling. |
| 02 | 10.7 | 11.31 | Autoregressive loop, tokens append | A decoder-only model writes one token at a time. It reads everything so far, predicts the next token, appends it, and repeats. That loop is called autoregressive generation. |
| 03 | 23.4 | 12.39 | Logits → softmax bars | Each step, the model outputs logits, one score per vocabulary token. Softmax turns those scores into probabilities: maybe Paris at sixty percent, London at twenty, Berlin at ten. |
| 04 | 37.1 | 11.18 | Greedy trap: repetition loop | Greedy decoding always picks the top token. That sounds safe, but it can fall into loops: the same phrase, again and again, because each repetition makes the next one more likely. |
| 05 | 49.6 | 11.56 | Temperature morphs bars T=0.2 / T=2.0 | Temperature rescales the logits before softmax. Low temperature sharpens the distribution toward the favorite. High temperature flattens it, giving unlikely tokens a real chance. |
| 06 | 62.5 | 11.07 | Top-k cut + renormalize | Top-k sampling keeps only the k most likely tokens, then renormalizes. With k equals three, everything below third place is cut off completely, however close it was. |
| 07 | 74.9 | 12.63 | Top-p nucleus, cumulative mass, adaptivity | Top-p, or nucleus sampling, adapts instead. Keep the smallest set of tokens whose probabilities add up to p, say ninety percent. Confident steps keep few; uncertain steps keep many. |
| 08 | 88.9 | 12.14 | Practical settings (code panel) | In practice: code and factual answers use low temperature, near zero point two. Creative writing goes higher, often with top-p around zero point nine. Tune one knob at a time. |
| 09 | 102.3 | 13.89 | Traps: T=0 determinism; sampling ≠ knowledge | Two traps. Temperature zero is not guaranteed deterministic in served systems, where batching and floating point can flip close calls. And sampling never adds knowledge; it only reshuffles what the model already believes. |
| 10 | 117.6 | 12.22 | Recap pipeline + follow-up | Recap: the model predicts a distribution; temperature reshapes it; top-k and top-p trim it; then you sample. Follow-up: when the distribution is flat, which trims better, top-k or top-p? |

Audio for each segment is in `narration_segments_kokoro/`
as `01.wav` … `10.wav`, matching the numbers above (`synth_narration.py`
regenerates them). The voiced final was made by delaying each segment to
its start time (segment mark + 0.3s), mixing, two-pass loudness-normalizing
(−16 LUFS target, true-peak ceiling −1.5 dB in the filter so the AAC
encode stays under −1.1 dB), and copying the rendered video stream
unchanged (AAC 160k, 48 kHz mono audio). Captions:
`llm04_generation_sampling.srt` (one cue per segment, readable form of the
spoken text) plus burned-in caption bars that follow the same beats.

## Accuracy notes

- Probabilities shown (Paris 60% / London 20% / Berlin 10% / Madrid 6% /
  Rome 4%) are an illustrative top-5 slice, labeled "over the whole
  vocabulary — top 5 shown" on screen; the logit values beside them are
  illustrative and not an exact softmax of each other. Temperature bars
  are computed exactly from those probabilities (p^(1/T), renormalized):
  T=0.2 → Paris 99.6%, T=2.0 → 39.1/22.6/15.9/12.4/10.1%. Top-k
  renormalization (60/20/10 → 67/22/11) and top-p cumulative sums
  (0.60/0.80/0.90/0.96/1.00) are exact.
- "Temperature zero is not guaranteed deterministic in served systems" is
  the standard caveat (batching / floating-point non-determinism can flip
  near-ties); a fixed local greedy run is deterministic.
- Suggested settings (0.2 factual/code, ~0.9 creative, top-p ~0.9) are
  common starting points, presented as practice, not guarantees.

## Pronunciation risks (not verified by ear)

- "logits", "softmax", "autoregressive", "nucleus", "renormalizes",
  "decoder-only", and the letter names in "top-k" / "top-p" / "k equals
  three" are the terms most likely to be mispronounced by the synthetic
  voice; numbers were spelled out ("zero point two", "ninety percent")
  to reduce that risk.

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
