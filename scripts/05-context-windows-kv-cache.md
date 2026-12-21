# 5. Context Windows and the KV Cache — Narration Script & Segment Manifest

Video: `llm05_context_kv_cache_voiceover.mp4` (131.3s, 1920x1080@30)
Series: LLM & GenAI Interview 40, pilot #5 of 40. NOT uploaded — review only.
Voice: a generic synthetic English voice (**Kokoro, af_heart**, speed 1.0,
en-us). It is **not** any real person's voice and not a clone of one.
Script: 323 words in 10 segments, written to be spoken ("K V cache" spelled
out for pronunciation; numbers spelled as they should sound).
Mixed loudness-normalized: measured -16.08 LUFS integrated, true peak
-1.21 dBTP (target -16 LUFS, ceiling -1.5 dBTP in the loudnorm pass).
Pronunciation was not verified by ear.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.3 | 10.4 | Title / hook: slow, pricey, forgetful | Ever notice a long chat gets slower, pricier, and starts forgetting how it began? Two ideas explain almost all of that: the context window, and the K V cache. |
| 02 | 12.1 | 11.2 | Context window defined | The context window is every token the model can attend to at once: your prompt, the whole chat history, and everything it has generated so far. Nothing outside it exists for the model. |
| 03 | 24.6 | 11.2 | Sliding window / truncation | But that window has a fixed size. When it fills up, something has to go. Many systems slide the window forward, truncating the earliest tokens, so the beginning literally falls out. |
| 04 | 37.1 | 11.8 | Naive K,V recomputation | Now, generation. To write each new token, attention needs a key and a value for every past token. Naively, you would recompute all of those keys and values, at every single step. |
| 05 | 50.3 | 10.5 | O(n^2) total work | So step one does one token of work, step two does two, and step three does three. Add it up, and the total work grows like n squared. For long chats, that gets brutal fast. |
| 06 | 62.2 | 11.4 | KV cache: store + append | The K V cache fixes this. Store each past token's keys and values, for every layer and every head. Then compute only the newest token, attend over the cache, and append it. |
| 07 | 74.9 | 11.7 | Memory formula | But that storage is not free. Cache size equals two, times layers, times heads, times head dimension, times sequence length, times bytes per number. It grows with every token. |
| 08 | 88.0 | 15.4 | 4 GB example + batch squeeze | Try real numbers: thirty-two layers, thirty-two heads, head dimension one twenty-eight, eight thousand tokens, two bytes each. That is about four gigabytes, for just one conversation. Batch eight users, and the cache alone eats thirty-two gigabytes. |
| 09 | 104.8 | 12.7 | Traps: cache != window; lost in the middle | Two traps. First, the cache does not extend the context window; it only makes filling it cheaper. Second, longer context does not guarantee better recall: details buried in the middle are often missed. |
| 10 | 118.8 | 10.9 | Recap + 128k follow-up | So remember: the window limits what the model can see, and the K V cache trades memory for speed. Follow-up for you: how much cache would a one hundred twenty-eight K context need? |

Audio per segment: `narration_segments_kokoro/01.wav` … `10.wav`.
The voiced final delays each segment to its start time (segment start =
0.3s offset + cumulative duration + 0.75s gap + 0.6s scene clear), mixes,
loudness-normalizes (two-pass loudnorm, -16 LUFS), and copies the rendered
video stream unchanged (AAC 160k, 48 kHz mono). Captions:
`llm05_context_kv_cache.srt` (one cue per segment, readable form) plus
burned-in caption bars following the same beats.

## Accuracy notes

- Cache size = 2 x layers x heads x head_dim x seq_len x bytes assumes
  standard multi-head attention (one K and one V per head per token);
  GQA/MQA shrink the heads term — not covered in this video.
- Example: 2 x 32 x 32 x 128 x 8000 x 2 bytes = 4.29e9 bytes, i.e. about
  4 GB (4 GiB) per conversation; x8 batch = about 32 GB. On-screen
  "n = 8,000 -> ~32M token-computations" is n^2/2 = 32M.
- Per-step decode with cache still attends over n cached tokens: O(n)
  attention per step, O(n^2) total attention over a full generation; the
  saving is avoiding K/V recomputation (and the projection work), which
  the caption states as "no recomputation".
- Sliding-window truncation is one common policy; other systems error,
  summarize, or use sparse attention. "Lost in the middle" is the
  well-known U-shaped recall pattern.

## Regenerating narration later

Synthesize each segment above as its own file `01` … `10` at roughly the
durations shown, place each at its start time, loudness-normalize, and
re-mux onto the same video. No voice cloning is set up or used.
Synthetic-voice disclosure should accompany any published video.

## Notes

- Sync is beat-level; on-screen captions carry the exact beat.
- Review-before-publish only: nothing has been uploaded or published.
