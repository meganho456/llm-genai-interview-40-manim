# 2. Embeddings and Positional Encoding: Meaning Plus Order — Narration Script & Segment Manifest

Video: `llm02_embeddings_positional_voiceover.mp4` (1920x1080@30; see ffprobe in report)
Series: LLM & GenAI Interview 40, pilot #2 of 40. NOT uploaded — pilot for review.
Voice: a generic synthetic English voice (**Kokoro, af_heart**, speed 1.0, en-us).
It is **not** any real person's voice and not a clone of one.
Script: 268 words in 10 segments, written to be spoken (BERT/GPT/RoPE/d_model/nn.Embedding
spelled as they should sound in the spoken text below; SRT uses readable forms).
Mixed loudness-normalized to about -16 LUFS (measured -16.09 LUFS,
true peak -1.44 dB). Pronunciation was not verified by ear.

## Segments

| # | Start (s) | Duration (s) | Beat | Exact spoken text |
|---|-----------|--------------|------|-------------------|
| 01 | 0.25 | 11.09 | Hook: dog bites man vs man bites dog | Dog bites man is routine news. Man bites dog is a headline. Same three tokens, completely different meaning. So how does a transformer capture both meaning and order? |
| 02 | 12.68 | 9.94 | Token ID -> embedding table lookup, vector bars | First, each token becomes an ID, and that ID looks up one row in a learned embedding table. The row is a vector of numbers, the token's starting meaning. |
| 03 | 23.95 | 11.95 | Clustering + king-man+woman analogy | Training arranges these vectors so similar meanings sit nearby. King and queen cluster together, and king minus man plus woman lands near queen. Geometry encodes relationships. |
| 04 | 37.22 | 11.43 | Attention is permutation-invariant; shuffle demo | But attention alone is permutation invariant. Shuffle the tokens and, without position information, each token gets the same result, just shuffled. Order would vanish completely. |
| 05 | 49.98 | 12.07 | Sinusoidal waves, different frequencies, position marker sweep | So we inject order. Sinusoidal positional encoding adds waves of different frequencies for each position. Fast waves mark nearby positions; slow waves mark the broader location. |
| 06 | 63.38 | 10.82 | Embedding + position = input (bar morph) | Then we simply add: token embedding plus position encoding equals the input vector. Meaning plus order, same dimension, ready for the first transformer block to process. |
| 07 | 75.55 | 11.99 | Learned vs sinusoidal vs RoPE | Other designs learn position vectors directly, like early bert and G P T. Newer models often use rope, rotating query and key vectors by position inside attention instead. |
| 08 | 88.88 | 10.50 | Traps: not one-hot, d_model, same token same vector | Watch the traps. An embedding is not one-hot; it is dense, with dimension d model. The same token always starts with the same vector. Context comes later. |
| 09 | 100.72 | 10.60 | Formula + PyTorch code | In code, it is just an embedding lookup plus a position table. In PyTorch, N N dot Embedding, then add the positional encoding before the transformer layers begin. |
| 10 | 112.65 | 12.52 | Recap + follow-up question | Remember: embeddings give meaning, positional encoding gives order, and attention mixes context. Follow-up: what exactly breaks if you remove positional encoding from a transformer entirely? |

Audio for each segment is in `narration_segments_kokoro/` as `01.wav` … `10.wav`,
matching the numbers above. The voiced final was made by delaying each segment to
its start time (segment mark + 0.25s), mixing, loudness-normalizing (-16 LUFS
target, true-peak ceiling -1.5 dB), and copying the rendered video stream
unchanged (AAC 160k audio). Captions: `llm02_embeddings_positional.srt` (one cue
per segment) plus burned-in caption bars that follow the same beats.

## Accuracy notes

- Attention without positional information (and without a causal mask) is
  permutation-equivariant: shuffling inputs shuffles outputs identically. The
  narration says "permutation invariant / same result, just shuffled", which is
  the interview-level statement of that fact.
- Sinusoidal encoding: PE(pos,2i)=sin(pos/10000^(2i/d_model)),
  PE(pos,2i+1)=cos(pos/10000^(2i/d_model)); added element-wise to embeddings.
- Learned positional embeddings: BERT, GPT-2. RoPE rotates query/key vectors by
  position inside attention (LLaMA and most modern LLMs).
- The king - man + woman ≈ queen analogy and the 2D scatter are illustrative
  (classic word2vec-style geometry), not measured from a specific model.
- Same token => same starting embedding; context-dependence comes from later
  attention layers.

## Regenerating narration later

Synthesize each segment above as its own file `01` … `10` at roughly the listed
durations, loudness-normalize, place each at its start time, and re-mux onto the
same video. No voice cloning is set up or used. Synthetic-voice disclosure
should accompany any published video.
