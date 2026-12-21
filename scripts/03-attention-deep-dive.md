# LLM & GenAI Interview 40 — #3 Attention Deep Dive: Q, K, V and Scaled Dot-Product

Pilot video. Generic synthetic voice (Kokoro `af_heart`, speed 1.0); not a
real person's voice and not a clone. 10 narration segments, 0.75 s gap
between segments. Symbols are spelled out for TTS ("Q K transpose",
"square root of d k", "order n squared d").

Note: ML Interview 50 #46 covered the transformer overview; this video goes
deeper on the attention mechanism itself.

| # | Beat | Narration |
|---|------|-----------|
| 01 | Hook | Attention, deep dive. The animal didn't cross the street because it was tired. How does the word it know it refers to the animal, not the street? |
| 02 | Intuition: Q/K/V | Every token makes three vectors. Its query says, what am I looking for? Its key says, what do I offer? Its value is what it passes on if selected. |
| 03 | Learned matrices | These come from learned matrices. Multiply the token embeddings by W Q, W K, and W V. Training tunes them, so matching means something useful. |
| 04 | Scores QK^T | Now score the match. Take the query for it, and dot it with every key. A big dot product means, this token is relevant to me. |
| 05 | Scaling by √d_k | But first, scale. Divide by the square root of d k. Without scaling, dot products grow with dimension, and softmax saturates into a single winner. |
| 06 | Softmax + weighted V | Softmax turns scores into weights that sum to one. Then the output is a weighted sum of values, mostly animal, blended into it. |
| 07 | Causal mask | For generation, add a causal mask. Each position can attend to itself and the past, never the future it is trying to predict. |
| 08 | Complexity trap | The trap is cost. Every token compares with every token, so attention is order n squared d. Double the context, quadruple the score matrix. |
| 09 | Code | In code, it is just a few lines. Q times K transpose, divide by square root of d k, mask, softmax, then multiply by V. |
| 10 | Recap + follow-up | Recap: queries seek, keys advertise, values deliver. Follow-up for you: why scale by the square root, and what breaks if d k gets huge? |

On-screen captions (shorter beats, same meaning) are in
`llm03_attention_deep_dive.py`; timed subtitles in
`llm03_attention_deep_dive.srt`. Illustrative score/weight values on screen
are labelled as illustrative where shown.
