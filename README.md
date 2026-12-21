# LLM & GenAI Interview 40 — Visualized

Animated 2-minute explainers for the LLM and generative-AI concepts CS graduates
are actually asked about in interviews, online assessments, and face-to-face
loops — built with [Manim](https://www.manim.community/) and Python.

**Watch:** [LLM & GenAI Interview 40 playlist](https://www.youtube.com/playlist?list=PLb0M8FwPegBo)
on [Algorithms Animated by Megan Ho](https://www.youtube.com/@meganhoalgorithms)

This is a personal study project by Megan Ho. Pilot videos 1–5 of 40 are published;
the series is in progress. The full 40-topic curriculum is in
[CURRICULUM_40.md](CURRICULUM_40.md).
The narration is Kokoro `af_heart`, a generic synthetic English voice —
not Megan's voice and not a clone or imitation of anyone. Examples and
code are original. This project is not affiliated with or endorsed by
any employer or course.

## Published videos

| # | Topic | Watch | Scene code | Narration script |
|---:|---|---|---|---|
| 1 | Tokenization and BPE | [Video](https://www.youtube.com/watch?v=XwIvJv1QEdg) | [01](scenes/01-tokenization-bpe.py) | [Script](scripts/01-tokenization-bpe.md) |
| 2 | Embeddings and Positional Encoding | [Video](https://www.youtube.com/watch?v=jZA3hwIZHAo) | [02](scenes/02-embeddings-positional-encoding.py) | [Script](scripts/02-embeddings-positional-encoding.md) |
| 3 | Attention Deep Dive | [Video](https://www.youtube.com/watch?v=g_h-s7lgmVU) | [03](scenes/03-attention-deep-dive.py) | [Script](scripts/03-attention-deep-dive.md) |
| 4 | Decoder-Only Generation and Sampling | [Video](https://www.youtube.com/watch?v=LSu075JIj6Q) | [04](scenes/04-generation-sampling.py) | [Script](scripts/04-generation-sampling.md) |
| 5 | Context Windows and the KV Cache | [Video](https://www.youtube.com/watch?v=x_FxnJ9C-Fs) | [05](scenes/05-context-windows-kv-cache.py) | [Script](scripts/05-context-windows-kv-cache.md) |

## Running a scene

```bash
pip install -r requirements.txt
manim -pql scenes/01-tokenization-bpe.py <SceneClassName>
```

Each scene file is self-contained (Manim 0.19.1, no LaTeX dependency).
