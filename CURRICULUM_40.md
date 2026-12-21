# LLM & GenAI Interview 40 — Curriculum

Animated ~2-minute explainers for LLM/GenAI interviews and online assessments,
deeper than ML Interview 50 #46–48 (Transformers/RAG/Fine-tuning overview).
Template: 1920×1080@30, dark navy, captions every beat, 10 narration segments,
Kokoro af_heart generic synthetic voice, thumbnail + SRT per video.
Pilot batch 1–5 published Dec 21, 2026.

## A. Foundations — how LLMs read and think (1–10)
1. Tokenization and BPE — why models see tokens, not words
2. Embeddings and Positional Encoding — meaning + order as vectors
3. Attention Deep Dive: Q, K, V and Scaled Dot-Product
4. Decoder-Only Generation and Sampling: Temperature, Top-k, Top-p
5. Context Windows and the KV Cache
6. Multi-Head Attention and Why Heads Specialize
7. Masked Attention and Causal Language Modeling
8. LayerNorm, Residuals, and Pre-Norm vs Post-Norm
9. Feed-Forward Blocks, GELU/SwiGLU, and Mixture of Experts
10. Scaling Laws and Compute-Optimal Training (Chinchilla)

## B. Training and adaptation (11–18)
11. Pretraining Data: Curation, Dedup, and Contamination
12. Instruction Tuning and Chat Templates
13. RLHF: Reward Models and PPO in One Picture
14. DPO and Preference Optimization Without RL
15. LoRA and QLoRA: Low-Rank Adapters, Animated
16. Full Fine-Tuning vs Adapters: Cost, Forgetting, Serving
17. Distillation and Quantization: INT8/INT4, GPTQ/AWQ
18. Long-Context Training: RoPE Scaling and Position Interpolation

## C. Inference and serving (19–24)
19. Prefill vs Decode: Why TTFT and Tokens/sec Differ
20. Continuous Batching and PagedAttention (vLLM)
21. Speculative Decoding: Draft, Verify, Accept
22. Structured Output: Constrained Decoding and JSON Mode
23. Prompt Caching and Prefix Reuse
24. Serving Cost Math: GPU Memory, Batch Size, Throughput

## D. RAG and agents (25–32)
25. Chunking Strategies and Overlap Trade-offs
26. Embedding Models and Hybrid Search (Dense + BM25)
27. Reranking and Retrieval Evaluation (Recall@k, MRR)
28. RAG Failure Modes: Lost in the Middle, Stale Indexes
29. Tool Use and Function Calling, End to End
30. Agents: ReAct Loops, Planning, and Stopping Rules
31. Memory for Agents: Short-Term, Long-Term, Summarization
32. Multi-Agent Systems and Orchestration Patterns

## E. Evaluation, safety, system design (33–40)
33. LLM Evaluation: Benchmarks, Contamination, Human Ratings
34. LLM-as-a-Judge: Biases and Calibration
35. Hallucination: Causes, Detection, Mitigation
36. Prompt Injection and Guardrails
37. Guardrails in Production: Moderation, PII, Rate Limits
38. System Design: Enterprise RAG Chatbot
39. System Design: Code Assistant at Scale
40. GenAI Interview Playbook: Trade-off Talk Track

## Pilot batch (1–5)
1 Tokenization & BPE · 2 Embeddings & Positional Encoding ·
3 Attention Deep Dive · 4 Decoder-Only Generation & Sampling ·
5 Context Windows & KV Cache.
