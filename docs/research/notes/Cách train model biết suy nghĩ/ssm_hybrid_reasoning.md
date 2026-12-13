# Efficiency cost of long reasoning traces, and why SSM / linear-attention / hybrid architectures help reasoning models

Scope: "thinking" LLMs (long chain-of-thought, CoT) and recurrent/hybrid architectures that make long reasoning cheaper. Current as of 2026-12-13. **Older work (2025)** and **2026 developments** are labelled throughout. All numbers are author- or vendor-reported unless stated otherwise. Items marked UNVERIFIED come only from search-result snippets or secondary write-ups; I did not read them in the primary document.

---

## 1. Why long CoT is expensive for Transformers (KV cache growth, memory-bound decoding, batch limits)

### Takeaway
Autoregressive decoding is memory-bandwidth-bound. In a Transformer, every new token must read a KV cache that grows linearly with trace length, and that cache also caps how many sequences fit in a batch. A 32K–100K-token reasoning trace therefore costs far more per token near its end than near its start, and RL rollouts for reasoning are dominated by this generation cost. Primary papers quantify this as out-of-memory at large batch, 3–5x throughput gaps, and roughly 4x FLOPs at 100K tokens.

### Cited Findings
- (2025) The Thinking Slow, Fast authors say Transformers "struggle" with heavy test-time workloads because of "linear memory scaling and memory-bound nature during generation". Subquadratic models have constant inference memory, and their speed advantage appears in large-batch or long-sequence generation, where loading model state (KV cache or RNN state) dominates time — [arXiv 2502.20339 (HTML)](https://arxiv.org/html/2502.20339)
- (2025) Concrete batch limit, measured on a single H100 with a 512-token prompt and 512 generated tokens: at batch 512, **Llama-3.2-3B runs out of memory** while the distilled Mamba models still run. Generating 512 completions took 58.8 s for Llama-3B (two batches of 256) versus 11.6 s for MambaInLlama-3B, a **5.1x** speedup — [arXiv 2502.20339](https://arxiv.org/html/2502.20339)
- (2025) The M1 paper says decoding is memory-bound, so lower memory traffic turns directly into speed. It names **Transformer KV-cache overhead at large batch sizes as the main bottleneck for RL generation**. Citing DeepScaleR profiling, it estimates that generation takes more than **3x** the actor-update time in reasoning RL — [arXiv 2504.10449 (HTML)](https://arxiv.org/html/2504.10449)
- (2025) Compute side: MiniMax-M1 says that at 64K generated tokens it uses "less than 50%" of DeepSeek-R1's FLOPs, and "approximately 25%" at 100K tokens. The cause is that softmax-attention cost grows quadratically while lightning attention grows linearly — [arXiv 2506.13585 (HTML)](https://arxiv.org/html/2506.13585)
- (2025) NVIDIA benchmarks its reasoning hybrids in exactly the long-CoT regime: **128 input tokens and 32K output tokens** on 2x H100 in BF16. There, Nemotron-H-47B-Reasoning has close to **4x** the throughput of the Transformer Llama-Nemotron Super 49B — [NVIDIA blog: Nemotron-H Reasoning](https://developer.nvidia.com/blog/nemotron-h-reasoning-enabling-throughput-gains-with-no-compromises)
- (2025) Nemotron 3 white paper: self-attention layers must attend over a KV cache that grows during generation, so the models interleave MoE layers with cheaper Mamba-2 layers and keep only a few attention layers — [Nemotron 3 white paper, arXiv 2512.20856](https://arxiv.org/html/2512.20856v1) (UNVERIFIED in detail: summary from a search snippet)
- (2026) Scale of the KV cache at 1M context: vLLM estimates about **83.9 GiB of bf16 KV cache per sequence** for a 61-layer DeepSeek-V3.2-style stack at 1M tokens, versus about 9.62 GiB for DeepSeek-V4's compressed design — [vLLM blog: DeepSeek V4](https://vllm.ai/blog/deepseek-v4) (UNVERIFIED: from a search snippet)
- (2026) The Mamba-3 authors put inference efficiency at the center of design because "scaling inference-time compute" has become a key driver of LLM performance. They also note that prior linear models' theoretical efficiency is often "hardware-inefficient in practice" — [arXiv 2603.15569](https://arxiv.org/abs/2603.15569)

### Inferences
- Per-sequence KV size is about 2 × n_layers × n_kv_heads × d_head × bytes × T. So for a fixed GPU memory, the feasible batch size falls roughly as 1/T. Long CoT therefore loses throughput twice: each step is slower, and fewer sequences fit. This is standard arithmetic, not a cited source.
- SSM and linear-attention layers carry a fixed-size state. Replacing about 75–92% of attention layers (3:1 to 7:1 ratios, or about 8% attention in Nemotron) shrinks the KV cache roughly in proportion, which is the main source of the 3–6x speedups reported below.
- The advantage grows with generation length and batch size. That is why it matters most for RL rollouts, best-of-N, and self-consistency, which are exactly the workloads reasoning models depend on.

### Gaps
- I did not find a single primary source that tabulates KV-cache GB against CoT length for a standard reasoning model such as R1 at 32K/64K/128K. The figures above are indirect (OOM points, FLOPs ratios, vLLM's 1M estimate).

---

## 2. "Thinking Slow, Fast" (arXiv 2502.20339): distilling Transformers into Mamba (2025)

### Takeaway
The paper distills Llama-3.2 1B/3B into pure Mamba (Llamba) and hybrid (MambaInLlama) students using about 8B tokens. The students lose some zero-shot accuracy but generate up to 4–5x faster, so under a fixed **wall-clock** budget they reach the same coverage in about half the teacher's time and dominate most of the accuracy Pareto front.

### Cited Findings
- Title: "Thinking Slow, Fast: Scaling Inference Compute with Distilled Reasoners". Authors: Daniele Paliotta, Junxiong Wang, Matteo Pagliardini, Kevin Y. Li, Aviv Bick, J. Zico Kolter, Albert Gu, François Fleuret, Tri Dao. Submitted 27 Feb 2025 (v1) — [arXiv 2502.20339](https://arxiv.org/abs/2502.20339)
- Research question: can lower-complexity models use their higher generation throughput to beat similarly sized Transformers under a fixed compute budget? No strong subquadratic reasoners existed yet, so the authors distilled pure and hybrid Mamba models from pretrained Transformers, "trained on only 8 billion tokens" — [arXiv 2502.20339](https://arxiv.org/abs/2502.20339)
- Teachers: Llama 3.2 1B-Instruct and 3B-Instruct. Students:
  - Llamba-1B: pure Mamba, 16 layers, state size 64.
  - Llamba-4B: 28 layers, state size 128.
  - MambaInLlama-1B: 4 of 16 layers are attention.
  - MambaInLlama-3B: 6 of 26 layers are attention, SSM state size 16 — [arXiv 2502.20339 (HTML)](https://arxiv.org/html/2502.20339)
- Data:
  - Llamba distillation: 8B tokens, of which 4B are FineMath-4+ (stages 1–2) and 4B are OpenMathInstruct-2 (stage 3).
  - MambaInLlama distillation: 8B tokens of OpenMathInstruct-2.
  - SFT: two more epochs on 8B OpenMathInstruct-2 tokens — [arXiv 2502.20339 (HTML)](https://arxiv.org/html/2502.20339)
- Throughput (single H100, 512-token prompt, 512 generated tokens, prefill excluded): up to **3.7x** faster than Llama-1B and up to **4.2x** faster than Llama-3B. MambaInLlama is slightly faster than Llamba. The 5.1x figure at 512 completions is in section 1 — [arXiv 2502.20339 (HTML)](https://arxiv.org/html/2502.20339)
- Results on MATH-500 and GSM8K:
  - Coverage per sample count is close to the teacher's, with a small drop.
  - Under time budgets, the distilled models **reach the same coverage in nearly half the teacher's time**.
  - Under fixed time budgets, distilled models hold most of the accuracy Pareto front, though Llama is better at large budgets.
  - MambaInLlama-3B beats Llama-1B on accuracy at comparable inference time — [arXiv 2502.20339 (HTML)](https://arxiv.org/html/2502.20339)
- Stated weaknesses:
  - Distillation lowers zero-shot quality.
  - Results are very sensitive to the distillation data: switching to OpenHermes-2.5 dropped MATH acc@1 by more than 10 points.
  - Speed tests used short sequences.
  - Transformers have had more inference-stack optimization.
  - Accuracy lags coverage, so better reward models or verifiers are needed — [arXiv 2502.20339 (HTML)](https://arxiv.org/html/2502.20339)

### Inferences
- The key metric shift is from "accuracy per sample" to "accuracy or coverage per second". Recurrent models lose a little on the first but win on the second when inference uses many samples, as in best-of-N or majority voting.

### Gaps
- The abstract gives no headline coverage numbers; exact per-budget values are only in the paper's figures. Llamba-4B's teacher is listed ambiguously (only 1B and 3B teachers are named).

---

## 3. M1 (arXiv 2504.10449): hybrid Mamba reasoning model (2025)

### Takeaway
M1-3B is a 6-attention / 22-Mamba hybrid distilled from Llama-3.2-3B, then trained with SFT on about 10B reasoning tokens and with GRPO RL. It matches DeepSeek-R1-Distill-Qwen-1.5B on AIME and MATH, and decodes about 3x faster than a same-size Transformer at large batch. Under fixed time budgets with self-consistency it gets higher accuracy.

### Cited Findings
- Title: "M1: Towards Scalable Test-Time Compute with Mamba Reasoning Models". Authors: Junxiong Wang, Wen-Ding Li, Daniele Paliotta, Daniel Ritter, Alexander M. Rush, Tri Dao. v1 14 Apr 2025; v3 9 Sep 2025 — [arXiv 2504.10449](https://arxiv.org/abs/2504.10449)
- Architecture: M1-3B distilled from Llama-3.2-3B-Instruct, 28 layers = **6 attention + 22 Mamba**, SSM state size 16 — [arXiv 2504.10449 (HTML)](https://arxiv.org/html/2504.10449)
- Pipeline:
  - MambaInLlama-style distillation with reverse KL.
  - SFT on OpenMathInstruct-2 (2 epochs).
  - SFT on about **10B reasoning tokens** (OpenR1-Math-220k, OpenThoughts-114k-math, ServiceNow R1-Distill, Magpie-Reasoning-250K), max length 24,576.
  - **GRPO** RL without KL and with an entropy bonus, max generation length 32K, 50 steps.
  - Total under 50B tokens — [arXiv 2504.10449 (HTML)](https://arxiv.org/html/2504.10449)
- Pass@1, M1-3B vs R1-Distill-Qwen-1.5B: AIME25 23.5 vs 23.0; AIME24 28.9 vs 28.8; MATH500 82.1 vs 82.8; AMC23 62.8 vs 62.9; OlympiadBench 47.3 vs 43.3 — [arXiv 2504.10449 (HTML)](https://arxiv.org/html/2504.10449)
- Stage ablation (MATH500 / AIME24):
  - Distill only: 38 / 0
  - + MATH SFT: 45 / 0
  - + reasoning SFT: 74 / 22
  - + RL: 82 / 28
- RL with max length 4096 gives under 10% on AIME25; max length 24K gives about 23%. Long traces are necessary — [arXiv 2504.10449 (HTML)](https://arxiv.org/html/2504.10449)
- Speed (single H100, vLLM 0.6.3, prompt 256, decode 4096, batch 8–512):
  - About **3x** faster than Llama-3.2-3B at batch 512.
  - At batch 128 the speedup grows with generation length, from at least 2x up to 2.64x.
  - At the optimal batch, 15,169 tok/s versus 7,263 tok/s for R1-Distill-Qwen-1.5B, a model half M1's size — [arXiv 2504.10449 (HTML)](https://arxiv.org/html/2504.10449)
- Under a fixed generation-time budget with self-consistency, M1 beats R1-distilled Transformers on AIME25. For single long generations it has higher accuracy per unit time at 4 of 5 tested lengths — [arXiv 2504.10449](https://arxiv.org/abs/2504.10449)
- Caveat: the hybrid's attention layers did not use vLLM's attention optimizations, so the speedup may grow with better integration — [arXiv 2504.10449 (HTML)](https://arxiv.org/html/2504.10449)

### Inferences
- The recipe (distill → large reasoning SFT → RL) shows that recurrent backbones can absorb R1-style long-CoT behaviour cheaply (under 50B tokens). Most of the reasoning capability comes from the reasoning SFT stage, not from distillation.

### Gaps
- No results at larger scale (above 3B) or on code or agentic tasks.

---

## 4. MiniMax-M1 (arXiv 2506.13585), and why MiniMax-M2 went back to full attention (2025)

### Takeaway
MiniMax-M1 (June 2025) was the first open-weight large hybrid-attention reasoning model: 7 lightning-attention blocks per softmax block, 456B/45.9B MoE, 1M context, 40K/80K thinking budgets, about 25% of R1's FLOPs at 100K generated tokens, and $534.7K of RL using CISPO. Four months later, MiniMax-M2 (Oct 2025) used **full attention**. The team said the hybrids had "clear deficits in complex, multi-hop reasoning" at scale, plus problems with precision, infrastructure and evaluation.

### Cited Findings
- MiniMax-M1, submitted 16 Jun 2025:
  - 456B total / 45.9B active parameters, 32 experts, built on MiniMax-Text-01.
  - Native **1M context**, which the authors say is 8x DeepSeek-R1's.
  - A softmax attention block after every **seven lightning (linear) attention blocks** — [arXiv 2506.13585](https://arxiv.org/abs/2506.13585); [HTML](https://arxiv.org/html/2506.13585)
- Thinking budgets: MiniMax-M1-40k and -80k (maximum generation length). The 40K model is an intermediate checkpoint of the 80K run — [arXiv 2506.13585](https://arxiv.org/abs/2506.13585)
- FLOPs relative to DeepSeek-R1: "less than 50%" at 64K generation, "approximately 25%" at 100K — [arXiv 2506.13585 (HTML)](https://arxiv.org/html/2506.13585)
- CISPO:
  - Clips importance-sampling weights instead of token updates, so all tokens contribute gradients.
  - In a Qwen2.5-32B controlled study it matches DAPO in **50% of the steps** (2x).
  - The authors note a slight bias from weight clipping — [arXiv 2506.13585 (HTML)](https://arxiv.org/html/2506.13585)
- RL cost: full RL on **512 H800 GPUs for 3 weeks, $534,700** rental — [arXiv 2506.13585](https://arxiv.org/abs/2506.13585)
- M1-80k scores: AIME 2024 86.0, AIME 2025 76.9, LiveCodeBench 65.0, SWE-bench Verified 56.0 — [arXiv 2506.13585 (HTML)](https://arxiv.org/html/2506.13585)
- RL issues specific to the hybrid:
  - Training and inference kernels gave mismatched token probabilities. The cause was high-magnitude activations in the LM head, fixed by computing that layer in FP32. Train/infer probability correlation rose from about 0.9x to 0.99x. The issue did not appear in smaller dense softmax models.
  - "Pattern collapse" during length extension — [arXiv 2506.13585 (HTML)](https://arxiv.org/html/2506.13585)
- MiniMax blog "Why Did M2 End Up as a Full Attention Model?" (29 Oct 2025, on behalf of M2 pretraining lead Haohai Sun):
  - Hybrid Lightning-Attention models matched full attention on MMLU, BBH and MATH, but at larger scale "the model had clear deficits in complex, multi-hop reasoning tasks". Proxy metrics later brought the hybrid to parity, but it is unclear whether those hold at scale.
  - Converting a pretrained model to hybrid sliding-window attention (SWA) degraded with context length. Retrieval and induction heads form early in pretraining, and "CPT can hardly adjust those patterns afterwards".
  - Benchmarks are a "leaky abstraction", and small-scale results did not predict large-scale behaviour.
  - Linear attention is "far more sensitive to numerical precision". Prefix caching and speculative decoding with linear backbones are unsolved in production.
  - They would revisit efficient attention as context scaling matters more, GPU compute growth slows, and data, evaluation and infrastructure improve — [MiniMax news](https://www.minimax.io/news/why-did-m2-end-up-as-a-full-attention-model); mirror on [Hugging Face blog](https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model)
- (2026) MiniMax-M2 series technical report: M2 has 229.9B total / 9.8B active parameters. Submitted 26 May 2026, v2 30 Jul 2026 — [arXiv 2605.26494](https://arxiv.org/abs/2605.26494)
- (2026) According to Sebastian Raschka's notes on that report, its SWA-hybrid vs full-attention ablation found:
  - The hybrid was better on IFBench and two agent evaluations.
  - Full attention was better on GPQA-Diamond, SWE-bench Verified and Terminal-Bench.
  - The largest gap was 128K RULER common-word extraction: **90 (full) vs 72 (SWA hybrid)** — [Raschka, MiniMax M2 tech report notes](https://www.sebastianraschka.com/blog/2026/minimax-m2-technical-report.html) (UNVERIFIED: secondary source; I did not read the report body)

### Inferences
- MiniMax's history is the clearest public example of both sides of the argument. The hybrid wins on FLOPs and memory for long traces. Hard-to-measure losses in multi-hop reasoning and retrieval, plus RL numerics and serving infrastructure, can outweigh that at frontier scale. MiniMax then moved to sparse attention (MSA) in M3 rather than back to linear attention (section 8).

### Gaps
- MiniMax did not publish the multi-hop evaluation numbers behind the "clear deficits" claim.

---

## 5. NVIDIA hybrid reasoning models (Nemotron-H Reasoning, Nemotron Nano 2, Nemotron 3)

### Takeaway
NVIDIA has kept the hybrid design for reasoning models. About 8% of layers are attention and the rest are Mamba-2 (plus MLP/MoE). The reported gains are 3–6x throughput over same-class Transformers on long-output reasoning workloads at comparable accuracy, and the line now runs from 9B (Nano 2) to 550B (Nemotron 3 Ultra).

### Cited Findings
- (2025) Base architecture paper: Nemotron-H, "A Family of Accurate and Efficient Hybrid Mamba-Transformer Models" — [arXiv 2504.03624](https://arxiv.org/abs/2504.03624v1)
- (2025) Nemotron-H-47B-Reasoning-128K and Nemotron-H-8B-Reasoning-128K:
  - About 8% of layers are self-attention, evenly spread through the model.
  - Reasoning on/off is selected through the chat template, with near 100% mode control.
  - The 47B has close to **4x** the throughput of Llama-Nemotron Super 49B V1.0 at 128 input / 32K output tokens on 2x H100 BF16, with comparable or better accuracy. NVIDIA's own comparison puts Qwen3 slightly ahead on average.
  - The 47B was compressed from the 56B model with MiniPuzzle — [NVIDIA blog](https://developer.nvidia.com/blog/nemotron-h-reasoning-enabling-throughput-gains-with-no-compromises)
- (2025) NVIDIA Nemotron Nano 2, "An Accurate and Efficient Hybrid Mamba-Transformer Reasoning Model" (v4 submitted 2 Sep 2025):
  - The 12B base has 62 layers: **6 attention, 28 Mamba-2, 28 FFN**. Pretrained on 20T tokens with FP8.
  - The released model is the compressed Nemotron-Nano-9B-v2.
  - Matches or beats Qwen3-8B on reasoning benchmarks with **up to 6.3x** throughput. The 6x headline is for 8K input / 16K output on a single A10G in bf16.
  - Targets 128K-context inference on one A10G (22 GiB) — [arXiv 2508.14444](https://arxiv.org/abs/2508.14444v4); [NVIDIA ADLR page](https://research.nvidia.com/labs/adlr/NVIDIA-Nemotron-Nano-2)
- (Dec 2025) Nemotron 3 Nano 30B-A3B, "Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning", submitted 23 Dec 2025:
  - Pretrained on 25T tokens, then SFT and large-scale RL.
  - **Up to 3.3x** the throughput of GPT-OSS-20B and Qwen3-30B-A3B-Thinking-2507, with higher accuracy.
  - Up to 1M context — [arXiv 2512.20848](https://arxiv.org/abs/2512.20848)
  - SFT includes reasoning-budget control, reasoning on/off, and tool-integrated reasoning — [Nemotron 3 Nano tech report PDF](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf) (UNVERIFIED: search snippet)
- (Dec 2025) Nemotron 3 white paper, "NVIDIA Nemotron 3: Efficient and Open Intelligence" — [arXiv 2512.20856](https://arxiv.org/abs/2512.20856)
- (2026) Nemotron 3 Super, 120B-A12B hybrid Mamba-Transformer with LatentMoE, report dated 11 Mar 2026 — [Super tech report PDF](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf) (UNVERIFIED: search snippet only)
- (2026) Nemotron 3 Ultra, about 550B total / 55B active hybrid Mamba-Attention with LatentMoE, report dated 4 Jun 2026 — [Ultra tech report PDF](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf) (UNVERIFIED: search snippet only; no arXiv ID found)

### Inferences
- NVIDIA's benchmarks are deliberately set at long-output reasoning settings (16K–32K output), which is where hybrid advantages are largest. Throughput gains at short outputs would be smaller.

### Gaps
- I did not find arXiv IDs or verified benchmark numbers for Nemotron 3 Super and Ultra.

---

## 6. Qwen3-Next / Qwen3.5 (Gated DeltaNet 3:1), Kimi Linear, Kimi K3, Mamba-3

### Takeaway
Gated-DeltaNet-style hybrids at a 3:1 linear-to-full ratio became mainstream in Qwen3-Next (2025), Kimi Linear (2025), Qwen3.5 (Feb 2026) and Kimi K3 (Jul 2026). Kimi Linear is the strongest primary evidence that a well-designed hybrid can **match or beat** full attention on RL reasoning curves while cutting KV cache by 75% and 1M-context decode time by about 6x. Mamba-3 is an SSM-layer improvement driven by decode efficiency, not a reasoning model.

### Cited Findings
- (Sep 2025) Qwen3-Next-80B-A3B-Thinking:
  - 48 layers in 12 blocks of [3x (Gated DeltaNet + MoE) → 1x (Gated Attention + MoE)].
  - 512 experts, 10 active.
  - Native 262,144-token context, extensible to about 1.01M — [HF model card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking); [FP8 card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking-FP8)
- Qwen3-Next throughput claim: more than **10x** inference throughput beyond 32K context versus Qwen3-32B (decode about 4x at 4K). The HF card attaches this claim to the Base model; I found no separate throughput benchmark for the Thinking variant — [Alibaba Cloud blog](https://www.alibabacloud.com/blog/602580); [HF card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking)
- (2026) Qwen3.5:
  - Qwen3.5-397B-A17B released 16 Feb 2026 (Apache-2.0).
  - Smaller sizes (27B, 35B-A3B, 122B-A10B; also 0.8B–9B) released 24 Feb 2026.
  - Hybrid Gated DeltaNet + gated full attention at about **3:1** (flagship reportedly 45 DeltaNet + 15 attention layers) — [Qwen blog: Qwen3.5](https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894); [mlabonne HF blog](https://huggingface.co/blog/mlabonne/qwen35); [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-5-397b/)
  - UNVERIFIED: the exact layer counts and the hybrid thinking/non-thinking modes come from secondary sources. I found no dedicated Qwen3.5 "Thinking-only" model or reasoning-efficiency benchmark.
- (Oct 2025) Kimi Linear: "An Expressive, Efficient Attention Architecture". Submitted 30 Oct 2025, v2 1 Nov 2025 — [arXiv 2510.26692](https://arxiv.org/abs/2510.26692)
  - Architecture: Kimi Delta Attention (KDA) extends Gated DeltaNet with finer-grained (channel-wise) gating. Layers are a **3:1 KDA:MLA** hybrid, and the MLA layers use **NoPE**. 48B total / 3B active. In the ablation, 3:1 gave the best validation perplexity and 7:1 was worse — [arXiv 2510.26692 (HTML)](https://arxiv.org/html/2510.26692)
  - Efficiency: KV cache down up to **75%**. **6.3x faster TPOT at 1M tokens** (1.84 ms vs 11.48 ms) and about 2.9x faster prefill than MLA — [HTML](https://arxiv.org/html/2510.26692)
  - Reasoning: Kimi Linear@1.4T beats MLA@1.4T on RL training accuracy, with a gap that widens over RL, and has faster-rising MATH500 and AIME 2025 curves. After SFT: AIME 2025 21.3 vs 20.6, HMMT 2025 12.5 vs 11.3. About 1.16x compute efficiency in scaling laws — [HTML](https://arxiv.org/html/2510.26692)
  - Retrieval: RULER@128K 84.3 vs MLA 81.3; MRCR 29.6 vs 22.6. MLA is still better on LongBench V2 (36.1 vs 35.0) and Frames (60.5 vs 58.8) — [HTML](https://arxiv.org/html/2510.26692)
- (Jul 2026) Kimi K3: "Open Frontier Intelligence". Submitted 27 Jul 2026, v2 7 Aug 2026 — [arXiv 2607.24653](https://arxiv.org/abs/2607.24653)
  - 2.8T total / 104B active MoE with Stable LatentMoE (16 of 896 experts), native vision, 1M context — [arXiv 2607.24653](https://arxiv.org/abs/2607.24653)
  - Architecture: a **3:1 KDA : Gated MLA (NoPE)** hybrid, 69 KDA + 24 MLA = 93 layers, plus Attention Residuals. NoPE lets it extrapolate to 1M without YaRN — [arXiv 2607.24653 (HTML)](https://arxiv.org/html/2607.24653)
  - Efficiency: claims about **2.5x** overall scaling efficiency versus Kimi K2 — [arXiv 2607.24653](https://arxiv.org/abs/2607.24653)
  - Reasoning: low/high/max reasoning-effort levels consolidated through multi-teacher on-policy distillation. Per-problem token budgets limit overthinking. Million-token agentic RL uses partial rollouts and KDA state-aware prefix caching — [HTML](https://arxiv.org/html/2607.24653)
  - The abstract says it trails the proprietary Claude Fable 5 and GPT-5.6 Sol overall — [arXiv 2607.24653](https://arxiv.org/abs/2607.24653)
  - I found no KV-cache or decode-throughput numbers in the portion of the paper I read.
- (Mar 2026) Mamba-3: "Improved Sequence Modeling using State Space Principles". Lahoti, Li, Chen, Wang, Bick, Kolter, Dao, Gu. Submitted 16 Mar 2026, ICLR 2026 — [arXiv 2603.15569](https://arxiv.org/abs/2603.15569)
  - Explicitly "inference-first" design.
  - The MIMO formulation improves quality "without increasing decode latency".
  - Matches Mamba-2 perplexity with **half the state size**.
  - Gains on retrieval and state-tracking tasks.
  - The abstract makes no direct reasoning-model claims.

### Inferences
- Several labs (Qwen, Moonshot, and Kimi Linear's ablation) independently arrived at about 3:1 linear:full with NoPE or gated full-attention layers. This looks like the current consensus for keeping retrieval and reasoning quality while capturing most of the KV savings. NVIDIA goes further, to about 8% attention, with Mamba-2.
- Kimi Linear's RL curves directly counter the MiniMax M2 concern, but at a much smaller scale (3B active). Kimi K3 is the first frontier-scale test of the approach.

### Gaps
- I found no independent (non-vendor) measurement of end-to-end long-CoT latency for Qwen3.5 or Kimi K3. Mamba-3 has not been reported inside a released reasoning model.

---

## 7. Weaknesses: do SSM/hybrid reasoners lose accuracy on long multi-step reasoning or retrieval, and what are the fixes?

### Takeaway
Yes, the failure modes are documented. Pure or low-attention models are weak at precise retrieval and induction. MiniMax saw multi-hop-reasoning deficits at scale. CoT fine-tuning itself can wreck long-range recall in hybrids. Precision and kernel mismatch can destabilise RL. Standard fixes:
- Keep some full-attention layers (3:1 to 7:1, or about 8%).
- Use more expressive linear layers (delta rule, fine-grained gates).
- Use NoPE on the global layers.
- Run critical layers in FP32.
- Distill from strong teachers.
- Restore the QK projections after SFT.

### Cited Findings
- Retrieval heads are what make CoT and long-context factuality work. When that paper was written, no linear or SSM architecture passed needle-in-a-haystack — [arXiv 2404.15574](https://arxiv.org/abs/2404.15574)
- A systematic study of linear attention inside hybrids recommends HGRN-2 or GatedDeltaNet with a **linear:full ratio between 3:1 and 6:1** to reach Transformer-level recall — [arXiv 2507.06457](https://arxiv.org/abs/2507.06457) (summary from search snippet)
- MiniMax: hybrid lightning attention showed "clear deficits in complex, multi-hop reasoning" at scale. Retrieval and induction heads form early in pretraining and are hard to retrofit with CPT — [MiniMax blog](https://www.minimax.io/news/why-did-m2-end-up-as-a-full-attention-model)
- (2026) "Attention Amnesia in Hybrid LLMs: When CoT Fine-Tuning Breaks Long-Range Recall, and How to Fix It" (Zhou et al.; v1 9 Jun 2026; EMNLP 2026):
  - CoT SFT degrades long-context recall in hybrid linear-attention models (HypeNet, Jet-Nemotron). HypeNet-9B NIAH-S2@256K fell from **67.2% to 9.4%**.
  - The cause is attention gradients biased toward short-range patterns, which disrupt W_Q and W_K.
  - Fix: **QK-Restore** (training-free) reverts W_Q and W_K to their pre-SFT values. On HypeNet-5B, S3@256K went from 65.4% to 76.4% with reasoning maintained — [arXiv 2606.11052](https://arxiv.org/abs/2606.11052)
- Distillation weaknesses: zero-shot drop, high sensitivity to distillation data (more than 10 points on MATH), and accuracy lagging coverage — [arXiv 2502.20339](https://arxiv.org/html/2502.20339). M1 rejected Qwen2.5-1.5B as a distillation target because of high cross-entropy (above 1.8 vs about 0.5 for Llama) — [arXiv 2504.10449](https://arxiv.org/html/2504.10449)
- RL numerics: MiniMax-M1 needed the FP32 LM head to align training and inference probabilities — [arXiv 2506.13585](https://arxiv.org/html/2506.13585). Kimi K3 keeps attention output in FP32 during training and bounds KDA log-decay — [arXiv 2607.24653](https://arxiv.org/html/2607.24653)
- Mixed evidence from Kimi Linear: the hybrid beats MLA on RULER and MRCR but loses on LongBench V2 and Frames — [arXiv 2510.26692](https://arxiv.org/html/2510.26692)
- (2026) Other recent papers in this space: HydraHead (expressivity collapse of linear attention for high-precision retrieval in reasoning) — [arXiv 2606.20097](https://arxiv.org/abs/2606.20097); "Every Attention Matters" hybrid for long-context reasoning — [arXiv 2510.19338](https://arxiv.org/abs/2510.19338); LISA, linear-indexed sparse attention for long-context reasoning — [arXiv 2607.19358](https://arxiv.org/abs/2607.19358) (all three UNVERIFIED: titles and snippets only)

### Inferences
- The weakness is mainly in precise retrieval and binding over long contexts (multi-hop, needle-style). Pure in-trace math reasoning is less affected, which is why math benchmarks such as MATH and AIME look fine for M1 and Kimi Linear while MiniMax saw problems on harder multi-hop and agentic tasks.

### Gaps
- I found no controlled study comparing hybrid vs full attention on very long reasoning traces (above 64K tokens of the model's own CoT) at frontier scale.

---

## 8. 2026 developments and trend: hybrid linear vs sparse attention as routes to cheap long reasoning

### Takeaway
2026 has two camps. (a) Hybrid linear/SSM: Qwen3.5, Kimi K3, Nemotron 3 Super and Ultra, and Mamba-3 at the layer level. (b) Sparse attention that keeps exact softmax over selected tokens or blocks: DeepSeek V3.2 DSA (late 2025), DeepSeek-V4 CSA/HCA (Apr 2026), and MiniMax M3 MSA (mid-2026). The sparse camp explicitly avoids the retrieval and precision risks MiniMax cited for linear attention, while still cutting KV cache and FLOPs by about 10x at 1M tokens.

### Cited Findings
- (Sep 2025) DeepSeek-V3.2-Exp introduced DeepSeek Sparse Attention (DSA): a "lightning indexer" plus fine-grained top-k token selection (top 2,048 tokens per one analysis), built on V3.1-Terminus. API prices were cut by about half in long-context use — [DeepSeek news](https://api-docs.deepseek.com/news/news250929). GLM-5 estimates DSA cuts attention compute by about 1.5–2x on long sequences — [arXiv 2602.15763](https://arxiv.org/abs/2602.15763) (UNVERIFIED: snippet)
- (Apr 2026) DeepSeek-V4, "Towards Highly Efficient Million-Token Context Intelligence":
  - Compressed Sparse Attention (4:1 KV compression + DSA top-k) and Heavily Compressed Attention (128:1, dense), plus a 128-token sliding window.
  - At 1M tokens, V4-Pro uses about **27% of V3.2's per-token FLOPs and 10% of its KV cache**; V4-Flash about 10% and 7%.
  - MRCR 8-needle: 0.59 at 1M — [arXiv 2606.19348](https://arxiv.org/abs/2606.19348); [HF blog](https://huggingface.co/blog/deepseekv4); [vLLM blog](https://vllm.ai/blog/deepseek-v4) (UNVERIFIED: from search snippets. The preview was dated 24 Apr 2026 on the DeepSeek news index, while the arXiv ID 2606 suggests a June posting.)
- (2026) MiniMax Sparse Attention (MSA), used in MiniMax-M3:
  - GQA-based block-sparse attention: an index branch picks blocks, then exact attention runs on them.
  - Claims parity with GQA at 109B, **28.4x** less per-token attention compute at 1M, and 14.2x prefill / 7.6x decode speedups on H800 — [arXiv 2606.13392](https://arxiv.org/abs/2606.13392)
  - M3: 428B / 22B-active VLM, 1M context. The card claims 9x prefill and 15x decode vs M2 at 1M — [HF model card](https://huggingface.co/MiniMaxAI/MiniMax-M3)
  - UNVERIFIED: from search snippets and NVIDIA docs; vendor-reported.
- (2026) Hybrid-camp releases this year: Qwen3.5 (Feb), Nemotron 3 Super (Mar), Nemotron 3 Ultra (Jun), Kimi K3 (Jul) — sources in sections 5 and 6.

### Inferences
- MiniMax's path (linear hybrid in M1 → full attention in M2 → block-sparse in M3) and DeepSeek's (DSA → CSA/HCA) suggest that labs focused on frontier agentic and long-reasoning quality prefer sparse exact attention. Qwen, Moonshot and NVIDIA bet on 3:1 linear hybrids (or about 8% attention), backed by large KV savings and their own reported parity or wins.
- The two routes are not exclusive. Kimi K3 combines KDA with MLA, and DeepSeek-V4 combines sliding-window attention with compressed sparse attention. Making the long-trace KV cache small while keeping some exact global retrieval path is the common goal.

### Gaps
- I found no head-to-head (same data, same scale) comparison of sparse vs linear-hybrid attention on long-CoT reasoning. DeepSeek-V4 and MiniMax-M3 details were not read in the primary PDFs.
