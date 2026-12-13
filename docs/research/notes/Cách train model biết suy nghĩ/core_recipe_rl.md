# Core training recipe of "thinking" LLMs (<think>...</think>): R1, k1.5, Qwen3, GRPO family, rewards, reproductions

Scope note: research done 2026-12-13. Primary sources (arXiv abs/HTML pages, official Hugging Face model cards, GitHub) were fetched directly unless marked otherwise. Items marked UNVERIFIED come from memory or secondary sources and were not confirmed against the primary text in this session.

---

## 1. How the <think> format works mechanically

### Takeaway
"Thinking" is not a separate module: the model simply generates ordinary tokens between `<think>` and `</think>` and then the answer, all in one autoregressive pass. The model decides when to stop thinking by sampling the `</think>` token (learned via SFT/RL); the chat template, serving layer and UI split the output at `</think>` and hide or collapse the thinking part. Budgets are enforced externally by forcibly inserting `</think>`.

### Cited Findings
- DeepSeek-R1-Zero training template (Table 1 of R1 paper), verbatim structure: "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. ... The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively ... User: prompt. Assistant:" — the template was deliberately minimal (only enforces structure, no content bias) — [DeepSeek-R1, arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
- The R1-Zero format reward checks that reasoning is placed inside the think tags; it is rule-based, not a neural model — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
- DeepSeek-R1 model card: the model "sometimes" bypasses thinking (emits an empty think block), so DeepSeek recommends to "enforce the model to initiate its response with `<think>\n`" at the beginning of every output (i.e., prefill `<think>` in the template); also temperature 0.5–0.7 (0.6 recommended), no system prompt, math prompt asking for step-by-step reasoning with the final answer in `\boxed{}` — [HF: deepseek-ai/DeepSeek-R1](https://huggingface.co/deepseek-ai/DeepSeek-R1)
- Hugging Face Open-R1 notes that the DeepSeek distilled chat template omits reasoning content and prefills `<think>`, which can interfere with format rewards when you do RL on top, and recommends overriding the template — [github.com/huggingface/open-r1](https://github.com/huggingface/open-r1)
- Qwen3 mechanics (official model card): `tokenizer.apply_chat_template(..., enable_thinking=True|False)` (default True). With False, no think content is generated. Token ID **151668 = `</think>`**; the reference code finds the last occurrence of 151668 in the output IDs and splits there: everything before = thinking content, after = final content (if absent, whole output is content) — [HF: Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
- Qwen3 soft switches: adding `/think` or `/no_think` to user or system message toggles per turn; the latest instruction wins; they only work when `enable_thinking=True`, in which case a `<think>` block is always emitted, possibly empty — [HF: Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
- Multi-turn: historical assistant turns should contain only the final answer, not the thinking content; the official Jinja2 chat template strips it automatically, frameworks bypassing the template must do it themselves — [HF: Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
- Qwen3 non-thinking mode is implemented by keeping an empty `<think></think>` block in the response, so developers can disable thinking by inserting an empty block into the template — [Qwen3 Technical Report, arXiv 2505.09388](https://arxiv.org/html/2505.09388v1)
- Thinking budget (Qwen3): when thinking reaches a user-defined length, generation is halted and the stop instruction "Considering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>.\n\n" is inserted; the model then answers from its partial reasoning. The report says this ability was not explicitly trained but emerged from Thinking Mode Fusion — [arXiv 2505.09388](https://arxiv.org/html/2505.09388v1)
- Recommended decoding (Qwen3): thinking mode T=0.6, TopP=0.95, TopK=20, MinP=0, "DO NOT use greedy decoding" (endless repetition); non-thinking T=0.7, TopP=0.8; max output 32,768 tokens, 38,912 for hard math/code benchmarks — [HF: Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
- DeepSeek-R1 stage-2 RL judged helpfulness on the final summary only (not the reasoning), while harmlessness was judged on the full response including reasoning — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)

### Inferences
- "Who decides when to stop" = the policy itself, via the probability of `</think>`; RL with only outcome rewards shapes this implicitly (longer thinking when it pays off), length penalties (Kimi, DAPO) shape it explicitly, and budget forcing overrides it at inference.
- UI hiding (e.g., DeepSeek API's separate reasoning field, collapsible "Thinking" panels) is a serving-layer split on `</think>`, consistent with the Qwen split-on-token-151668 code. The DeepSeek API `reasoning_content` field specifically was not fetched in this session (UNVERIFIED detail).
- In R1-Zero `<think>`/`</think>` are plain-text strings in a prompt template; in Qwen3 they are dedicated special tokens in the vocabulary (ID 151668 confirmed for `</think>`). `<think>` = 151667 is UNVERIFIED (inferred as the adjacent ID).

### Gaps
- Did not verify the exact DeepSeek tokenizer token IDs for `<think>`/`</think>` or the exact DeepSeek API response schema.
- Closed models (OpenAI o-series, Gemini, Claude) do not publish their formats; not covered.

---

## 2. DeepSeek-R1 and R1-Zero (arXiv 2501.12948; Nature 2025)

### Takeaway
R1-Zero showed that pure RL (GRPO + rule-based accuracy/format rewards, no SFT) on DeepSeek-V3-Base produces long CoT, self-verification and an "aha moment", raising AIME 2024 pass@1 from 15.6% to 71.0%. R1 fixes R1-Zero's readability/language-mixing problems with a 4-stage pipeline (cold-start SFT -> reasoning RL -> rejection-sampling SFT ~800k -> all-scenario RL). Distilling R1's 800k samples into small Qwen/Llama models beats doing large-scale RL on those small models. Peer-reviewed version published in Nature on 17 Sep 2025.

### Cited Findings
**Identity / dates**
- arXiv 2501.12948, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" (v1 Jan 2025; search results report a v2 dated 4 Jan 2026) — [arXiv abs](https://arxiv.org/abs/2501.12948) (v2 date from search snippet only)
- Nature version: "DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning", Nature 645, 633–638 (2025), published 2025-09-17, DOI 10.1038/s41586-025-09422-z; described as the first major LLM to undergo peer review — [Nature index entry](https://www.nature.com/nature-index/article/10.1038/s41586-025-09422-z); [Scientific American](https://www.scientificamerican.com/article/secrets-of-chinese-ai-model-deepseek-revealed-in-landmark-paper/)
- Nature supplementary disclosed ~US$294,000 for the R1 reasoning-RL training on 512 H800 GPUs (reported as ~80 hours), assuming $2/GPU-hour rental; this excludes the DeepSeek-V3 base pretraining (~$5.6–6M), and DeepSeek acknowledged owning A100s used in preparatory stages — [The Register](https://www.theregister.com/2025/09/19/deepseek_cost_train/); [Heise](https://heise.de/-10661970); [CTV/Reuters](https://www.ctvnews.ca/business/article/chinas-deepseek-says-its-hit-ai-model-cost-just-us294000-to-train/) (secondary sources; Nature article itself was paywalled/redirected)

**R1-Zero**
- Base: DeepSeek-V3-Base; RL algorithm GRPO; no SFT — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
- GRPO as used: drops the critic (normally same size as policy); for each question samples a group of outputs, advantage = (reward − group mean) / group std; PPO-style clipped objective with ε plus KL penalty β to reference policy — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
- Rewards: rule-based accuracy reward (e.g., boxed final answer checked; for LeetCode, compiler/test cases) + format reward (thinking in `<think>` tags). No neural outcome or process reward model because they "may suffer from reward hacking" in large-scale RL and retraining them adds cost/complexity — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
- AIME 2024 pass@1: 15.6% -> 71.0% over RL; cons@64 (majority voting) 86.7% (matching o1-0912 per paper) — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
- Response length: "thinking time" (response length) grows steadily during RL, naturally reaching hundreds to thousands of reasoning tokens; reflection and exploration of alternatives emerge spontaneously — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
- "Aha moment": an intermediate checkpoint re-evaluates its first approach and allocates more thinking time; Table 3 shows "Wait, wait. Wait. That's an aha moment I can flag here." — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
- Drawbacks of R1-Zero: poor readability and language mixing — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)

**R1 four-stage pipeline**
1. Cold start: "thousands" of long-CoT samples to fine-tune DeepSeek-V3-Base (exact count not stated in v1) for readability and a better RL starting point — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
2. Reasoning-oriented RL (GRPO) + **language consistency reward** = proportion of target-language words in the CoT, summed directly with the accuracy reward; ablation shows it slightly reduces benchmark performance but improves readability — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
3. Rejection sampling + SFT: ~600k reasoning samples (from the RL checkpoint, keeping correct ones; some judged by DeepSeek-V3 as generative reward) + ~200k non-reasoning samples (writing, factual QA, self-cognition, translation) = ~800k; fine-tune DeepSeek-V3-Base 2 epochs — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
4. RL for all scenarios: rule-based rewards for math/code/logic, reward models for general data (helpfulness on final summary only; harmlessness on whole response) — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
- Final R1: AIME 2024 pass@1 79.8%, MATH-500 97.3% — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)

**Distillation**
- Students: Qwen2.5-Math-1.5B, Qwen2.5-Math-7B, Qwen2.5-14B, Qwen2.5-32B, Llama-3.1-8B, Llama-3.3-70B-Instruct; trained with SFT only on the 800k R1-curated samples, no RL stage — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
- R1-Distill-Qwen-32B: AIME 2024 72.6% pass@1 (83.3% cons@64), MATH-500 94.3%, GPQA Diamond 62.1%, LiveCodeBench 57.2% — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
- Distillation vs RL on same base: DeepSeek-R1-Zero-Qwen-32B (large-scale RL >10K steps on Qwen-32B-Base): AIME 47.0% (cons@64 60.0%), MATH-500 91.6%, GPQA 55.0%, LiveCodeBench 40.2% — all well below R1-Distill-Qwen-32B. Paper's conclusion: distilling a stronger model into smaller ones gives excellent results while small models relying on large-scale RL need huge compute and may not even match distillation; however, going beyond intelligence boundaries may still need stronger base models + larger-scale RL — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)

**Unsuccessful attempts**
- PRM: hard to define fine-grained steps in general reasoning; hard to judge correctness of intermediate steps (automatic annotation unsatisfactory, manual not scalable); model-based PRM leads to reward hacking and requires retraining — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
- MCTS: token-generation search space is exponentially larger than chess; capping node expansion causes local optima; training a fine-grained value model is very hard, so iterative self-improvement à la AlphaZero did not work — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)

### Inferences
- The minimal "recipe" is: strong base model + verifiable prompts + GRPO-style group-baseline RL + binary correctness reward + format reward + long max length. The other R1 stages are largely about readability, language consistency, generality and safety, not raw reasoning.
- The distillation result is a key practical takeaway for a student with limited compute (relevant to the user's own small-model testbeds): SFT on traces from a strong reasoner is far cheaper and better than RL on a small base.

### Gaps
- The Nature article body (exact GRPO hyperparameters, group size, max length, RL steps, response-length curve numbers) could not be fetched (paywall redirect). The commonly cited ~$294k figure is from secondary press reports of the supplement. Specific Nature-version hyperparameters (e.g., group size 16, lr 3e-6, KL 0.001, max length 32,768 -> 65,536 tokens) are UNVERIFIED.
- Exact cold-start sample count not stated in v1 ("thousands").

---

## 3. Kimi k1.5 (arXiv 2501.12599)

### Takeaway
Released the same week as R1 (22 Jan 2025), Kimi k1.5 reached o1-level long-CoT results with a deliberately simple RL framework (no MCTS, no value function, no PRM), built around scaling RL context to 128k with partial rollouts, a mirror-descent-style policy optimizer, a length penalty, and "long2short" methods that transfer long-CoT skill into short-CoT models.

### Cited Findings
- "Kimi k1.5: Scaling Reinforcement Learning with LLMs", Kimi Team (Moonshot AI), v1 22 Jan 2025, v4 3 Jun 2025; multimodal (text + vision) — [arXiv abs 2501.12599](https://arxiv.org/abs/2501.12599)
- Long-CoT results: AIME 77.5, MATH-500 96.2, Codeforces 94th percentile, MathVista 74.9 (matching o1). Short-CoT (long2short): AIME 60.8, MATH-500 94.6, LiveCodeBench 47.3, claimed up to +550% over GPT-4o / Claude Sonnet 3.5 — [arXiv abs](https://arxiv.org/abs/2501.12599)
- "We scale the context window of RL to 128k" — [arXiv HTML](https://arxiv.org/html/2501.12599v1)
- Partial rollouts: each rollout has a fixed token budget per iteration; unfinished trajectories are saved to a replay buffer and continued next iteration; repeated sequences detected and terminated early (and can be penalized) — [arXiv HTML](https://arxiv.org/html/2501.12599v1)
- Policy optimization: a variant of online policy mirror descent; the current model is the reference each iteration, relative-entropy-regularized objective; k samples per problem with mean reward as baseline; l2 regularization; optimizer reset each iteration — [arXiv HTML](https://arxiv.org/html/2501.12599v1)
- No value network, argued as beneficial: value-based credit assignment would penalize exploratory wrong steps that later recover, whereas outcome-only reward lets the model learn trial-and-error — [arXiv HTML](https://arxiv.org/html/2501.12599v1)
- Length penalty (to curb overthinking): λ = 0.5 − (len(i) − min_len)/(max_len − min_len) over the k samples; correct responses get λ, incorrect get min(0, λ); warmed up (applied after standard training phase) — [arXiv HTML](https://arxiv.org/html/2501.12599v1)
- Curriculum sampling (easy->hard) and prioritized sampling (probability ∝ 1 − success rate) — [arXiv HTML](https://arxiv.org/html/2501.12599v1)
- Long2short methods: (1) model merging (weight averaging long- and short-CoT models); (2) shortest rejection sampling (8 samples, keep shortest correct for SFT); (3) DPO (shortest correct = positive; wrong or ≥1.5× longer correct = negative); (4) long2short RL (apply length penalty, reduce max rollout length). Long2short RL had the best token efficiency; k1.5-short w/ RL: 60.8 AIME 2024 with ~3,272 tokens average — [arXiv HTML](https://arxiv.org/html/2501.12599v1)
- Math reward model: classic value-head RM ~84.4% spot-check accuracy vs chain-of-thought RM ~98.5% (both ~800k training examples); CoT RM used in RL — [arXiv HTML](https://arxiv.org/html/2501.12599v1)
- Code: test cases generated with CYaRon; 50 tests/problem validated against 10 ground-truth submissions; of 1,000 contest problems, 323 entered training — [arXiv HTML](https://arxiv.org/html/2501.12599v1)

### Inferences
- k1.5 and R1 independently converged on: outcome-only reward, no critic, no search, long context. Kimi adds explicit engineering for long rollouts (partial rollouts) and explicit length control, which DeepSeek-R1 does not.
- Kimi's CoT reward model for math is a "generative verifier" — a middle ground between pure rule-based checks and scalar RMs.

### Gaps
- Later Kimi reasoning models (K1.5 successors, K2 Thinking, Nov 2025) were not examined in detail; Kimi K2.5 (2026) is briefly noted in section 8.

---

## 4. Qwen3 Technical Report (arXiv 2505.09388)

### Takeaway
Qwen3 (May 2025) unifies thinking and non-thinking in one model via a 4-stage post-training pipeline for flagship models (long-CoT cold start -> reasoning RL -> thinking-mode fusion -> general RL), exposes `/think` and `/no_think` switches and a thinking budget, and trains small models by strong-to-weak distillation (off-policy then on-policy logit distillation), which beats RL at ~1/10 the GPU hours.

### Cited Findings
- Stage 1 Long-CoT cold start: curated verified math/code/logic/STEM problems; QwQ-32B generates candidates, filtered for correctness, repetition etc.; the team recommends keeping this phase small to leave room for RL — [arXiv 2505.09388](https://arxiv.org/html/2505.09388v1)
- Stage 2 Reasoning RL: GRPO on **3,995 query-verifier pairs**; Qwen3-235B-A22B AIME'24 rises **70.1 -> 85.1 over 170 RL steps** — [arXiv 2505.09388](https://arxiv.org/html/2505.09388v1)
- Stage 3 Thinking Mode Fusion: continual SFT mixing thinking data (rejection-sampled from stage-2 model) with non-thinking data (coding, math, instruction following, translation, etc.); introduces `/think` / `/no_think` flags in the template; non-thinking keeps an empty `<think></think>` — [arXiv 2505.09388](https://arxiv.org/html/2505.09388v1)
- Stage 4 General RL: >20 tasks, rewards from rules, reference-based model judging, and reward models — [arXiv 2505.09388](https://arxiv.org/html/2505.09388v1)
- Thinking budget: halt + inserted stop instruction + `</think>`; emergent from stage 3 (see section 1) — [arXiv 2505.09388](https://arxiv.org/html/2505.09388v1)
- Strong-to-weak distillation for 0.6B, 1.7B, 4B, 8B, 14B dense and 30B-A3B MoE: off-policy phase (teacher outputs in both modes) then on-policy phase (student generates; minimize KL to teacher logits from Qwen3-32B or Qwen3-235B-A22B). Table 21: Qwen3-8B RL 17,920 GPU-hours vs on-policy distillation 1,800 GPU-hours, with distillation scoring better — [arXiv 2505.09388](https://arxiv.org/html/2505.09388v1)
- Trade-off: stages 3–4 slightly lower thinking-mode hard-task scores; Qwen3-32B thinking AIME'24 83.8 -> 81.9 (after stage 3) -> 81.4 (after stage 4); LiveCodeBench v5 68.4 -> 65.7; accepted for versatility — [arXiv 2505.09388](https://arxiv.org/html/2505.09388v1)

### Inferences
- Qwen3's small RL set (≈4k carefully chosen prompts) and only 170 steps show that RL data quality/difficulty selection matters more than volume at the reasoning-RL stage.
- The hybrid thinking model was later partially walked back: Qwen released separate Instruct and Thinking checkpoints in mid-2025 (Qwen3-2507 series) — UNVERIFIED in this session (from memory).

### Gaps
- Qwen3.5/Qwen3.6 (2026) technical reports were not found in searches (see section 8).

---

## 5. RL algorithms: PPO vs GRPO and the 2025 fixes (DAPO, Dr. GRPO, CISPO, GSPO)

### Takeaway
GRPO (DeepSeekMath) removed PPO's critic by using a group-mean baseline, which made large-scale RLVR cheap and became the default. The 2025 variants each patch a specific GRPO failure mode: DAPO (entropy collapse, zero-gradient groups, long-sample weighting, truncation noise), Dr. GRPO (length and difficulty bias from normalization), CISPO (clipping kills gradients of rare "Wait/However" tokens), GSPO (token-level importance ratios unstable, especially for MoE).

### Cited Findings
**PPO -> GRPO**
- DeepSeekMath (arXiv 2402.03300, 5 Feb 2024): 7B model, continued pretraining on 120B math tokens from Common Crawl; MATH 51.7% (60.9% with self-consistency@64); introduces GRPO as "a variant of PPO" that improves math reasoning while reducing PPO's memory usage — [arXiv abs 2402.03300](https://arxiv.org/abs/2402.03300)
- GRPO mechanics (as restated in R1): no critic; group of G outputs per prompt; advantage = (r_i − mean)/std; clipped ratio objective + KL to reference — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)

**DAPO** — "DAPO: An Open-Source LLM Reinforcement Learning System at Scale", arXiv 2503.14476 (v1 18 Mar 2025), ByteDance Seed + Tsinghua AIR + HKU; built on verl, open code and DAPO-Math-17K dataset — [arXiv abs](https://arxiv.org/abs/2503.14476); [arXiv HTML](https://arxiv.org/html/2503.14476v1)
- Clip-Higher: decouple ε_low = 0.2, ε_high = 0.28 -> fixes entropy collapse (lets low-prob tokens grow) — [HTML](https://arxiv.org/html/2503.14476v1)
- Dynamic Sampling: drop prompts whose group is all-correct or all-wrong (zero advantage, zero gradient), keep sampling until batch is full — [HTML](https://arxiv.org/html/2503.14476v1)
- Token-level policy-gradient loss: average over all tokens instead of per-sample-then-batch, so long responses are not under-weighted (prevents unpenalized repetition/gibberish and unhealthy length/entropy growth) — [HTML](https://arxiv.org/html/2503.14476v1)
- Overlong reward shaping: overlong filtering (mask truncated samples) + soft overlong punishment (L_max 16,384, L_cache 4,096, linear penalty to −1) -> reduces reward noise from truncation — [HTML](https://arxiv.org/html/2503.14476v1)
- Removes the KL penalty (long-CoT policy legitimately drifts far from init); reward +1/−1 rule-based — [HTML](https://arxiv.org/html/2503.14476v1)
- Results on Qwen2.5-32B base, AIME 2024 avg@32: naive GRPO 30, DAPO 50, vs DeepSeek-R1-Zero-Qwen-32B 47 using 50% of the training steps — [HTML](https://arxiv.org/html/2503.14476v1)

**Dr. GRPO** — "Understanding R1-Zero-Like Training: A Critical Perspective", Liu et al. (Sea AI Lab / NUS — affiliation UNVERIFIED), arXiv 2503.20783 (v1 26 Mar 2025, v2 6 Oct 2025) — [arXiv abs](https://arxiv.org/abs/2503.20783)
- Bias 1, 1/|o_i| length normalization: among correct answers short ones get bigger per-token updates; among wrong answers long ones are penalized less -> inflates length of incorrect responses — [arXiv HTML v2](https://arxiv.org/html/2503.20783v2)
- Bias 2, std normalization: up-weights questions with near-uniform rewards (too easy or too hard) — [HTML v2](https://arxiv.org/html/2503.20783v2)
- Fix: remove both terms (use a constant such as the generation budget in the masked mean) -> better token efficiency, same accuracy; minimalist recipe with Qwen2.5-Math-7B on MATH level 3–5 reaches 43.3% AIME 2024 in ~27 hours on 8×A100 — [HTML v2](https://arxiv.org/html/2503.20783v2)

**CISPO** — in "MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention", arXiv 2506.13585 (16 Jun 2025); 456B total / 45.9B active MoE, hybrid lightning attention, 1M context, 40K and 80K thinking-budget versions; full RL on 512 H800 for ~3 weeks, $534,700 rental — [arXiv abs](https://arxiv.org/abs/2506.13585)
- Problem: rare reflective tokens ("However", "Wait", "Recheck", "Aha") have high importance ratios and get clipped after the first on-policy update, so they stop contributing gradients in later off-policy updates (they used 16 off-policy rounds per batch); DAPO's clip-higher helped less — [arXiv HTML](https://arxiv.org/html/2506.13585v1)
- Fix: clip the importance-sampling weight (with stop-gradient) instead of dropping token updates, so every token keeps a gradient; no KL; matches DAPO on Qwen2.5-32B zero-RL with 50% of the steps — [arXiv HTML](https://arxiv.org/html/2506.13585v1)
- Side lesson: training-vs-inference kernel probability mismatch blocked reward growth; running the LM head in FP32 raised train/infer probability correlation from ~0.9x to ~0.99x — [arXiv HTML](https://arxiv.org/html/2506.13585v1)

**GSPO** — "Group Sequence Policy Optimization", Zheng, ..., Junyang Lin (Qwen team), arXiv 2507.18071 (v1 24 Jul 2025) — [arXiv abs](https://arxiv.org/abs/2507.18071)
- Replaces token-level importance ratios with a ratio defined from sequence likelihood; clipping, rewarding and optimization done at sequence level; better efficiency than GRPO, stabilizes MoE RL, simplifies RL infra; credited for improvements in the latest Qwen3 models — [arXiv abs](https://arxiv.org/abs/2507.18071)
- The ratio is the length-normalized sequence ratio s_i = (π_θ(y_i|x)/π_old(y_i|x))^(1/|y_i|), and GRPO's token ratios are argued to inject high-variance noise that accumulates over long responses and causes collapse; MoE needed "Routing Replay" under GRPO but not under GSPO — UNVERIFIED (from memory of the paper body; abstract fetched does not include these details)

### Inferences
- One-line map for slides: PPO (critic, GAE) -> GRPO (no critic, group baseline) -> DAPO (exploration + sampling + loss aggregation + length shaping) -> Dr. GRPO (remove normalization biases) -> CISPO (don't kill gradient of rare tokens) -> GSPO (sequence-level ratio for stability/MoE).
- Common trend: dropping the KL penalty, asymmetric/looser clipping, filtering zero-variance groups, and careful handling of length.

### Gaps
- Did not fetch the GSPO full text, so the formula and MoE "routing replay" claim remain UNVERIFIED.
- Dr. GRPO affiliation not shown on abs page.

---

## 6. Reward design: RLVR, format rewards, reward hacking, PRM vs ORM

### Takeaway
Frontier reasoning RL relies on verifiable rewards (exact-match math answers, unit tests for code, rule checkers for logic) plus a format reward; learned reward models are used sparingly (general/chat data, or as generative verifiers) because of reward hacking. Process reward models and MCTS were tried and dropped by DeepSeek; Kimi explicitly avoids them too.

### Cited Findings
- R1: rule-based accuracy + format rewards; neural reward models avoided for reasoning RL because of reward hacking and retraining cost — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
- R1 language-consistency reward (fraction of target-language words in CoT) is an example of a shaping reward that trades a little accuracy for readability — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
- PRM failure reasons (step definition, step correctness judgment, reward hacking); MCTS failure reasons (search space, local optima, value model) — [arXiv 2501.12948v1](https://arxiv.org/html/2501.12948v1)
- Kimi k1.5: no PRM/value/MCTS; CoT reward model (98.5%) beats classic scalar RM (84.4%) as math verifier; auto-generated, validated code tests — [arXiv HTML 2501.12599](https://arxiv.org/html/2501.12599v1)
- DAPO: +1/−1 equivalence-based reward to avoid RM hacking; answers converted to integers for robust checking (DAPO-Math-17K) — [arXiv HTML 2503.14476](https://arxiv.org/html/2503.14476v1)
- MiniMax-M1: correctness + format rewards for math (~50K problems filtered by pass@10 in (0, 0.9)), logic (~53K, 41 task types via SynLogic), competitive programming (30K), SWE sandbox tasks (test pass/fail); generative reward model (5-grade scale) for ~25K general tasks with ground truth, pairwise vs reference for tasks without; GenRMs showed length bias, monitored and recalibrated online — [arXiv HTML 2506.13585](https://arxiv.org/html/2506.13585v1)
- Qwen3 general RL combines rule-based, reference-based model-judge and reward-model signals across >20 tasks — [arXiv 2505.09388](https://arxiv.org/html/2505.09388v1)
- Length-related reward shaping: Kimi length penalty; DAPO soft overlong punishment — [Kimi](https://arxiv.org/html/2501.12599v1); [DAPO](https://arxiv.org/html/2503.14476v1)

### Inferences
- Data filtering by difficulty (MiniMax pass@10 in (0,0.9); DAPO dynamic sampling; Kimi prioritized sampling) is effectively part of reward design: prompts that always succeed or always fail give zero GRPO signal.
- Learned-judge rewards reintroduce hacking risk (e.g., length bias), so they are mostly confined to non-verifiable domains in the final general-RL stage.

### Gaps
- No primary source fetched for a quantitative reward-hacking case study (e.g., models gaming unit tests); OpenAI's CoT-monitoring work was out of scope.

---

## 7. Open reproductions and what RL really adds

### Takeaway
Hugging Face Open-R1 reproduced the distillation half of R1 (OpenR1-Distill-7B ≈ R1-Distill-Qwen-7B) with open data, and many groups reproduced R1-Zero-like RL cheaply on Qwen2.5 bases. Critical papers argue RLVR mainly sharpens sampling toward reasoning paths already in the base model: RL wins at pass@1 but base models win at large pass@k; "aha" self-reflection already exists in base models; distillation, not RLVR, can add new reasoning patterns.

### Cited Findings
- Open-R1 (Hugging Face) 3-step plan: (1) replicate R1-Distill by distilling an R1 corpus; (2) replicate pure-RL R1-Zero with new math/reasoning/code datasets; (3) show base -> RL-tuned multi-stage training. Now unmaintained; training moved into TRL (GRPOTrainer with vLLM backend) — [GitHub open-r1](https://github.com/huggingface/open-r1)
- Artifacts: OpenR1-Math-220k (10 Feb 2025); CodeForces-CoTs 100k solutions + IOI24 (11 Mar 2025); Mixture-of-Thoughts 350k verified traces (26 May 2025, Step 1 complete) — [GitHub open-r1](https://github.com/huggingface/open-r1)
- OpenR1-Distill-7B vs DeepSeek-R1-Distill-Qwen-7B: AIME 2024 52.7 vs 51.3; MATH-500 89.0 vs 93.5; GPQA-D 52.8 vs 52.4; LiveCodeBench v5 39.4 vs 37.4 — [GitHub open-r1](https://github.com/huggingface/open-r1)
- Evaluation lesson: AIME 2024 has only 30 problems, so sample many responses per query to reduce variance — [GitHub open-r1](https://github.com/huggingface/open-r1)
- Yue et al., "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?", arXiv 2504.13837 (v1 18 Apr 2025, v5 24 Nov 2025), Tsinghua (Gao Huang's group); NeurIPS 2025 Oral; ICML 2025 AI4MATH best paper. Findings: RLVR models beat base at small k but base models have higher pass@k at large k; coverage/perplexity analyses suggest reasoning paths come from and are bounded by the base model; six popular RLVR algorithms perform similarly and far below base-model potential; distillation can introduce new reasoning patterns — [arXiv abs 2504.13837](https://arxiv.org/abs/2504.13837)
- Dr. GRPO paper: DeepSeek-V3-Base already emits "Aha"/"wait" self-reflection before RL; self-reflection in R1-Zero not positively correlated with accuracy; Qwen2.5 base models answer best with no template (Qwen2.5-Math-7B avg 38.2 no template vs 26.5 with Qwen template), suggesting pretraining on concatenated Q-A text — [arXiv HTML 2503.20783v2](https://arxiv.org/html/2503.20783v2)
- DAPO and CISPO both report improving over R1-Zero-Qwen-32B with half the steps, i.e., algorithmic details matter a lot for efficiency — [DAPO](https://arxiv.org/html/2503.14476v1); [MiniMax-M1](https://arxiv.org/html/2506.13585v1)

### Inferences
- Consistent picture for a seminar: pretraining determines the ceiling (what is in the distribution); RLVR mostly reallocates probability mass toward successful reasoning paths and longer, self-checking CoT (better pass@1, worse diversity); distillation from a stronger teacher is the cheapest way to raise a small model's ceiling. This matches R1's distill-vs-RL table and Qwen3's distillation-beats-RL-at-1/10-cost result.
- Caveat: "RL only sharpens" is contested; later work (e.g., prolonged RL such as ProRL, NVIDIA 2025) claims RL can expand pass@k with long enough training — UNVERIFIED (not fetched).

### Gaps
- Other notable open reproductions (SimpleRL-Zoo, Open-Reasoner-Zero, TinyZero, Skywork-OR1, DeepScaleR) not fetched; mention only as UNVERIFIED examples.

---

## 8. 2026 updates to the recipe (brief)

### Takeaway
Through 2026 the core recipe (verifiable-reward RL with GRPO-family algorithms on a strong base, plus distillation) persisted; the frontier shifted toward more RL compute, agentic/tool-use RL with synthesized environments, and multimodal RL. Primary details for 2026 models were only partly verified.

### Cited Findings
- DeepSeek-R1 arXiv v2 dated 4 Jan 2026 (aligned with the Nature version) — [arXiv 2501.12948](https://arxiv.org/abs/2501.12948) (date from search snippet)
- DeepSeek-V3.2 (arXiv 2512.02556, 2 Dec 2025): DeepSeek Sparse Attention; "robust RL protocol" with scaled post-training compute; large-scale agentic task synthesis to integrate reasoning into tool use; high-compute V3.2-Speciale reports gold-medal-level IMO 2025 and IOI 2025 performance — [arXiv abs 2512.02556](https://arxiv.org/abs/2512.02556)
- Kimi K2.5 (arXiv 2602.02276, early 2026): multimodal agentic model, continual pretraining on ~15T mixed visual+text tokens, joint text+vision RL, parallel-agent RL for "Agent Swarm"; visual RL reported to improve text benchmarks (MMLU-Pro, GPQA-Diamond) — [arXiv HTML 2602.02276](https://arxiv.org/html/2602.02276v1) (via search summary, not fully fetched)
- DeepSeek V4 reportedly announced 24 Apr 2026 (V4-Pro 1.6T total, V4-Flash 284B, 1M context, open weights, multiple reasoning modes) — [NYU Shanghai RITS news](https://rits.shanghai.nyu.edu/ai/deepseek-releases-v4-open-source-1-6t-moe-with-1m-context) (secondary only; UNVERIFIED against DeepSeek's own report; a survey in search results gave a conflicting planned date)

### Inferences
- For the seminar, 2026 changes are refinements (scale of RL compute, stability fixes such as off-policy masking/MoE routing consistency, agent environments) on top of the 2025 core recipe, not a new paradigm.

### Gaps
- No Qwen3.5 / Qwen3.6 technical report found in search; DeepSeek-V3.2 GRPO modifications (unbiased KL estimator, off-policy sequence masking, "keep routing", "keep sampling mask") are UNVERIFIED (from memory; abstract did not list them).
- Kimi K2 Thinking (Nov 2025) and OpenAI/Google/Anthropic 2026 reasoning recipes not covered (no primary technical reports fetched).
