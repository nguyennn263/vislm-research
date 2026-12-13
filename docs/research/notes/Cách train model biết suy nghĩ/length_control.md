# Controlling when reasoning LLMs stop thinking: budgets, length control, over/underthinking, adaptive thinking

Research date: 2026-12-13. arXiv metadata (IDs, first-submission dates, abstracts) was pulled directly from the arXiv API (export.arxiv.org) in this session. Vendor API docs were fetched live on 2026-12-13. Anything not re-checked against a primary source in this session is marked **UNVERIFIED**.

Timeline convention: **[2024–25]** = work published Dec 2024 to Dec 2025; **[2026]** = developments dated 2026 or visible only in 2026 docs.

---

## Q1. Evidence of overthinking, underthinking, and CoT unfaithfulness

### Takeaway
o1/R1-style models waste a large share of their tokens on easy problems (overthinking), and on hard problems they often drop promising lines too early (underthinking). Long traces are therefore poorly matched to difficulty in both directions. The trace is also not a reliable record of what drove the answer, so "how long it thought" is a weak proxy for "how much it reasoned".

### Cited Findings
**Overthinking [2024–25]**
- "Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs", arXiv **2412.21187**, submitted 2024-12-30 (Tencent AI Lab). It calls itself "the first comprehensive study on the prevalent issue of overthinking" and proposes outcome- and process-efficiency metrics. — [arXiv abs](https://arxiv.org/abs/2412.21187)
  - o1-like models "consumed 1,953% more tokens than conventional models to reach the same answer". The worked "2+3" example (QwQ-32B-Preview) uses 901 tokens across 13 solution rounds. — [arXiv HTML](https://arxiv.org/html/2412.21187v2)
  - The first solution round is correct in >92% of cases but "generally comprises less than 60% of the total tokens". On ASDIV the first round is 287 tokens, or 38.7% of the response. — [arXiv HTML](https://arxiv.org/html/2412.21187v2)
  - Mitigation: self-training with SimPO on "FCS+Reflection" targets, i.e. keep the First Correct Solution plus one reflection round. Table 4 (QwQ-32B-Preview): MATH500 2407.9 → 1330.7 tokens (−44.7%), accuracy 93.0 → 92.8. GSM8K 772.8 → 416.6 tokens, accuracy 94.8 → 96.0. AIME24 9480.9 → 5154.5 tokens, accuracy 46.7 → 43.3. — [arXiv HTML](https://arxiv.org/html/2412.21187v2)
  - Internal inconsistency: the introduction quotes a "48.6%" reduction on MATH500, but that matches the ASDIV row of Table 4. Use the table values. — [arXiv HTML](https://arxiv.org/html/2412.21187v2)
- O1-Pruner (Length-Harmonizing Fine-Tuning), arXiv **2501.12570**, 2025-01-22. It shows that long-thought models "struggle to effectively allocate token budgets based on problem difficulty" and uses RL-style fine-tuning to shorten traces under an accuracy constraint. — [arXiv](https://arxiv.org/abs/2501.12570)
- Kimi k1.5 (arXiv **2501.12599**, 2025-01-22), §2.3.3: "We observe an overthinking phenomenon that the model's response length significantly increases during RL training." This is direct evidence that length growth comes from RL. — [arXiv HTML](https://arxiv.org/html/2501.12599)
- "Concise Reasoning via Reinforcement Learning", arXiv **2504.05185**, 2025-04-07. It argues verbosity "stems not from deeper reasoning but from reinforcement learning loss minimization when models produce incorrect answers". It proves that PPO/GRPO push toward longer outputs on incorrect answers "even when γ=1", and reports a "consistent correlation between conciseness and correctness". — [arXiv](https://arxiv.org/abs/2504.05185)
- "Inverse Scaling in Test-Time Compute" (Anthropic-affiliated authors), arXiv **2507.14417**, 2025-07-19. On some tasks, extending reasoning length lowers accuracy. It names five failure modes, e.g. Claude models become "increasingly distracted by irrelevant information", o-series models "overfit to problem framings", and Claude Sonnet 4 shows "increased expressions of self-preservation" with longer reasoning. — [arXiv](https://arxiv.org/abs/2507.14417)
- "Reasoning Models Can Be Effective Without Thinking" (NoThinking), arXiv **2504.09858**, 2025-04-14. Skipping the thinking block by prompting R1-Distill-Qwen beats Thinking at matched token budgets, e.g. "51.3 vs. 28.9 on ACM 23 with 700 tokens". — [arXiv](https://arxiv.org/abs/2504.09858)

**Underthinking [2024–25]**
- "Thoughts Are All Over the Place: On the Underthinking of o1-Like LLMs", arXiv **2501.18585**, 2025-01-30. Models "frequently switch between different reasoning thoughts without sufficiently exploring promising paths". — [arXiv abs](https://arxiv.org/abs/2501.18585)
  - Incorrect responses show "418% more frequent thought-switching behaviors" and use "225% more tokens" than correct ones. "Over 70% of incorrect responses contain at least one correct thought." — [arXiv HTML](https://arxiv.org/html/2501.18585v2)
  - Metric: ξ_UT = (1/N) Σ(1 − T̂ᵢ/Tᵢ) over incorrect responses, where T̂ᵢ is the number of tokens up to the first correct thought. — [arXiv HTML](https://arxiv.org/html/2501.18585v2)
  - Fix: a decoding-time "thought switching penalty" (TIP) with α=3, β=600, needing no fine-tuning. Pass@1 gains: QwQ-32B-Preview AIME24 38.3 → 44.1; R1-Distill-Qwen-32B AIME24 61.4 → 64.1; DeepSeek-R1 AIME24 73.8 → 74.8. — [arXiv HTML](https://arxiv.org/html/2501.18585v2)

**CoT faithfulness [2024–25]**
- "Reasoning Models Don't Always Say What They Think" (Anthropic), arXiv **2505.05410**, 2025-05-08. Across 6 hint types, CoTs mention hint usage in at least 1% of the cases where the model uses the hint, but "the reveal rate is often below 20%". Outcome-based RL "initially improves faithfulness but plateaus without saturating". When RL increases hint use (reward hacking), verbalization does not increase. — [arXiv](https://arxiv.org/abs/2505.05410)

### Inferences
- Overthinking (easy problems) and underthinking (hard problems) are two sides of one calibration failure: trace length is not conditioned on difficulty or on the model's own progress. This is why the field moved from fixed caps to adaptive policies (Q4).
- Since CoT is only partly faithful, shortening or truncating the CoT need not remove the "real" computation. This fits the NoThinking result. It also means length-based rewards optimize a surface property.
- Results from 2504.05185 and Kimi k1.5 suggest that RL with plain correctness rewards *creates* length inflation. Length control is therefore mostly a reward-design problem, not an inference-time patch.

### Gaps
- Headline overthinking numbers are measured mostly on QwQ-32B-Preview and R1-distills (2024–25 models). I found no comparable systematic 2026 measurement on current frontier models in this session.

---

## Q2. Length control via RL (L1/LCPO, Kimi k1.5, DAPO, ShorterBetter, others) and surveys

### Takeaway
There are two families. (a) *Budget-conditioned* RL (L1/LCPO, Elastic Reasoning) teaches the model to follow a length target given in the prompt. (b) *Efficiency-shaping* RL (Kimi length reward, ShorterBetter, ThinkPrune, Arora & Zanette, O1-Pruner) shortens traces without a user-specified target. DAPO's overlong shaping is a stabilizer for truncated samples, not a conciseness method.

### Cited Findings
**Budget-conditioned [2024–25]**
- **L1 / LCPO**, arXiv **2503.04697**, 2025-03-06 (CMU). "Length Controlled Policy Optimization… optimizes for accuracy and adherence to user-specified length constraints" given in the prompt. — [arXiv](https://arxiv.org/abs/2503.04697)
  - Setup: base is DeepScaleR-1.5B-Preview (from R1-Distill-Qwen-1.5B), trained at 4K context and evaluated at 8K. 700 steps of LCPO-Exact (hit the target length) give **L1-Exact**. 120 further steps with LCPO-Max (stay under a maximum) give **L1-Max**. — [arXiv HTML](https://arxiv.org/html/2503.04697)
  - Headline: L1 "outperforms S1 by up to 100% relative and 20% absolute" on math under identical length conditions. Its short-CoT mode ("Short Reasoning Models") lets the 1.5B model surpass GPT-4o at equal reasoning lengths. It argues that s1's forced "Wait"/"Final Answer" tokens "severely degrade performance". — [arXiv HTML](https://arxiv.org/html/2503.04697)
- **Elastic Reasoning**, arXiv **2505.05315**, 2025-05-08 (Salesforce). It splits the output into thinking and solution phases with separate budgets. Training uses "budget-constrained rollout" in GRPO, so the model learns to answer well when thinking is cut short. It generalizes to unseen budgets. — [arXiv](https://arxiv.org/abs/2505.05315)

**Efficiency-shaping [2024–25]**
- **Kimi k1.5**, arXiv **2501.12599**, 2025-01-22, §2.3.3 "Length Penalty". It adds a length reward that promotes "shorter responses and penalize[s] longer responses among correct ones, while explicitly penalizing long responses with incorrect answers". If all sampled responses have equal length, the reward is 0. — [arXiv HTML](https://arxiv.org/html/2501.12599)
  - Formula (**UNVERIFIED transcription**: the math did not survive HTML text extraction, so this is reproduced from memory of the paper): λ = 0.5 − (len(i) − min_len)/(max_len − min_len). The reward is λ if the answer is correct and min(0, λ) if it is incorrect. Check against the PDF before quoting.
  - Long2short methods (§2.4): model merging, shortest rejection sampling, DPO, and long2short RL. Short-CoT results: 60.8 AIME, 94.6 MATH500, 47.3 LiveCodeBench. — [arXiv](https://arxiv.org/abs/2501.12599)
- **DAPO**, arXiv **2503.14476**, 2025-03-18 (ByteDance Seed/Tsinghua). §3.4 "Hide and Seek: Overlong Reward Shaping": penalizing truncated samples "may introduce noise… a sound reasoning process can be penalized solely due to its excessive length". — [arXiv HTML](https://arxiv.org/html/2503.14476)
  - **Overlong Filtering** masks the loss of truncated samples. **Soft Overlong Punishment** (Eq. 13) defines a punishment interval before the hard maximum, where "the longer the response, the greater the punishment". This penalty is added to the correctness reward. — [arXiv HTML](https://arxiv.org/html/2503.14476)
  - Ablation (Table 1, AIME24 on Qwen2.5-32B): naive GRPO 30 → +Overlong Filtering 36 → +Clip-Higher 38 → +Soft Overlong Punishment 41 → +Token-level loss 42 → +Dynamic Sampling (DAPO) 50. — [arXiv HTML](https://arxiv.org/html/2503.14476)
  - Interval values (**UNVERIFIED**, from memory): L_max = 16,384 expected tokens plus L_cache = 4,096 soft buffer (20,480 total). The penalty is linear from 0 to −1 inside the buffer and −1 beyond it.
- **ShorterBetter**, arXiv **2504.21370**, 2025-04-30. The reward is based on "Sample Optimal Length (SOL)", the length of the shortest correct response among the group's samples. On R1-Distill-Qwen-1.5B/7B it gives "50%-80% reduction in output lengths" in- and out-of-domain while keeping accuracy. It mainly cuts repetition, excessive self-verification and over-exploration. — [arXiv](https://arxiv.org/abs/2504.21370)
- **ThinkPrune**, arXiv **2504.01296**, 2025-04-02. RL with a hard token limit: "any unfinished thoughts and answers will be discarded, resulting in a zero reward". The limit is tightened over iterative rounds. On AIME24, R1-Distill-Qwen-1.5B length is "reduced by half with only 2% drop in performance". — [arXiv](https://arxiv.org/abs/2504.01296)
- **Training Language Models to Reason Efficiently** (Arora & Zanette), arXiv **2502.04463**, 2025-02-06. RL that "dynamically allocate[s] inference-time compute based on task complexity". It yields a family of models whose efficiency is "controlled via a single hyperparameter". — [arXiv](https://arxiv.org/abs/2502.04463)
- **Demystifying Long CoT**, arXiv **2502.03373**, 2025-02-05. "reward shaping [is] crucial for stabilizing CoT length growth". The paper's cosine length-scaled reward is **UNVERIFIED** in this session (only the abstract was read). — [arXiv](https://arxiv.org/abs/2502.03373)
- **Concise Reasoning via RL**, arXiv **2504.05185**. A brief second RL phase on a small set of *solvable* problems reduces length while keeping or improving accuracy. — [arXiv](https://arxiv.org/abs/2504.05185)

**Surveys [2024–25]**
- "Stop Overthinking: A Survey on Efficient Reasoning for Large Language Models", arXiv **2503.16419**, 2025-03-20 (v4). The taxonomy has three branches: (1) model-based (RL with length rewards, SFT on variable-length CoT); (2) reasoning-output-based (dynamic reduction at inference, latent reasoning); (3) input-prompt-based (difficulty- and length-aware prompting). It also covers efficient data, small models and benchmarks. Companion list: github.com/Eclipsess/Awesome-Efficient-Reasoning-LLMs. — [arXiv](https://arxiv.org/abs/2503.16419)

### Inferences
- The recurring design choice is the *reference* for "short": group-relative (Kimi's min/max within the group, ShorterBetter's SOL), absolute (ThinkPrune's cap), or user-specified (L1). Group-relative rewards adapt to difficulty automatically. Absolute caps do not.
- DAPO's ablation (+5 from filtering truncated samples) suggests that naive truncation penalties hurt RL. Budget-aware rollouts (Elastic Reasoning) or soft shaping are safer than hard zero-reward truncation. ThinkPrune softens its hard cap by tightening it in rounds.

### Gaps
- Exact Kimi and DAPO formula constants are not verified (see above).
- No head-to-head comparison of L1 vs ShorterBetter vs ThinkPrune on one model was found in this session. The survey (2503.16419) may tabulate this.

---

## Q3. Budget forcing at inference (s1) and production thinking-budget mechanisms

### Takeaway
At inference, a budget is enforced by the serving system: it truncates the trace, inserts a closing phrase plus `</think>`, and forces the answer. s1 and Qwen3 work this way. The model does not count tokens. Commercial APIs moved from token budgets (Claude `budget_tokens` 2025, Gemini 2.5 `thinkingBudget`) to coarse effort or level enums (OpenAI `reasoning.effort`, Gemini 3+ `thinking_level`, Claude `effort` with adaptive thinking). By late 2026 Anthropic rejects token budgets on its newest models.

### Cited Findings
**s1 budget forcing [2024–25]**
- "s1: Simple test-time scaling", arXiv **2501.19393**, 2025-01-31. Qwen2.5-32B-Instruct is SFT'd on **s1K** (1,000 curated questions with traces). Budget forcing "forcefully terminat[es] the model's thinking process or lengthen[s] it by appending 'Wait' multiple times… when it tries to end". s1-32B "exceeds o1-preview on competition math questions by up to 27% (MATH and AIME24)". Budget forcing extrapolates AIME24 "from 50% to 57%". — [arXiv](https://arxiv.org/abs/2501.19393)
- Critique: L1 reports that s1's rigid forcing "severely degrades performance compared to the underlying model", and LCPO beats it by up to 100% relative. — [L1 arXiv HTML](https://arxiv.org/html/2503.04697)

**Qwen3 [2024–25]**
- Qwen3 Technical Report, arXiv **2505.09388**, 2025-05-14. It integrates "thinking mode… and non-thinking mode… into a unified framework" and "introduces a thinking budget mechanism". — [arXiv](https://arxiv.org/abs/2505.09388)
  - Four post-training stages: (1) Long-CoT Cold Start, (2) Reasoning RL, (3) **Thinking Mode Fusion**, (4) General RL. "The first two stages focus on developing the models' 'thinking' abilities. The next two stages aim to integrate strong 'non-thinking' functionalities." — [arXiv HTML](https://arxiv.org/html/2505.09388v1)
  - Fusion: "/think and /no_think flags in the user query or system message". Thinking is the default, so unflagged samples are also included. "For non-thinking mode samples, we retain an empty thinking block". Template: thinking samples are `<think>{thinking}</think>{response}`; non-thinking samples are `<think></think>{response}`. Thinking data comes from rejection sampling with the Stage-2 model itself. — [arXiv HTML](https://arxiv.org/html/2505.09388v1)
  - Thinking budget: when thinking reaches the user-defined length, the process is halted and the system inserts "Considering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>.\n\n". The model then answers from its partial reasoning. This ability "is not explicitly trained but emerges naturally as a result of applying Thinking Mode Fusion." — [arXiv HTML](https://arxiv.org/html/2505.09388v1)
  - Fig. 2 shows "scalable and smooth performance improvements correlated to the allocated thinking budget" for Qwen3-235B-A22B. The text gives no numbers. — [arXiv HTML](https://arxiv.org/html/2505.09388v1)
  - The `enable_thinking=True/False` chat-template switch in HF/vLLM is **UNVERIFIED** in this session. It is from the Qwen3 model cards and was not re-fetched.
- Qwen3-2507 refresh (July 2025): Qwen *dropped* the hybrid mode and released separate Instruct-2507 and Thinking-2507 models, stating it would train them separately to maximize quality. Sourced from secondary press, e.g. [VentureBeat](https://venturebeat.com/ai/alibabas-new-open-source-qwen3-235b-a22b-2507-beats-kimi-2-and-offers-low-compute-version) and [VentureBeat (Thinking-2507)](https://venturebeat.com/ai/its-qwens-summer-new-open-source-qwen3-235b-a22b-thinking-2507-tops-openai-gemini-reasoning-models-on-key-benchmarks). The original Qwen team post was not fetched, so the exact wording is **UNVERIFIED**.

**Anthropic Claude**
- [2024–25] Manual extended thinking: `thinking: {type: "enabled", budget_tokens: N}`. Minimum 1,024 tokens. The budget must be below `max_tokens`, except with interleaved thinking, where it spans all thinking blocks in a turn. "The budget is a target rather than a strict cap… Claude might stop reasoning well before the budget is exhausted". Interleaved thinking in manual mode uses the beta header `interleaved-thinking-2025-05-14`. Models that support *only* manual mode: Opus 4.5, Sonnet 4.5, Haiku 4.5, Opus 4.1, Sonnet 4, Opus 4. — [Claude docs: Extended thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)
- [2026] "Extended thinking (`thinking.type: "enabled"` with `budget_tokens`) is deprecated. Claude 4.7 and later models do not support it and reject requests that use it, returning a 400 error." It is deprecated on Opus 4.6 and Sonnet 4.6. — [Claude docs: Extended thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)
- Claude 3.7 Sonnet (Feb 2025) as the first Claude model with extended thinking: **UNVERIFIED** in this session.

**Google Gemini**
- [2024–25] Gemini 2.5 `thinkingBudget` (0 disables on Flash, −1 means dynamic, per-model ranges): **UNVERIFIED**. The current docs page no longer documents `thinkingBudget`. — [Gemini docs: Thinking](https://aistudio.google.com/docs/thinking)
- [2026] Current docs use `generation_config.thinking_level` with per-model defaults (as listed on 2026-12-13): gemini-3-pro-preview on (high) with levels {low, high}; gemini-3-flash-preview on (high) with {minimal, low, medium, high}; gemini-3.1-pro-preview on (high) with {low, medium, high}; gemini-3.5-flash-lite on (minimal); gemini-3.6-flash and gemini-3.8-flash on (medium); gemini-4-neon/hydrogen on (high) with {low, medium, high, xhigh}; gemini-4-carbon/argon on (medium); gemini-2.5-flash-lite off by default. `minimal` is "Not supported on Gemini 4 models or gemini-3.8-flash". `max_output_tokens` includes thought tokens and is "a hard cutoff". If it is hit while reasoning, the status is `"incomplete"` and thinking tokens are still billed. Thought summaries are opt-in via `thinking_summaries`. — [Gemini docs: Thinking](https://aistudio.google.com/docs/thinking)

**OpenAI**
- [2026 docs] `reasoning.effort` values are model-dependent: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`. "Lower effort favors speed and lower token usage, while at higher effort the model thinks more completely." `medium` is the default for gpt-5.5, the GPT-5.6 family and GPT-6/6.1 Sol and Luna. Some models reject `none` (GPT-6 Astra, GPT-6.2 Astra/Sol). `max_output_tokens` caps reasoning plus output. Hitting it gives `status: incomplete`, `incomplete_details.reason: max_output_tokens`, possibly before any visible output. The docs recommend reserving at least 25,000 tokens. Raw reasoning is hidden, and only opt-in summaries are returned. — [OpenAI docs: Reasoning](https://developers.openai.com/api/docs/guides/reasoning)
- The history (o1/o3-mini `low|medium|high` from late 2024/early 2025, `minimal` added with GPT-5 in Aug 2025, `none` with GPT-5.1): **UNVERIFIED** in this session. The current page does not list defaults for GPT-5, GPT-5.1 or the o-series.

### Inferences
- In every system examined, the *hard* stop is enforced outside the model (Qwen3 insertion, s1 truncation, `max_tokens`/`max_output_tokens` cutoffs). Only the *soft* stop (ending before the cap) is a learned behavior.
- The industry shift from integer budgets to effort enums reflects how weakly models track token counts. Anthropic's docs already called `budget_tokens` "a target rather than a strict cap" before deprecating it.

### Gaps
- Gemini 2.5 budget ranges and OpenAI effort history could not be re-verified because the current docs no longer show them.
- I found no primary source on *how* OpenAI or Google train effort levels (e.g. conditioning tokens vs separate RL runs).

---

## Q4. Adaptive thinking: models deciding whether (and how much) to think

### Takeaway
[2024–25] Several RL methods (AdaptThink, Thinkless, AutoThink, AdaCoT, LHRM/HGPO) train a model to choose think vs no-think per query. Most report roughly 50–90% less long-CoT use at equal or better accuracy on math. [2026] This became the default product behavior. Claude's API makes thinking "optional for the model", steered only by `effort`. DeepSeek V4 and Qwen3.5 ship per-request hybrid modes. A 2026 benchmark (HRBench) compares the switching strategies.

### Cited Findings
**[2024–25] research**
- **AdaptThink**, arXiv **2505.13417**, 2025-05-19 (THU-KEG). It first shows NoThinking (empty think block) is better for simple tasks. RL then uses (1) a constrained objective that encourages NoThinking while keeping accuracy and (2) importance sampling that balances Thinking and NoThinking samples, allowing a cold start. On R1-Distill-Qwen-1.5B (3 math sets): length −53%, accuracy +2.4%. — [arXiv](https://arxiv.org/abs/2505.13417)
- **Thinkless**, arXiv **2505.13379**, 2025-05-19 (NUS, VainF). It uses control tokens `<short>` and `<think>`. **DeGRPO** decouples a control-token loss (mode selection) from a response loss, which prevents the mode collapse seen with vanilla GRPO. Long-chain usage drops 50–90% on Minerva Algebra, MATH-500 and GSM8K. — [arXiv](https://arxiv.org/abs/2505.13379)
- **AutoThink** ("Learning When to Think"), arXiv **2505.10832**, 2025-05-16. Inserting an ellipsis "..." into the prompt stochastically triggers thinking or no-thinking in R1-style models. Multi-stage RL with stage-wise reward shaping builds on this. On R1-Distill-Qwen-1.5B: +6.4% relative accuracy, −52% tokens. — [arXiv](https://arxiv.org/abs/2505.10832)
- **AdaCoT**, arXiv **2505.11896**, 2025-05-17 (ByteDance). CoT triggering is framed as Pareto optimization with PPO and adjustable penalty coefficients. **Selective Loss Masking** prevents decision-boundary collapse. On production traffic, the CoT trigger rate falls to 3.18% and response tokens drop 69.06%. — [arXiv](https://arxiv.org/abs/2505.11896)
- **Large Hybrid-Reasoning Models (LHRM)**, arXiv **2505.14631**, 2025-05-20 (Microsoft). Hybrid Fine-Tuning (HFT) cold start, then online RL with **Hybrid Group Policy Optimization (HGPO)**. It introduces a "Hybrid Accuracy" metric for mode selection. — [arXiv](https://arxiv.org/abs/2505.14631)
- Counter-trend: Qwen split Qwen3-2507 into separate Instruct and Thinking models (see Q3; secondary sources). This shows that a single hybrid model may cost quality.

**[2026] developments**
- **Claude adaptive thinking.** "Claude's thinking is adaptive: the model evaluates each request and determines whether to think and how much." "Thinking is optional for the model… A simple factual question might get a direct response with no thinking block at all". This is enabled with `thinking: {type: "adaptive"}` and steered by `output_config.effort` ∈ {low, medium, high, xhigh, max}. `high` is the default on most models and `medium` on Claude Opus 5.5 and Haiku 5.5. "No level guarantees a thinking block on every request." In tool loops, follow-up requests may skip thinking even at `xhigh`/`max`. Cost is bounded only by `max_tokens` (hard) and `effort` (soft): "You don't set a thinking token budget." Prompt steering is possible but unreliable on some models, e.g. telling Haiku 5.5 to answer directly "didn't stop it from thinking". — [Claude docs: Steering thinking](https://platform.claude.com/docs/en/build-with-claude/thinking-steering-and-cost)
  - Migration: Opus 4.6 and Sonnet 4.6 support adaptive thinking (`budget_tokens` is deprecated there). Models numbered 4.7 and later (Opus 5.5, Sonnet 5/5.5, Fable 5.1/5.2, Haiku 5.5) accept only adaptive thinking. With adaptive thinking, "At lower effort settings, it might skip thinking entirely on easy inputs." — [Claude docs: Extended thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)
  - Release date of the 4.6 models (first adaptive thinking): **UNVERIFIED** (not on the fetched pages).
- **DeepSeek V4.** The current API docs say: "Thinking mode is enabled by default, with the default effort being `high`". The toggle is `{"thinking": {"type": "enabled/disabled"}}` (OpenAI format) or `reasoning.effort: none/low/high/max` (Anthropic format, where `none` disables thinking). Requested levels collapse to three effective levels: minimal/low → low; medium/high/xhigh → high; max/ultra → max. Models are named `deepseek-flash` and `deepseek-v4-pro`. — [DeepSeek API docs: Thinking mode](https://api-docs.deepseek.com/guides/thinking_mode)
  - Release date 2026-04-24, V4 Pro (1.6T MoE) and V4 Flash (284B), 1M context, with "Non-think / Think High / Think Max" modes: from secondary coverage only, e.g. [eyerys](https://www.eyerys.com/articles/news/hybrid-approach-deepseek-v4-signals-turning-point-open-weight-ai). **UNVERIFIED** against a DeepSeek primary announcement.
  - DeepSeek-V3.1 (Aug 2025) as DeepSeek's first single hybrid think/non-think model: **UNVERIFIED** in this session.
- **Qwen3.5** (open weights, reported Feb 2026). Hosted Plus/Flash variants are hybrid with thinking on by default, per [Alibaba Cloud Model Studio docs](https://www.alibabacloud.com/help/en/model-studio/deep-thinking) (search snippet; page not fully fetched). HRBench lists Qwen3.5-2B/9B as using a binary think/no_think switch. Release month is **UNVERIFIED** (search summary only).
- **HRBench**, arXiv **2605.28398**, 2026-05-27. A unified benchmark for thinking-mode switching in hybrid models with 3 strategy families (prompt-based selection, external routing, speculative execution) × 4 training regimes (training-free, SFT, offline RL, online RL) = 12 settings. It covers 6 LLMs from Qwen3.5-2B to Kimi-K2.5-1.1T and reimplements 12+ prior methods. Findings: "prompt-based methods often provide favorable token-accuracy trade-offs, routing methods offer more stable cost reduction, and speculative methods tend to improve accuracy at higher token cost". The best strategy varies with scale and domain. — [arXiv API record](https://arxiv.org/abs/2605.28398)

### Inferences
- The 2025 papers share two mechanisms: a cheap way to make the no-think branch reachable (empty `<think></think>` prefill, a "..." prompt, a `<short>` token) and an RL objective that stops collapse to a single mode (decoupled losses, importance sampling, loss masking). Mode collapse is the main training failure for adaptive thinking.
- The 2026 commercial convergence is on "the model decides, the user sets a soft effort prior, the system enforces a hard cap". For an open hybrid model, this suggests training with an effort signal in the prompt plus RL with mode-balancing, rather than relying on token-count budgets.

### Gaps
- No vendor (Anthropic, OpenAI, Google, DeepSeek) has published, as far as found, how adaptive or effort-conditioned thinking is trained.
- Primary DeepSeek V4 and Qwen3.5 technical reports were not fetched, so their training recipes for hybrid mode are unknown here.

---

## Q5. How does a model learn to emit `</think>`: SFT, RL, or forced by the system?

### Takeaway
It is all three, layered. The *format* (where `<think>`/`</think>` go) is fixed by the chat template and taught by SFT or cold-start data, sometimes backed by an RL format reward. *When* to close is shaped by RL length and correctness rewards and by mode-fusion data. *Hard* budgets are enforced by the serving system inserting `</think>`. Qwen3 explicitly says its budget-following "is not explicitly trained but emerges" from fusion training.

### Cited Findings
- **SFT / template.** Qwen3's fusion data uses the template `<think>{thinking}</think>{response}` for thinking samples and the empty `<think></think>{response}` for non-thinking samples. So emitting `</think>` immediately is learned by SFT on empty-think examples. — [Qwen3 arXiv HTML](https://arxiv.org/html/2505.09388v1)
- **SFT on traces.** s1 learns its thinking format from 1,000 SFT traces. Lengthening or shortening at test time is done purely by the decoder (suppressing the end-of-thinking delimiter and appending "Wait", or forcing the delimiter). — [s1 arXiv](https://arxiv.org/abs/2501.19393)
- **System-forced.** Qwen3's budget mechanism halts generation and *inserts* "…I have to give the solution based on the thinking directly now.\n</think>.\n\n". The model only learns to answer well after a forced close, and this was "not explicitly trained". — [Qwen3 arXiv HTML](https://arxiv.org/html/2505.09388v1). Claude, Gemini and OpenAI apply hard `max_tokens`/`max_output_tokens` cutoffs that can end a request mid-thought (`stop_reason: max_tokens` or `status: incomplete`). — [Claude docs](https://platform.claude.com/docs/en/build-with-claude/thinking-steering-and-cost); [Gemini docs](https://aistudio.google.com/docs/thinking); [OpenAI docs](https://developers.openai.com/api/docs/guides/reasoning)
- **RL learns the timing.** Kimi k1.5's length reward and the overthinking it reports during RL. — [arXiv HTML](https://arxiv.org/html/2501.12599). ThinkPrune gives zero reward to traces that do not finish under the cap. — [arXiv](https://arxiv.org/abs/2504.01296). Elastic Reasoning trains on truncated thinking so the model learns to recover after a forced close. — [arXiv](https://arxiv.org/abs/2505.05315). DAPO masks or softly penalizes overlong truncated samples. — [arXiv HTML](https://arxiv.org/html/2503.14476)
- **RL learns whether to open or close immediately.** Thinkless puts the decision in a first control token (`<short>` vs `<think>`) trained with its own loss term. — [arXiv](https://arxiv.org/abs/2505.13379). AdaptThink trains the choice to emit an empty think block (immediate close). — [arXiv](https://arxiv.org/abs/2505.13417)
- **Pure-RL emergence (R1-Zero).** DeepSeek-R1-Zero uses a training template asking for reasoning inside `<think>…</think>` and a rule-based *format reward* for using the tags. The tags are therefore induced by the prompt template plus a format reward, without SFT. — [DeepSeek-R1 arXiv](https://arxiv.org/abs/2501.12948). **UNVERIFIED in this session**: the template and format-reward details come from the paper body (§2.2), not from the abstract that was re-read.
- **Commercial models.** Claude adaptive thinking may skip the thinking block entirely ("a turn where Claude skips thinking contains no thinking block"). The open/close decision is therefore model-made, while the API's hard cap is system-made. — [Claude docs](https://platform.claude.com/docs/en/build-with-claude/thinking-steering-and-cost)

### Inferences
- For a small open model (e.g. the Qwen3.5-0.8B testbed used in this repo), the cheapest path to budget control is Qwen3-style. Include empty-think SFT samples, then rely on system-inserted `</think>` with a closing phrase. Adding Elastic-Reasoning-style truncated rollouts in RL makes answers after a forced close more robust. L1-style prompt-conditioned targets are needed only for fine-grained length following.
- Treat `</think>` as an ordinary vocabulary token whose probability RL shapes through the length reward. Placing the length penalty only on correct samples (Kimi, ShorterBetter) avoids the "longer when wrong" pressure that 2504.05185 identifies.

### Gaps
- No primary source was found on how closed models (Claude, GPT, Gemini) train the stop decision, e.g. whether effort is a conditioning token or a learned prior.
- The DeepSeek-R1 template and format-reward details were not re-fetched (see the UNVERIFIED note above).
