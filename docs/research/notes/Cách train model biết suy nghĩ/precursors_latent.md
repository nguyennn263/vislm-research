# Precursors and alternatives to `<think>`-style reasoning: rationales, thinking/pause tokens, budget forcing, latent reasoning

Scope: research notes as of 2026-12-13. Dates, abstracts and headline numbers come from the arXiv API (export.arxiv.org) and the papers' full text, extracted with pdftotext. Anything not checked against a primary source is marked UNVERIFIED.

Timeline at a glance (arXiv v1 dates):
- 2022-01-28 CoT prompting (2201.11903)
- 2022-03-28 STaR (2203.14465)
- 2022-05-24 Zero-shot CoT (2205.11916)
- 2023-05-31 Let's Verify Step by Step / PRM800K (2305.20050)
- 2023-10-03 Pause tokens (2310.02226)
- 2024-03-14 Quiet-STaR (2403.09629)
- 2024-04-24 Dot by Dot / filler tokens (2404.15758)
- 2024-09-12 OpenAI o1 blog post
- 2024-12-09 Coconut (2412.06769)
- 2025-01-31 s1 (2501.19393)
- 2025-02-07 Huginn recurrent depth (2502.05171)
- 2025–2026: latent-reasoning follow-ups (CODI, Soft Thinking, HRPO, CoLaR, Ouro, NF-CoT, Latent Thought Flow, and critiques)

---

## Q1. Chain-of-Thought prompting (Wei et al.) and zero-shot "Let's think step by step" (Kojima et al.)

### Takeaway
CoT showed that writing intermediate reasoning steps as text unlocks multi-step reasoning in large models. Eight few-shot exemplars took PaLM 540B on GSM8K from 17.9% to 56.9%. The effect is "emergent" at about 100B parameters. Kojima et al. then showed that no exemplars are needed: the single trigger "Let's think step by step" is enough. Together they established "generate reasoning tokens before the answer", which every later method either trains for (STaR, o1, R1) or tries to replace with something non-textual (pause tokens, latent reasoning).

### Cited Findings
- **CoT prompting.** Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", arXiv 2201.11903, v1 2022-01-28, NeurIPS 2022.
  - Definition: a chain of thought is "a series of intermediate reasoning steps", supplied as few-shot exemplars.
  - Gains on arithmetic, commonsense and symbolic reasoning across three LLM families. — [arXiv abs](https://arxiv.org/abs/2201.11903)
- PaLM 540B on GSM8K: standard prompting 17.9%, CoT 56.9% (+39.0). With an external calculator: 58.6%. — [paper, Table (PaLM rows)](https://arxiv.org/pdf/2201.11903)
- The abstract claims SOTA on GSM8K with "just eight chain of thought exemplars", "surpassing even finetuned GPT-3 with a verifier". The prior-best numbers come from Cobbe et al. (2021). — [arXiv abs](https://arxiv.org/abs/2201.11903)
  - Figure 2 shows finetuned GPT-3 175B at about 33% and prior best at about 55%. These two values were read from the figure and not re-checked in the text: UNVERIFIED.
- Scale: CoT "does not positively impact performance for small models" and gives gains only at about 100B parameters. Smaller models produced "fluent but illogical" chains. — [paper §3](https://arxiv.org/pdf/2201.11903)
- **Zero-shot CoT.** Kojima et al., "Large Language Models are Zero-Shot Reasoners", arXiv 2205.11916, v1 2022-05-24, NeurIPS 2022.
  - Method: add "Let's think step by step" before the answer, with no exemplars.
  - InstructGPT (text-davinci-002): MultiArith 17.7% → 78.7%, GSM8K 10.4% → 40.7%. PaLM 540B shows "similar magnitudes" of improvement. — [arXiv abs](https://arxiv.org/abs/2205.11916)

### Inferences
- CoT made reasoning tokens a test-time compute knob that is controlled only by prompting. The rest of the lineage asks how to *train* a model to produce useful reasoning (STaR → Quiet-STaR → o1/R1 RL), or how to buy the same compute without readable text (pause/filler tokens, Coconut, recurrent depth).
- Quiet-STaR later uses Kojima's zero-shot prompt as its CoT evaluation harness. This shows zero-shot CoT became the standard probe.

### Gaps
- Exact "prior best 55%" and "finetuned GPT-3 33%" values in Wei Fig. 2 were not re-checked in text form.

---

## Q2. STaR (2203.14465) and Quiet-STaR (2403.09629)

### Takeaway
STaR (2022) is the first clear "self-taught reasoning" loop:
- sample rationales;
- keep only those that reach the correct answer;
- for failures, "rationalize" by generating a rationale with the answer given as a hint;
- fine-tune and repeat.

This is essentially expert iteration / rejection-sampling fine-tuning (RFT) on rationales, filtered by an outcome reward. It is the direct ancestor of the outcome-reward RL used for o1/R1-style models.

Quiet-STaR (2024) generalizes STaR from QA to arbitrary web text:
- it generates a short "thought" at every token position, bracketed by learned start/end-of-thought tokens;
- a mixing head blends post-thought and no-thought predictions;
- REINFORCE rewards thoughts that raise the likelihood of the true future tokens.

On Mistral 7B it gives zero-shot gains without task fine-tuning: GSM8K 5.9% → 10.9%, CommonsenseQA 36.3% → 47.2%.

### Cited Findings — STaR
- **Paper:** Zelikman, Wu, Mu, Goodman, "STaR: Bootstrapping Reasoning With Reasoning", arXiv 2203.14465, v1 2022-03-28 (NeurIPS 2022). — [arXiv abs](https://arxiv.org/abs/2203.14465)
- **Loop**, in the abstract's words: "generate rationales to answer many questions, prompted with a few rationale examples; if the generated answers are wrong, try again to generate a rationale given the correct answer; fine-tune on all the rationales that ultimately yielded correct answers; repeat." — [arXiv abs](https://arxiv.org/abs/2203.14465)
- **Rationalization:** the correct answer is supplied as a hint in the prompt. When the rationalized example is added to the training set, "we do not include the hint in its corresponding prompt, as if the model had come up with the rationale without the hint." The paper notes this is like "an off-policy estimate of the objective", sampled from the hint-augmented model. — [paper §3.2, §3.3](https://arxiv.org/pdf/2203.14465)
- **Training detail:** each iteration fine-tunes "from the original pre-trained model M instead of continually training one model to avoid overfitting". Training steps grow by 20% per outer loop. — [paper §3](https://arxiv.org/pdf/2203.14465)
- **Base model:** GPT-J (6B). — [paper §4](https://arxiv.org/pdf/2203.14465)
- **CommonsenseQA** (Table 1):

  | Model | Accuracy |
  |---|---|
  | Few-shot Direct GPT-J | 20.9% |
  | Few-shot CoT GPT-J | 36.6% |
  | GPT-J Direct Finetuned | 60.0% |
  | STaR without rationalization | 68.8% |
  | STaR with rationalization (using 86.7% of the train set) | 72.5% |
  | GPT-3 175B Direct Finetuned (30× larger) | 73.0% |

  — [paper Table 1](https://arxiv.org/pdf/2203.14465)
- **GSM8K:**

  | Model | Accuracy |
  |---|---|
  | Few-shot Direct GPT-J | 3.0% |
  | Few-shot CoT GPT-J | 3.1% |
  | GPT-J Direct Finetuned | 5.8% |
  | STaR with rationalization | 10.7% (using 28.7% of the train set) |

  — [paper Table 2](https://arxiv.org/pdf/2203.14465)

### Cited Findings — Quiet-STaR
- **Paper:** Zelikman, Harik, Shao, Jayasiri, Haber, Goodman, "Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking", arXiv 2403.09629, v1 2024-03-14. — [arXiv abs](https://arxiv.org/abs/2403.09629)
- **Motivation:** STaR is limited to QA. Instead, the LM should "learn to generate rationales at each token to explain future text."
- **Three challenges and their fixes:**
  - The compute cost is handled by a "tokenwise parallel sampling algorithm".
  - The LM does not initially know how to produce or use thoughts, which is handled by "learnable tokens indicating a thought's start and end".
  - Predicting beyond the next token is handled by "an extended teacher-forcing technique".

  — [arXiv abs](https://arxiv.org/abs/2403.09629)
- **Start/end-of-thought tokens:** `<|startofthought|>` and `<|endofthought|>` are learned embeddings, initialized to the embedding of the em dash "---", which "often appears in text data to denote a pause or thought". The REINFORCE gradients also update these embeddings, with a hyperparameter weight. — [paper §4.4.1](https://arxiv.org/pdf/2403.09629)
- **Mixing head:** "a shallow MLP" that outputs a weight per token. The weight decides how much of the post-thought next-token logits to mix with the base (no-thought) logits. This eases the distribution shift early in training. — [paper §4.3](https://arxiv.org/pdf/2403.09629)
- **REINFORCE:**
  - Several rationales are sampled per token.
  - Reward r_j = log p_talk(true next n_true tokens | thought j) − the mean of that log-probability across the rationales for that token, i.e. a mean baseline "loosely inspired by TRICE".
  - Loss: −r_j·∇log p(T_j | prefix, `<|startofthought|>`).
  - "We found it useful to exclude the negative reward from the REINFORCE loss term, as it led to more stable training, though it may introduce some bias."
  - The total loss is NLL plus the REINFORCE term.

  — [paper §4.4](https://arxiv.org/pdf/2403.09629)
- **Non-myopic loss:** thoughts are scored on several true tokens ahead, not just the next one. Teacher forcing inserts the ground-truth tokens after each thought. — [paper §4.4, App. D](https://arxiv.org/pdf/2403.09629)
- **Setup:** base Mistral 7B. Most experiments train on OpenWebMath; there is also a C4 run with 16 thought tokens and 4 true tokens ahead. — [paper §5](https://arxiv.org/pdf/2403.09629)
- **Results** (zero-shot, no task fine-tuning):
  - OpenWebMath training: CommonsenseQA 36.3% → 47.2% (+10.9 pts), GSM8K 5.9% → 10.9% (+5.0 pts).
  - Gains "consistently increase" with thought length.
  - C4 training: GSM8K 5.9% → 8.1%, CommonsenseQA 36.3% → 42.6%.
  - Rationales disproportionately help "difficult-to-predict tokens".

  — [arXiv abs](https://arxiv.org/abs/2403.09629); [paper §5.1](https://arxiv.org/pdf/2403.09629)
- **With explicit CoT:** zero-shot CoT ("Let's think step by step") majority vote over 8 samples (cot-maj@8) on 128 GSM8K test items rises from 40.6% to 47.7% with Quiet-STaR. — [paper §5.3](https://arxiv.org/pdf/2403.09629)
- **Stated limitations:**
  - Only tested at 7B scale, and not when training from scratch.
  - "Substantial overhead, generating many tokens before generating every additional token."
  - No dynamic decision of when to start or stop a thought. The paper suggests moving the mixing head before the thought to gate compute.

  — [paper §6](https://arxiv.org/pdf/2403.09629)
- **Comparison to pause tokens:** Quiet-STaR describes pause tokens as "a constrained version of Quiet-STaR" in which a thought is a single token that does not "initialize a thought". — [paper §2, §5.1](https://arxiv.org/pdf/2403.09629)

### Inferences
- STaR's "keep only correct-answer rationales and retrain" is exactly rejection-sampling SFT with an outcome reward. Outcome-reward RL on reasoning traces (as in o1/R1-style training) is its policy-gradient generalization.
- Quiet-STaR already had several ingredients of later thinking models: special thought-delimiter tokens, RL (REINFORCE with a group-mean baseline, conceptually similar to the group baseline later popularized by GRPO), and "thinking helps hard tokens".
- Its weakness was compute: it thinks at *every* position. Later systems think once, before the answer, inside a `<think>` block.

### Gaps
- Exact Quiet-STaR thought lengths per figure (e.g. 24 thought tokens / 12 ahead for the best curves) were not extracted verbatim. UNVERIFIED.
- Compute-adjusted results (App. C) were not extracted.

---

## Q3. Pause tokens (2310.02226) and filler tokens (2404.15758)

### Takeaway
Pause tokens test whether "more forward passes before answering" helps on its own, without meaningful reasoning text. It helps only when `<pause>` is used in **both** pretraining and fine-tuning: the 1B model gains on 8 of 9 tasks. Adding pauses only at fine-tuning gives mild or negative effects.

"Dot by Dot" shows that meaningless filler tokens ("......") can supply real extra computation on specific algorithmic tasks. However, learning to use them is hard and needs dense supervision. This raised the concern that CoT tokens could carry hidden computation unrelated to their surface text.

### Cited Findings — Pause tokens
- **Paper:** Goyal, Ji, Rawat, Menon, Kumar, Nagarajan, "Think before you speak: Training Language Models With Pause Tokens", arXiv 2310.02226, v1 2023-10-03, ICLR 2024. — [arXiv abs](https://arxiv.org/abs/2310.02226)
- **Idea:** let the model manipulate K+M hidden vectors before emitting token K+1. A sequence of learnable `<pause>` tokens is appended to the input, and outputs are ignored until the last pause. — [arXiv abs](https://arxiv.org/abs/2310.02226)
- **Pause-pretraining:** M_pt `<pause>` tokens are inserted at uniformly random locations in C4 pretraining sequences. Standard next-token loss is applied, except that the loss on predicting the pause tokens themselves is skipped. — [paper §3](https://arxiv.org/pdf/2310.02226)
- **Pause-finetuning:** M_ft pauses are appended to the prefix. M_ft is fixed per task. — [paper §3](https://arxiv.org/pdf/2310.02226)
- **Four regimes compared:** StdPT+StdFT, StdPT+PauseFT, PausePT+StdFT, PausePT+PauseFT. — [paper §3](https://arxiv.org/pdf/2310.02226)
- **Models:** decoder-only, 1B and 130M parameters, pretrained on C4. Evaluated on 9 downstream tasks.
- **Main result (1B, PausePT+PauseFT):**
  - Gains on 8 of 9 tasks.
  - SQuAD +18% EM.
  - CommonsenseQA +8%.
  - GSM8K +1% accuracy over a baseline of 7.5%.

  — [arXiv abs](https://arxiv.org/abs/2310.02226); [paper §1](https://arxiv.org/pdf/2310.02226)
- **Key negative result:** "when we introduce `<pause>` tokens only in the downstream finetuning stage (on the standard pretrained model), we find that the gains show up in far fewer instances, and are relatively mild. In some instances, we even find a clear drop in performance." — [paper §1](https://arxiv.org/pdf/2310.02226)
- **Ablations:**
  - Appending pauses is better than prepending.
  - Each task has an optimal number of pauses.
  - Performance degrades gracefully when fewer pauses are used at inference.

  — [paper §1](https://arxiv.org/pdf/2310.02226)
- **Independent confirmation of the fine-tuning-only weakness:** in Coconut's GPT-2 experiments, a fine-tune-only "Pause Token" baseline gets GSM8K 16.4% vs No-CoT 16.5%, and ProntoQA 77.7% ±21.0 vs No-CoT 93.8%. — [Coconut Table 1](https://arxiv.org/pdf/2412.06769)

### Cited Findings — Filler tokens
- **Paper:** "Let's Think Dot by Dot: Hidden Computation in Transformer Language Models", arXiv 2404.15758, v1 2024-04-24. — [arXiv abs](https://arxiv.org/abs/2404.15758)
  - Authors: Pfau, Merrill, Bowman, from memory: UNVERIFIED.
- **Findings:**
  - Transformers "can use meaningless filler tokens (e.g., '......') in place of a chain of thought to solve two hard algorithmic tasks they could not solve when responding without intermediate tokens."
  - "Learning to use filler tokens is difficult and requires specific, dense supervision to converge."
  - The paper gives a theoretical characterization in terms of "the quantifier depth of a first-order formula".

  — [arXiv abs](https://arxiv.org/abs/2404.15758)
  - The task names (3SUM and 2SUM-Transform) are from memory: UNVERIFIED.
- **Safety framing:** filler-token use "raises concerns about large language models engaging in unauditable, hidden computations that are increasingly detached from the observed chain-of-thought tokens." — [arXiv abs](https://arxiv.org/abs/2404.15758)

### Inferences
- Together these papers separate two possible sources of CoT's benefit:
  - extra serial or parallel compute, which tokens provide regardless of content;
  - task decomposition, which the token content provides.

  Compute alone helps only in narrow settings, or when it is baked in at pretraining. This helps explain why the field moved to *meaningful* text reasoning trained with RL (o1/R1), rather than to pause tokens.
- Pause tokens are a fixed, non-adaptive budget. Budget forcing (s1) and recurrent depth (Huginn) are later ways to make the budget adjustable at test time.

### Gaps
- Exact M_pt (number or fraction of pauses in pretraining) and the per-task M_ft values were not extracted.
- Full author list and task names for 2404.15758 were not verified against the PDF.

---

## Q4. s1: Simple test-time scaling (2501.19393)

### Takeaway
s1 showed that a strong reasoning model and a clean test-time scaling curve can come from:
- SFT of Qwen2.5-32B-Instruct on only 1,000 curated reasoning traces (26 min on 16 H100s);
- **budget forcing** at decoding time: suppress the end-of-thinking delimiter and append "Wait" to extend thinking, or force the delimiter to cut it short.

s1-32B beats o1-preview on AIME24 (56.7 vs 44.6) and MATH500 (93.0 vs 85.5), but **not** on GPQA Diamond (59.6 vs 73.3).

### Cited Findings
- **Paper:** Muennighoff et al., "s1: Simple test-time scaling", arXiv 2501.19393, v1 2025-01-31, v3 2025-03-01. Code, data and model: [github.com/simplescaling/s1](https://github.com/simplescaling/s1). — [arXiv abs](https://arxiv.org/abs/2501.19393)
- **Data pipeline:**
  - 59,029 questions from 16 sources, with traces and solutions distilled from the Google Gemini 2.0 Flash Thinking API.
  - Quality filtering (API errors, formatting) leaves 51,581.
  - Difficulty filtering drops any question that Qwen2.5-7B-Instruct or Qwen2.5-32B-Instruct solves, leaving 24,496.
  - Diversity: questions are classified into Mathematics Subject Classification (MSC) domains, then sampled with a bias toward longer reasoning traces, giving 1,000 samples across 50 domains (s1K).

  — [paper §2](https://arxiv.org/pdf/2501.19393)
- **Training cost:** SFT on Qwen2.5-32B-Instruct took "26 minutes on 16 NVIDIA H100 GPUs" (about 7 H100 GPU-hours). Training on the full 59K took 394 H100 GPU-hours and was not clearly better: 59K-full scored AIME24 53.3, MATH500 92.8, GPQA 58.1 vs s1K's 50.0 / 93.0 / 57.6 without budget forcing. — [paper §5.1](https://arxiv.org/pdf/2501.19393)
  - The 59K-full and s1K numbers are from the data-ablation table (Table 2). The other ablations in that table: random 1K gives 36.7 / 90.6 / 52.0, diverse-only 26.7 / 91.2 / 54.6, longest-trace 33.3 / 90.4 / 59.6.
- **Budget forcing:**
  - Maximum: "forcefully terminating the model's thinking process" by appending the end-of-thinking token delimiter and optionally "Final Answer:".
  - Minimum: "we suppress the generation of the end-of-thinking token delimiter and optionally append the string 'Wait' to the model's current reasoning trace", which "can lead the model to double-check its answer, often fixing incorrect reasoning steps".

  — [arXiv abs](https://arxiv.org/abs/2501.19393); [paper §3.1](https://arxiv.org/pdf/2501.19393)
- **Main results** (Table 1; AIME24 / MATH500 / GPQA Diamond):

  | Model | # training examples | AIME24 | MATH500 | GPQA Diamond |
  |---|---|---|---|---|
  | o1-preview | n/a | 44.6 | 85.5 | 73.3 |
  | o1-mini | n/a | 70.0 | 90.0 | 60.0 |
  | o1 | n/a | 74.4 | 94.8 | 77.3 |
  | Qwen2.5-32B-Instruct | n/a | 26.7 | 84.0 | 49.0 |
  | QwQ-32B | n/a | 50.0 | 90.6 | 54.5 |
  | r1 | ≫800K | 79.8 | 97.3 | 71.5 |
  | r1-distill | 800K | 72.6 | 94.3 | 62.1 |
  | Sky-T1 | 17K | 43.3 | 82.4 | 56.8 |
  | Bespoke-32B | 17K | 63.3 | 93.0 | 58.1 |
  | s1 without budget forcing | 1K | 50.0 | 92.6 | 56.6 |
  | **s1-32B** | 1K | **56.7** | **93.0** | **59.6** |

  — [paper Table 1](https://arxiv.org/pdf/2501.19393)
- **Extrapolation with budget forcing:** AIME24 rises from 50% to 57%. — [arXiv abs](https://arxiv.org/abs/2501.19393)
  - Figure 4 shows gains up to suppressing the end-of-thinking delimiter about 6 times, then a flattening. "Suppressing the end-of-thinking token delimiter too often can lead the model into repetitive loops." Context-window limits also cap scaling. — [paper §3, §4](https://arxiv.org/pdf/2501.19393)
- **Ablation of control methods** (AIME24, Table 3):

  | Method | Control | Scaling slope | Performance |
  |---|---|---|---|
  | Budget forcing | 100% | 15 | 56.7 |
  | Token-conditional control (TCC) | 40% | −24 | 40.0 |
  | TCC + budget forcing | 100% | 13 | 40.0 |
  | Step-conditional control (SCC) | 60% | 3 | 36.7 |
  | SCC + budget forcing | 100% | 6 | 36.7 |
  | Class-conditional control | 50% | 25 | 36.7 |
  | Rejection sampling | 100% | −35 | 40.0 |

  — [paper Table 3](https://arxiv.org/pdf/2501.19393)
  - The paper's explanations:
    - The model "cannot reliably count tokens", so token-conditional control fails.
    - Under step-conditional control the model "learns to hack its way around the compute constraint".
    - Rejection sampling shows *inverse* scaling, because shorter generations were more often correct.

    — [paper §5.2](https://arxiv.org/pdf/2501.19393)
- **Extension string:** "Wait" generally gave the best performance among extension strings. Table 4 compares no string, "Alternatively", "Hmm" and "Wait". — [paper Table 4](https://arxiv.org/pdf/2501.19393)
- **s1.1**, released 7 days after s1:
  - Same 1K questions, with traces regenerated by DeepSeek-R1 (s1K-1.1).
  - Without budget forcing: MATH500 94.4, GPQA 60.6, AIME24 56.7, AIME25 50.0.
  - With "Wait" ×2: 95.4 / 63.6 / 56.7 / 50.0.
  - Distilling from Claude 3.7 was worse than from R1 (not reported).

  — [paper App. A, Table 5](https://arxiv.org/pdf/2501.19393)

### Inferences
- s1 (like LIMO, 817 examples, listed in s1 Table 5) suggests that SFT on a small amount of high-quality long-CoT data mainly *elicits* a reasoning format the pretrained base already supports. The heavy lifting comes from the base model and from the teacher (Gemini/R1), so s1 is distillation, not RL discovery.
- Budget forcing is the simplest explicit "test-time compute knob" over a `<think>` block. It is the textual counterpart of choosing the recurrence depth in Huginn or the number of continuous thoughts in Coconut.
- Note the honest caveat: s1-32B does not beat o1-preview on GPQA Diamond (59.6 vs 73.3). "Exceeds o1-preview by up to 27%" refers to competition math only.

### Gaps
- The exact per-step AIME24 values for the budget-forcing curve in Fig. 4 were not extracted.

---

## Q5. Latent (non-text) reasoning: Coconut, recurrent depth (Huginn), and 2025–2026 follow-ups

### Takeaway
Two main families exist:
- **Continuous-thought CoT** (Coconut and descendants): feed the last hidden state back as the next input embedding instead of decoding a token.
- **Depth recurrence / looped models** (Huginn, Ouro): iterate a shared block more times at test time.

Coconut beats CoT on search-heavy logic (ProsQA 97.0% vs 77.5%) but trails CoT on GSM8K (34.1% vs 42.9%), and gains shrink on Llama 3-8B. Huginn (3.5B, 800B tokens) shows test-time scaling purely through recurrence.

2025 follow-ups closed part of the gap to CoT:
- CODI matches CoT on GSM8K at GPT-2 scale;
- Ouro LoopLM is pretrained on 7.7T tokens;
- RL-based hybrids appeared (HRPO, CoLaR).

2026 work is dominated by (a) probabilistic or RL formulations of latent thoughts (NF-CoT, Latent Thought Flow) and (b) critiques and audits showing that latent chains often are not actually used, plus safety and monitorability concerns.

### Cited Findings — Coconut
- **Paper:** Hao, Sukhbaatar, Su, Li, Hu, Weston, Tian (Meta FAIR), "Training Large Language Models to Reason in a Continuous Latent Space", arXiv 2412.06769, v1 2024-12-09, v4 2026-08-23, COLM 2025. — [arXiv abs](https://arxiv.org/abs/2412.06769)
- **Mechanism:**
  - "Utilizes the last hidden state of the LLM as a representation of the reasoning state, termed 'continuous thought'... we feed it back to the model as the next input embedding directly in the continuous space."
  - `<bot>`/`<eot>` tokens bracket latent mode. — [arXiv abs](https://arxiv.org/abs/2412.06769); [paper §3](https://arxiv.org/pdf/2412.06769)
- **Training curriculum** (inspired by iCoT, Deng et al. 2024):
  - Stage 0 trains on normal CoT.
  - At stage k, the first k reasoning steps are replaced by k×c continuous thoughts.
  - The optimizer state is reset between stages.
  - n latent thoughts require n+1 forward passes, so training is sequential.
  - To end latent mode the paper considered a binary classifier or fixed-length padding, and used fixed padding. — [paper §3](https://arxiv.org/pdf/2412.06769)
- **Setup:** GPT-2 base. c = 2 for GSM8K (3 stages plus a final stage); c = 1 with 6 stages for ProntoQA/ProsQA; 5 epochs per stage. — [paper §4](https://arxiv.org/pdf/2412.06769)
- **Results** (Table 1; accuracy % / number of generated tokens):

  | Method | GSM8K | ProntoQA | ProsQA |
  |---|---|---|---|
  | CoT | 42.9 / 25.0 | 98.8 / 92.5 | 77.5 / 49.4 |
  | No-CoT | 16.5 / 2.2 | 93.8 / 3.0 | 76.7 / 8.2 |
  | iCoT | 30.0 / 2.2 | 99.8 / 3.0 | 98.2 / 8.2 |
  | Pause Token | 16.4 / 2.2 | 77.7 / 3.0 | 75.9 / 8.2 |
  | **Coconut** | **34.1 / 8.2** | **99.8 / 9.0** | **97.0 / 14.2** |
  | Coconut without curriculum | 14.4 / 8.2 | 52.4 / 9.0 | 76.1 / 14.2 |

  — [paper Table 1](https://arxiv.org/pdf/2412.06769)
- **Inference time** (seconds; Table 4):

  | Method | GSM8K | ProntoQA | ProsQA |
  |---|---|---|---|
  | No-CoT | 0.03 | 0.03 | 0.08 |
  | CoT | 0.26 | 0.85 | 0.47 |
  | Coconut | 0.09 | 0.11 | 0.15 |

  — [paper App.](https://arxiv.org/pdf/2412.06769)
- **Emergent "BFS":** continuous thoughts "can encode multiple alternative next steps, allowing the model to perform a breadth-first search (BFS) rather than committing prematurely to a single deterministic path as in CoT". — [arXiv abs](https://arxiv.org/abs/2412.06769)
- **Larger models** (App. C.2, in the later version), GSM8K with c = 1, no-CoT → Coconut:
  - Llama 3.2-3B: 26.0 → 31.7.
  - Llama 3-8B: 42.2 → 43.6.
  - The authors say gains are "not as pronounced", possibly because "larger models have already undergone extensive language-focused pre-training", and that "universally surpassing language-based CoT likely requires significant research efforts dedicated to latent space pre-training." — [paper App. C.2](https://arxiv.org/pdf/2412.06769)
- **Stability:** using c = 3 caused "a sharp spike in training loss, causing instability". — [paper App. C.1](https://arxiv.org/pdf/2412.06769)
- **Theory:** "Reasoning by Superposition" (Zhu et al., arXiv 2505.12514, 2025-05-18) proves that a 2-layer transformer with D continuous-CoT steps solves directed-graph reachability (D = graph diameter). The best known discrete-CoT construction for constant-depth transformers needs O(n²) steps. Each continuous thought is "a superposition state that encodes multiple search frontiers simultaneously". — [arXiv abs](https://arxiv.org/abs/2505.12514)

### Cited Findings — Recurrent depth (Huginn)
- **Paper:** Geiping et al., "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach", arXiv 2502.05171, v1 2025-02-07. Model: [huggingface.co/tomg-group-umd/huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125). Code: [github.com/seal-rg/recurrent-pretraining](https://github.com/seal-rg/recurrent-pretraining). — [arXiv abs](https://arxiv.org/abs/2502.05171)
- **Architecture:**
  - A prelude P embeds the input into latent space.
  - A shared core recurrent block R is iterated r times from a random initial state.
  - A coda C un-embeds the result.
  - About 1.5B parameters are in the prelude and head, 1.5B in the core block, and 0.5B in tied embeddings (3.5B total).
- **Training:**
  - r is sampled per step with mean r̄ = 32.
  - Truncated backprop through the last k = 8 iterations.
  - 800B tokens on ORNL's Frontier (AMD MI250X).
  - Early runs failed with hidden-state collapse. — [paper §3–4](https://arxiv.org/pdf/2502.05171)
- **Claims:** no specialized CoT data needed; small context windows work; it "can capture types of reasoning that are not easily represented in words". Performance improves "up to a computation load equivalent to 50 billion parameters". — [arXiv abs](https://arxiv.org/abs/2502.05171)
- **Test-time scaling evidence:**
  - GSM8K CoT (flexible/strict extract): r = 1 gives 0.00/0.00; r = 32 gives 34.80/42.08 with a system prompt.
  - ARC-Easy rises from 49.07 (r = 4) to 65.11 (r = 8) to 69.49 (r = 16). — [paper Tables 1–2, App.](https://arxiv.org/pdf/2502.05171)
  - The paper also reports emergent latent-space structures such as "orbiting" when responding to prompts. — [paper §1](https://arxiv.org/pdf/2502.05171)
- **Critique:** "Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer" (arXiv 2507.02199, 2025-07-02), probing Huginn-3.5B on arithmetic, found:
  - "limited evidence of interpretable latent CoT";
  - probing inconsistencies across recurrent blocks;
  - that "increasing recurrence depth yields only marginal gains and falls well short of models that explicitly externalize" reasoning.

  — [arXiv abs](https://arxiv.org/abs/2507.02199)

### Cited Findings — Key 2025 follow-ups
- **CODI** (arXiv 2502.21074, 2025-02-28): self-distillation that aligns hidden states of a designated token between an explicit-CoT teacher task and an implicit-CoT student task. It is "the first implicit CoT approach to match the performance of explicit CoT on GSM8k at the GPT-2 scale", with 3.1× compression and +28.2% over the previous SOTA implicit method. — [arXiv abs](https://arxiv.org/abs/2502.21074)
- **SoftCoT** (arXiv 2502.12134, 2025-02-17): a frozen small assistant model generates "soft thought tokens", projected into a frozen LLM's embedding space with a trainable projection. This avoids full fine-tuning and catastrophic forgetting. — [arXiv abs](https://arxiv.org/abs/2502.12134)
- **Soft Thinking** (arXiv 2505.15778, 2025-05-21): training-free. Generates "concept tokens" as a probability-weighted mixture of token embeddings. — [arXiv abs](https://arxiv.org/abs/2505.15778)
- **CoLaR** (arXiv 2505.16552, 2025-05-22):
  - SFT with a "next compressed embedding prediction" objective and a random compression factor, then RL using the latent head's stochasticity.
  - The compression factor can be set at inference by prompting.
  - The abstract reports a 14.1% gain; the comparison baseline was cut off in the extracted abstract and was not checked. — [arXiv abs](https://arxiv.org/abs/2505.16552)
- **HRPO** (arXiv 2505.18454, 2025-05-24): RL-based hybrid latent reasoning. A learnable gate mixes prior hidden states into sampled-token embeddings, starting from mostly token embeddings. Token sampling keeps stochasticity for RL. — [arXiv abs](https://arxiv.org/abs/2505.18454)
- **Ouro / LoopLM** (arXiv 2510.25741, 2025-10-29):
  - Pretrained looped LMs with an entropy-regularized objective for learned depth, scaled to 7.7T tokens.
  - "Ouro 1.4B and 2.6B models... match the results of up to 12B SOTA LLMs".
  - The advantage comes from "superior knowledge manipulation" rather than knowledge capacity.
  - Loop traces are "more aligned with final outputs than explicit CoT". — [arXiv abs](https://arxiv.org/abs/2510.25741)
- **Monitorability concern:** "Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety" (arXiv 2507.11473, 2025-07-15, a multi-lab position paper) argues that text CoT lets us monitor "for the intent to misbehave". It recommends that developers "consider the impact of development decisions on CoT monitorability", which applies directly to moves toward latent reasoning. — [arXiv abs](https://arxiv.org/abs/2507.11473)

### Cited Findings — 2026 developments (flagged as 2026)
- **[2026] Ulterior Motives / MoralChain** (arXiv 2604.23460, 2026-04-25, ICLR 2026 per PDF header):
  - Benchmark of 12,000 scenarios.
  - Backdoored continuous-thought models "can exhibit misaligned latent reasoning while producing aligned outputs".
  - Aligned and misaligned latents occupy geometrically distinct regions, and linear probes can detect "armed-but-benign" states. — [arXiv abs](https://arxiv.org/abs/2604.23460)
- **[2026] Unlocking the Black Box of Latent Reasoning** (arXiv 2606.01243, 2026-05-31):
  - Probes find that latent vectors encode "compressed, faithful representations of reasoning steps, with early vectors acting as critical causal hubs".
  - Training-free decode-time interventions improve accuracy.
  - Tested on Coconut/CODI-style models; that detail comes from a search snippet: UNVERIFIED. — [arXiv abs](https://arxiv.org/abs/2606.01243)
- **[2026] NF-CoT: Latent Reasoning with Normalizing Flows** (arXiv 2606.06447, 2026-06-04):
  - A TARFlow-style normalizing-flow head inside the LLM gives tractable likelihoods over continuous thoughts.
  - This keeps left-to-right generation, sampling, KV-cache compatibility and policy-gradient trainability, which earlier latent methods lost. — [arXiv abs](https://arxiv.org/abs/2606.06447)
  - Reported code-generation gains over explicit CoT come from a search snippet only: UNVERIFIED.
- **[2026] Latent Thought Flow (LTF)** (arXiv 2606.16222, 2026-06-15):
  - A continuous GFlowNet over variable-length latent trajectories, matching a reward-induced posterior over answer quality and compute cost.
  - "+9.5% accuracy while reducing reasoning length by 27.2% on average compared with strong latent reasoning baselines". — [arXiv abs](https://arxiv.org/abs/2606.16222)
- **[2026] What Makes a Latent Thought Valid?** (arXiv 2606.27378):
  - Formalizes four properties: causality, minimality, separability, stability.
  - "Training-free methods fail all four properties and do not encode the reasoning they are meant to replace, whereas trained methods generally improve substitution." — [arXiv abs](https://arxiv.org/abs/2606.27378)
  - Metadata anomaly: the arXiv API lists the published date as 2026-05-07, which does not match the 2606 ID prefix. Treat the date as uncertain.
- **[2026] CALR** (arXiv 2610.07175, 2026-10-05):
  - *Visual* latent reasoning via render-of-thought compression.
  - Finds that continuous latents influence answers "despite collapsed reasoning content", while discrete latents keep content that answer prediction "largely bypasses".
  - A 26.0-point gain over a comparable continuous method comes from a search snippet: UNVERIFIED. — [arXiv abs](https://arxiv.org/abs/2610.07175)
- **[2026] Does Latent Chain-of-Thought Actually Reason?** (arXiv 2610.21182, 2026-10-15):
  - 21 model-task configurations.
  - "On logical tasks, COCONUT often carries an answer that is already readable before the chain begins. Its states settle early, and deleting the chain leaves predictions almost unchanged."
  - "Even an ordered chain can act as a placeholder."
  - On arithmetic, all tested recipes depend on chain content. — [arXiv abs](https://arxiv.org/abs/2610.21182)
- **[2026] Rethinking Fixed-Horizon Latent Reasoning** (arXiv 2611.24001, 2026-11-18):
  - Running latent CoT to the full preset horizon "may in fact degrade reasoning performance".
  - An adaptive horizon gives up to +7.2 points and −29.0% latent compute on arithmetic benchmarks. — [arXiv abs](https://arxiv.org/abs/2611.24001)

### Inferences
- **Known limitations of latent reasoning**, synthesized from the sources above:
  1. On language-heavy math it still trails or only matches text CoT at small scale (Coconut 34.1 vs CoT 42.9 on GSM8K; CODI matches only at GPT-2 scale).
  2. Gains shrink on pretrained LLMs (Llama 3-8B: +1.4 pts).
  3. Training is sequential and curriculum-dependent, and unstable when too many thoughts are added at once.
  4. Deterministic latents conflict with sampling-based RL, which motivated HRPO, CoLaR, NF-CoT and LTF.
  5. Faithfulness and "is the chain used?" are contested. In the 2026 audits (2610.21182, 2606.27378), Coconut chains on logic tasks are often bypassed.
  6. Monitorability and safety are lost relative to text CoT (2507.11473, 2604.23460).
- **The 2026 trend:** making latent thoughts *stochastic and RL-trainable* (flows, GFlowNets), and auditing whether latents are causally used. No 2026 primary source found shows a frontier-scale latent reasoner beating text-CoT reasoning models on AIME/GPQA-type benchmarks. Frontier `<think>` models remain text-based as far as public sources show.
- **How the two families map onto earlier ideas:**
  - Recurrent depth (Huginn, Ouro) is the scalable descendant of "more compute per token", like pause tokens, and needs pretraining, as pause tokens did.
  - Coconut is the descendant of CoT/iCoT distillation into hidden states.

### Gaps
- No verified frontier-lab disclosure of latent reasoning in production models as of Dec 2026. Unknown; not found.
- Headline numbers for NF-CoT, CALR and CoLaR beyond the abstract text were not verified against the full papers.
- Coconut v4 (2026-08-23) changes beyond App. C.2 were not diffed against v1.

---

## Q6. OpenAI o1, "Learning to Reason with LLMs" (Sept 12, 2024)

### Takeaway
OpenAI disclosed that o1 is trained with large-scale RL to "think productively" using a chain of thought. It showed log-scale plots in which accuracy rises with both train-time RL compute and test-time thinking compute, gave strong benchmark numbers, and explained why it hides the raw CoT. It disclosed no algorithm, data, architecture or compute details. This opacity is what prompted open replications (s1 cites it explicitly) and DeepSeek-R1.

### Cited Findings
- **Publication:** "Learning to Reason with LLMs", OpenAI, 2024-09-12. — [OpenAI](https://openai.com/index/learning-to-reason-with-llms/)
- **RL disclosure:** o1 is "trained with reinforcement learning to perform complex reasoning". "Our large-scale reinforcement learning algorithm teaches the model how to think productively using its chain of thought in a highly data-efficient training process." — [OpenAI](https://openai.com/index/learning-to-reason-with-llms/)
- **Scaling:** performance "consistently improves with more reinforcement learning (train-time compute) and with more time spent thinking (test-time compute)". This is shown as two AIME accuracy plots with log-scale compute axes. — [OpenAI](https://openai.com/index/learning-to-reason-with-llms/)
- **AIME 2024:**
  - GPT-4o: 12% (1.8/15).
  - o1: 74% (11.1/15) with a single sample, 83% (12.5/15) with consensus over 64 samples, 93% (13.9/15) when re-ranking 1,000 samples with a learned scoring function.
  - The appendix lists o1-preview at 44.6 pass@1 and 56.7 cons@64, and o1 at 74.4 / 83.3.
  - The fetched page lists GPT-4o at 9.3 pass@1 in the appendix vs "12%" in the text. This is an internal inconsistency on the page as fetched. — [OpenAI](https://openai.com/index/learning-to-reason-with-llms/)
- **Codeforces Elo:**

  | Model | Elo (percentile) |
  |---|---|
  | GPT-4o | 808 (11th) |
  | o1-preview | 1258 (62nd) |
  | o1 | 1673 (89th) |
  | o1-ioi | 1807 (93rd) |

  — [OpenAI](https://openai.com/index/learning-to-reason-with-llms/)
- **GPQA Diamond:** o1 77.3 pass@1 (78.0 cons@64) vs GPT-4o 50.6. The page says o1 "surpassed the performance of those human experts" (recruited PhDs), without giving the expert score on the page. — [OpenAI](https://openai.com/index/learning-to-reason-with-llms/)
- **IOI 2024:**
  - A model fine-tuned from o1 scored 213 points (49th percentile) under contest rules: 50 submissions per problem, 10 hours, 6 problems.
  - Random selection of submissions would have averaged about 156 points.
  - With 10,000 submissions per problem it scored 362.14, above the gold threshold. — [OpenAI](https://openai.com/index/learning-to-reason-with-llms/)
- **Hidden CoT:**
  - A hidden CoT allows monitoring, because "we cannot train any policy compliance or user preferences onto the chain of thought".
  - OpenAI decided "not to show the raw chains of thought to users", weighing user experience, competitive advantage and monitoring.
  - Users see "a model-generated summary of the chain of thought". — [OpenAI](https://openai.com/index/learning-to-reason-with-llms/)
- **Not disclosed:** RL algorithm, reward design (outcome vs process; use of PRMs), training data, model size or architecture, compute amounts, and how test-time compute is controlled or scaled. The page also shows some example CoTs. — [OpenAI](https://openai.com/index/learning-to-reason-with-llms/)
- **Current status:** the fetched page now carries a banner saying o1-preview and o1-mini are retired from the API and o1 is deprecated. — [OpenAI](https://openai.com/index/learning-to-reason-with-llms/)

### Inferences
- o1 united the earlier strands:
  - STaR-like learning from self-generated reasoning, at scale, with RL;
  - CoT-as-compute (Wei/Kojima);
  - test-time scaling (later reproduced simply by s1's budget forcing);
  - possibly verifiers, given "re-ranking 1000 samples with a learned scoring function", in the style of the PRM/ORM work in Q7.
- The hidden-CoT-for-monitoring rationale foreshadows the 2025 monitorability paper (2507.11473). It also explains why latent reasoning is considered a safety trade-off.

### Gaps
- Whether o1 used process reward models during training is not disclosed. Any claim either way is UNVERIFIED.

---

## Q7. Process reward models: "Let's Verify Step by Step" (2305.20050)

### Takeaway
OpenAI (2023) showed that step-level human feedback (process supervision) trains a better reward model than final-answer feedback (outcome supervision) for best-of-N selection on MATH: 78.2% vs 72.4% (majority voting 69.6%), with generator and reward models fine-tuned from GPT-4. It released PRM800K. This is the verifier side of the "think, then check" paradigm and a key context for o1-era speculation.

### Cited Findings
- **Paper:** Lightman et al., "Let's Verify Step by Step", arXiv 2305.20050, v1 2023-05-31. — [arXiv abs](https://arxiv.org/abs/2305.20050)
- **Definitions:** outcome supervision gives feedback on the final result; process supervision gives feedback on each intermediate step. — [arXiv abs](https://arxiv.org/abs/2305.20050)
- **Setup:** large-scale models are fine-tuned from base GPT-4. Small-scale models are similar but with about 200× less pretraining compute. — [paper §2](https://arxiv.org/pdf/2305.20050)
- **Headline:** best-of-1860 on a representative subset of the MATH test set:

  | Method | % solved |
  |---|---|
  | ORM | 72.4 |
  | PRM | 78.2 |
  | Majority voting | 69.6 |

  — [paper Fig. 3](https://arxiv.org/pdf/2305.20050)
- **Active learning:** gives "a 2.6× improvement in the data efficiency of process supervision". — [paper §1](https://arxiv.org/pdf/2305.20050)
- **PRM800K:** 800K step-level labels across 75K solutions to 12K problems. — [paper §2.4](https://arxiv.org/pdf/2305.20050)

### Inferences
- PRMs operate at selection time (best-of-N), which is a form of parallel test-time scaling, as opposed to o1/s1's sequential "think longer".
- STaR (outcome-filtered) and the PRM paper (step-verified) bracket the two reward choices that later reasoning-RL work had to pick between.
- DeepSeek-R1 (arXiv 2501.12948, Jan 2025; covered by other researchers) publicly reported using rule-based outcome rewards rather than neural PRMs, citing reward hacking. This is stated here as context, not re-verified in this note: UNVERIFIED in this note.

### Gaps
- Whether PRMs were used in o1 training is not public (see Q6).
- PRM800K's later use in open reasoning-RL pipelines was not surveyed here.
