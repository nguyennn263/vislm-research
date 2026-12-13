# How reasoning ("thinking") LLMs are trained: best explanatory resources and what changed in 2026

Research date: 2026-12-13. Verification legend:
- **[fetched]**: I opened the page and checked it in this session.
- **[search-verified]**: confirmed from search-result snippets of the primary page or publisher, but the page was not opened.
- **[prior knowledge]**: a well-known resource I did not re-check in this session (the link is believed correct). Click it before citing.
- **UNVERIFIED**: only secondary coverage, or the sources conflict.

---

## (A) Curated explanatory resources (pre-2026 classics + 2026 books)

### Takeaway
For a seminar, the best sequence is:
1. **Start with intuition:** Grootendorst's visual guide and Raschka's "Understanding Reasoning LLMs".
2. **Then the conceptual deep dive:** Lilian Weng's "Why We Think".
3. **Then the primary recipe papers:** OpenAI o1 blog, DeepSeek-R1 (arXiv/Nature) and DeepSeekMath (GRPO).
4. **Then the two books:** Raschka's *Build a Reasoning Model (From Scratch)* for code, and Lambert's *RLHF Book* chapter 7 for the RLVR/post-training framing.
5. **Use surveys as reference maps.**

### Cited Findings

**Beginner-friendly (visual / conceptual)**
- **Maarten Grootendorst, "A Visual Guide to Reasoning LLMs"** (Feb 2025; subtitle "Exploring Test-Time Compute Techniques and DeepSeek-R1"). It has more than 40 custom figures and contrasts train-time with test-time compute. Use it for intuition and for figures to reuse in slides. Beginner level. — [newsletter.maartengrootendorst.com](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-reasoning-llms) [search-verified]
  - Related: Grootendorst & Alammar's O'Reilly book *An Illustrated Guide to AI Agents* has a reasoning chapter. — [O'Reilly ch. 3](https://www.oreilly.com/library/view/an-illustrated-guide/9798341662681/ch03.html) [search-verified]
- **Sebastian Raschka, "Understanding Reasoning LLMs"** (Ahead of AI magazine, early Feb 2025). It covers the four main ways to build or improve reasoning models: inference-time scaling, pure RL, SFT + RL, and distillation. It walks through the DeepSeek-R1 / R1-Zero / distill pipeline. Use it as the clearest single overview. Beginner to intermediate. — [magazine.sebastianraschka.com](https://magazine.sebastianraschka.com/p/understanding-reasoning-llms) [search-verified]
- **Sebastian Raschka, "The State of Reinforcement Learning for LLM Reasoning"** (Apr 2025). It explains PPO, GRPO, RLHF vs RLVR, and summarises the papers that followed R1. Use it to bridge from intuition to the algorithms. Intermediate. — [magazine.sebastianraschka.com](https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training) [prior knowledge]
- **Sebastian Raschka, "The State of LLM Reasoning Model Inference"** (Mar 2025) is a companion piece on inference-time scaling methods. — [magazine.sebastianraschka.com](https://magazine.sebastianraschka.com/p/state-of-llm-reasoning-and-inference-scaling) [prior knowledge]
- **Raschka, "The State of LLMs 2025: Progress, Problems, and Predictions"** (end of 2025). It describes 2025 as "dominated by reasoning models using RLVR and GRPO" and predicts that RLVR will extend beyond math and code, together with more inference-time scaling. Use it as a year-in-review slide. — [magazine.sebastianraschka.com](https://magazine.sebastianraschka.com/p/state-of-llms-2025) [search-verified]
- **Raschka's 2026 slides, "From Conventional LLMs to Reasoning Models to Agents"** (Aug 2026). They frame reasoning models as "chattier" LLMs, say that "even 'just' RLVR works", and discuss reasoning as an on/off switch. These are ready-made slide material. — [PDF](https://sebastianraschka.com/pdf/slides/2026-08-llms-to-reasoning-to-agents.pdf) [search-verified]
  - Also from Raschka: the podcast "State of LLMs 2026: RLVR, GRPO, Inference Scaling" (MAD Podcast, 29 Jan 2026). — [Pocket Casts](https://pocketcasts.com/podcast/the-mad-podcast-with-matt-turck/dcd23b10-d238-013b-f46f-0acc26574db2/state-of-llms-2026-rlvr-grpo-inference-scaling-sebastian-raschka/1ad6b30b-2923-475f-ab30-8f9ba27f51a1) [search-verified]
- **Andrej Karpathy, "Deep Dive into LLMs like ChatGPT"** (YouTube, Feb 2025, about 3.5 h). The later part covers RL, "thinking" models and DeepSeek-R1 for a general audience. Beginner level. — [YouTube](https://www.youtube.com/watch?v=7xTGNNLPyMI) [prior knowledge]

**Deep / conceptual**
- **Lilian Weng, "Why We Think"** (Lil'Log, **May 1, 2025**). Its sections are:
  - Motivation
  - Thinking in Tokens
  - Thinking in Continuous Space
  - Thinking as Latent Variables
  - Scaling Laws for Thinking Time
  - What's for Future

  It is the best single deep treatment of test-time compute, CoT, RL for reasoning, latent / continuous thinking and faithfulness. It is dense and reference-heavy, so it suits advanced readers. — [lilianweng.github.io](https://lilianweng.github.io/posts/2025-05-01-thinking/) [fetched]
- **Nathan Lambert, *Reinforcement Learning from Human Feedback* (The RLHF Book)**:
  - **Free web version:** [rlhfbook.com](https://rlhfbook.com). Also on arXiv as [2504.12501](https://arxiv.org/abs/2504.12501), with multiple versions up to at least v7.
  - **Print edition:** Manning, July 2026, 312 pages, ISBN 9781633434301, foreword by Thomas Wolf. The changelog says final polish for print was done in April 2026. — [Manning](https://manning.com/books/reinforcement-learning-from-human-feedback); [GitHub](https://github.com/natolambert/rlhf-book) [search-verified]
  - **Chapter 7, "Reasoning and Inference-Time Scaling":** sections on the role of RLVR, the origins of new reasoning models, why RL works now, RL training vs inference-time scaling, and the future of RLVR beyond reasoning. This is the best "textbook" chapter on RLVR. — [rlhfbook.com/c/07-reasoning](https://rlhfbook.com/c/07-reasoning) [search-verified]
  - **Teaching material:** lecture slides "Lecture 5: The Rise of Reasoning Models" and a SALA-2026 tutorial. These are useful as a template for a seminar. — [lec5](https://rlhfbook.com/teach/course/lec5-chap7/); [SALA-2026](https://rlhfbook.com/teach/SALA-2026/) [search-verified]
  - **Interconnects blog** (interconnects.ai): ongoing commentary on RLVR and open reasoning recipes such as Tülu 3 and OLMo. I did not isolate a specific 2026 reasoning post (see Gaps). — [interconnects.ai](https://www.interconnects.ai) [prior knowledge]

**Hands-on (code)**
- **Sebastian Raschka, *Build a Reasoning Model (From Scratch)***:
  - **Publisher and edition:** Manning, ISBN 9781633434677. The print edition was slated for about July 1, 2026 (Manning); O'Reilly lists June 2026. Page counts differ: 440 at Manning vs 528 for the MEAP early-access edition on the author's site.
  - **Content:** starts from a pretrained LLM and covers evaluation, inference-time scaling, RL (GRPO-style) and distillation in PyTorch. An appendix ties the code to Qwen3.
  - **Code:** official repo rasbt/reasoning-from-scratch (about 4.4k stars), plus a pip package `reasoning-from-scratch`.
  - **Level:** the best hands-on resource, intermediate.
  - Links: [Manning](https://manning.com/books/build-a-reasoning-model-from-scratch); [companion hub](https://sebastianraschka.com/reasoning-from-scratch/); [GitHub](https://github.com/rasbt/reasoning-from-scratch) [search-verified]
- **Hugging Face Open-R1**: a fully open reproduction of DeepSeek-R1. Blog launched about Jan 2025.
  - **Status:** step 1 (distillation) was completed on 2025-05-26, with the release of *Mixture-of-Thoughts* (350k verified R1 traces) and *OpenR1-Distill-7B*.
  - **Code:** `grpo.py` trainer in the repo.
  - Links: [GitHub huggingface/open-r1](https://github.com/huggingface/open-r1) [search-verified]; [blog](https://huggingface.co/blog/open-r1) [prior knowledge]
- **HF "Mini-R1" tutorial**: reproduces R1's "aha moment" with GRPO on the Countdown game, on 4×H100. A small, teachable demo. — [huggingface.co/blog/open-r1/mini-r1-contdown-game](https://huggingface.co/blog/open-r1/mini-r1-contdown-game) [search-verified]
- **HF Cookbook, "Post training an LLM for reasoning with GRPO in TRL"** (NuminaMath-TIR). A runnable notebook; good beginner hands-on. — [HF cookbook](https://huggingface.co/learn/cookbook/en/fine_tuning_llm_grpo_trl) [search-verified]
- **HF Reasoning Course** (a cohort of the HF LLM/NLP course focused on reasoning fine-tuning). Its schedule dates from early 2025, so it may be stale. — [reasoning-course README](https://www.huggingface.co/spaces/reasoning-course/README/blob/main/README.md) [search-verified]
- **Sergio Paniego (Hugging Face), "How frontier models train on outcomes in 2026"** (Aug 10, 2026). It compares the RL sections of frontier technical reports:
  - GRPO → DAPO / Dr. GRPO / GSPO / CISPO
  - hybrid rewards, agentic RL in sandboxes, and RL followed by on-policy distillation
  - TRL's `GRPOTrainer` now defaults to `loss_type="dapo"`

  It is the best 2026 bridge from classics to the current state. Intermediate level. — [huggingface.co/blog/sergiopaniego/agentic-rl-2026](https://huggingface.co/blog/sergiopaniego/agentic-rl-2026) [fetched]

**Primary sources (classics)**
- **OpenAI, "Learning to Reason with LLMs"** (Sept 12, 2024; the o1 announcement). It shows RL-trained CoT with performance that scales with train-time RL compute and with test-time thinking compute, and explains hidden CoT. Short and essential. — [openai.com](https://openai.com/index/learning-to-reason-with-llms/) [prior knowledge]
- **DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"**: arXiv [2501.12948](https://arxiv.org/abs/2501.12948) (Jan 2025). Peer-reviewed version in *Nature* 645 (published Sept 17, 2025). It covers R1-Zero (pure RL with GRPO and rule-based rewards), the multi-stage R1 pipeline, and distillation into small models. — [Nature](https://www.nature.com/articles/s41586-025-09422-z) [prior knowledge]
- **DeepSeekMath (GRPO origin)**: arXiv [2402.03300](https://huggingface.co/papers/2402.03300). — cited in [Paniego](https://huggingface.co/blog/sergiopaniego/agentic-rl-2026) [fetched]
- **Algorithm papers commonly taught after GRPO** (all cited in Paniego's blog — [link](https://huggingface.co/blog/sergiopaniego/agentic-rl-2026) [fetched]):
  - DAPO [2503.14476](https://huggingface.co/papers/2503.14476): Clip-Higher, dynamic sampling, token-level loss, overlong shaping
  - Dr. GRPO [2503.20783](https://huggingface.co/papers/2503.20783): fixes a length bias
  - GSPO [2507.18071](https://huggingface.co/papers/2507.18071): sequence-level ratios (Qwen)
  - CISPO [2506.13585](https://huggingface.co/papers/2506.13585): clips IS weights (MiniMax-M1)
  - Magistral [2506.10910](https://huggingface.co/papers/2506.10910)

**Survey papers (reference maps)**
- **"A Survey of Reinforcement Learning for Large Reasoning Models"** (Zhang et al., about 39 authors, Tsinghua C3I). arXiv [2509.08827](https://arxiv.org/abs/2509.08827), at v3 or later. It is the most comprehensive RL-for-LRM survey and has a maintained paper list. — [GitHub Awesome-RL-for-LRMs](https://github.com/TsinghuaC3I/Awesome-RL-for-LRMs) [search-verified]
- **"Towards Large Reasoning Models: A Survey of Reinforced Reasoning with LLMs"** (Xu, Li et al.). arXiv [2501.09686](https://arxiv.org/abs/2501.09686); published in *Patterns* (2025). [search-verified]
- **"From System 1 to System 2: A Survey of Reasoning LLMs"**. arXiv [2502.17419](https://arxiv.org/abs/2502.17419), at v4 or later. [search-verified]
- **"Reinforcement Learning Meets LLMs: A Survey… Across the LLM Lifecycle"**. arXiv [2509.16679](https://arxiv.org/abs/2509.16679). [search-verified]
- **"Towards Reasoning Era: A Survey of Long Chain-of-Thought"**, arXiv [2503.09567](https://arxiv.org/abs/2503.09567), and **"Stop Overthinking: A Survey on Efficient Reasoning"**, arXiv [2503.16419](https://arxiv.org/abs/2503.16419). [prior knowledge]
- **2026 surveys and preprints:**
  - "Rollout Efficiency in RL for Reasoning LLMs: A Taxonomy" — arXiv [2609.25463](https://arxiv.org/pdf/2609.25463)
  - "A Survey of RL for LLMs under Data Scarcity" — arXiv [2604.17312](https://arxiv.org/pdf/2604.17312)
  - "Ten Years of Reinforcement Learning (2016–2026)" — [Preprints.org](https://www.preprints.org/manuscript/202611.2848) (not peer reviewed)

  [search-verified titles only]

### Inferences
- Suggested seminar reading ladder:
  1. Grootendorst (visuals), then Raschka "Understanding Reasoning LLMs".
  2. OpenAI o1 blog and the DeepSeek-R1 paper.
  3. Raschka "State of RL for LLM Reasoning" and Lambert RLHF Book ch. 7.
  4. Weng "Why We Think".
  5. Paniego 2026 for the current state.
  6. Raschka book / Open-R1 / TRL cookbook for a live demo.
- Beginner: Grootendorst, Karpathy, Raschka "Understanding". Intermediate: Raschka State-of-RL, Raschka book, Paniego, HF cookbook. Deep: Weng, Lambert book, surveys, algorithm papers.

### Gaps
- Not re-fetched this session: the exact URL and date of Raschka's "State of RL for LLM Reasoning", the OpenAI o1 page, the Nature DOI, the Karpathy video ID and the Open-R1 blog post. They are marked [prior knowledge]; click each before citing.
- I did not identify a specific 2026 Interconnects post on reasoning or RLVR. A third-party wiki ([latent.space](https://latent.space/wiki/nathan-lambert/)) claims Lambert left Ai2 in June 2026. **UNVERIFIED.**
- No "Jay Alammar reasoning" post separate from the Grootendorst newsletter turned up. The visual guide is Grootendorst's.

---

## (B) Timeline of 2026 developments in reasoning-model training

### Takeaway
In 2026 the field moved from "RLVR on math/code with GRPO" (the 2025 paradigm) to:
- **(1) Agentic RL:** long-horizon, multi-turn rollouts in sandboxed tool environments, with persistent state and million-token contexts.
- **(2) Specialist RL then on-policy distillation:** RL builds domain experts, which are merged into one model by on-policy distillation instead of one mixed RL stage (DeepSeek-V4, MiMo-V2-Flash).
- **(3) Hybrid and process rewards:** rule-based checks plus generative or rubric reward models, dense process rewards and efficiency rewards (GLM-5, MiniMax-M2.x).
- **(4) Discrete reasoning-effort levels:** trained with per-mode length penalties, and "preserved thinking" across tool calls and turns.
- **(5) Hybrid / efficient attention:** linear-attention or compressed-attention backbones that make long-thinking rollouts cheap (Qwen3.5 Gated DeltaNet, Kimi Delta Attention, DeepSeek-V4 CSA/HCA).

GRPO is still the baseline, but most labs run modified variants (DAPO-style, CISPO, GSPO).

### Cited Findings (chronological)

**January–February 2026**
- **MiMo-V2-Flash (Xiaomi), arXiv 2601.02780, about Jan 2026.** RL is done on teacher models, followed by *multi-teacher on-policy distillation* with dense token-level rewards. — [Paniego](https://huggingface.co/blog/sergiopaniego/agentic-rl-2026) [fetched]; paper [huggingface.co/papers/2601.02780](https://huggingface.co/papers/2601.02780) [not opened]
- **GLM-5 (Zhipu / Z.ai), arXiv 2602.15763; base release dated Feb 12, 2026** per Raschka.
  - Hybrid reward system: rule-based functions, outcome reward models and generative reward models.
  - Agentic RL.
  - Links: [Paniego](https://huggingface.co/blog/sergiopaniego/agentic-rl-2026) [fetched]; [Raschka "A Dream of Spring for Open-Weight LLMs" (10 architectures Jan–Feb 2026)](https://magazine.sebastianraschka.com/p/a-dream-of-spring-for-open-weight) [search-verified]
- **Qwen3.5 (Alibaba), about Feb 2026** (exact date not verified).
  - **Architecture:** hybrid. Gated DeltaNet linear attention in a 3:1 ratio with gated full attention, plus MoE. The flagship is 397B-A17B with 60 layers; also 35B-A3B and 27B dense.
  - **RL:** Alibaba attributes the gains to "extensive scaling of virtually all RL tasks and environments" and promises a tech report.
  - **Thinking:** on by default; at least 128K context is recommended to preserve thinking.
  - **Gap:** no formal technical report with an RL recipe was found.
  - Links: [Alibaba Cloud blog "Qwen3.5: Towards Native Multimodal Agents"](https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894); [mlabonne HF blog](https://huggingface.co/blog/mlabonne/qwen35); [model card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) [search-verified]
  - Raschka's 2026 podcast frames RLVR as "unlocking" reasoning latent in base models. — [MAD Podcast, Jan 29 2026](https://pocketcasts.com/podcast/the-mad-podcast-with-matt-turck/dcd23b10-d238-013b-f46f-0acc26574db2/state-of-llms-2026-rlvr-grpo-inference-scaling-sebastian-raschka/1ad6b30b-2923-475f-ab30-8f9ba27f51a1) [search-verified]

**April 2026**
- **Kimi K2.6 (Moonshot), about April 2026.**
  - About 1T-parameter VLM reusing the K2/K2.5 architecture.
  - A "preserve thinking" mode keeps earlier reasoning tokens across turns, which Moonshot says improves coding.
  - Thinking mode at temperature 1.0.
  - Moonshot did **not** disclose training methods (per The Batch).
  - Links: [Kimi blog](https://www.kimi.com/blog/kimi-k2-6.html); [The Batch](https://www.deeplearning.ai/the-batch/kimi-k2-6-matches-open-qwen3-6-max-anddeepseek-v4-falls-just-behind-top-closed-models) [search-verified]
- **Qwen3.6 (Preview / Max), about April 2026.** It appears in benchmark comparisons ("Qwen3.6 Preview at max reasoning", tied with DeepSeek-V4-Pro). No primary Qwen3.6 documentation was found. **UNVERIFIED** beyond secondary coverage. — [The Batch](https://www.deeplearning.ai/the-batch/kimi-k2-6-matches-open-qwen3-6-max-anddeepseek-v4-falls-just-behind-top-closed-models); [DEV post "late April 2026 Chinese LLM stack"](https://dev.to/bean_bean/the-late-april-2026-chinese-llm-stack-qwen-36-deepseek-v4plus-kimi-k26-minimax-m27-glm-51-2bif) (secondary; it also names GLM-5.1 and MiniMax M2.7)
- **OpenAI GPT-5.5, April 23, 2026** (API April 24).
  - **Effort levels:** five — xhigh, high, medium, low, non-reasoning.
  - **Default:** medium effort, where GPT-5.4 defaulted to none.
  - **Comparison table:** OpenAI compares it against Claude Opus 4.7 and Gemini 3.1 Pro.
  - The Next Web calls it OpenAI's "first fully retrained base model since GPT-4.5" (secondary).
  - OpenAI discloses no training-method details.
  - Links: [OpenAI "Introducing GPT-5.5"](https://openai.com/index/introducing-gpt-5-5/); [Artificial Analysis](https://artificialanalysis.ai/articles/openai-gpt5-5-is-the-new-leading-AI-model/); [The Next Web](https://thenextweb.com/news/openai-gpt-5-5-launch-enterprise) [search-verified]
- **DeepSeek-V4 Preview, April 24, 2026.** Technical report "Towards Highly Efficient Million-Token Context Intelligence", arXiv 2606.19348, posted June 19, 2026. — [DeepSeek API news](https://api-docs.deepseek.com/news/news260424.md) [search-verified]; [report](https://huggingface.co/papers/2606.19348) [fetched]
  - **Post-training:** per-domain specialists (math, code, agents, knowledge), each trained with SFT then **GRPO** RL. Then "the mixed Reinforcement Learning (RL) stage was entirely replaced by On-Policy Distillation (OPD)": the unified student optimises reverse-KL to the teachers.
  - **Reasoning-effort modes:** V4-Pro and V4-Flash support three. Only "Think Max" is named in the text I read. "For each mode, we apply distinct length penalties and context windows during RL training"; Think Max also prepends a system-prompt instruction.
  - **Other report sections:** a generative reward model, an RL framework for million-token context, and sandbox infrastructure for agentic AI. I only saw the section headings.
  - **Architecture:** interleaved CSA (compressed KV with sparse selection) and HCA (heavier compression, dense attention). At 1M tokens, about 27% of V3.2's per-token FLOPs and about 10% of its KV cache.
  - **Mode names:** the names "Non-Think / Think High / Think Max" come from secondary coverage — [HF blog](https://huggingface.co/blog/deepseekv4). The two non-Max names are UNVERIFIED in the report text I read.
  - **R2:** no "DeepSeek-R2" release was found. DeepSeek folded reasoning into V-series modes. Its absence is not confirmed.

**May–June 2026**
- **MiniMax-M2 series (M2, M2.5, M2.7) report, arXiv 2605.26494** (about May 2026, inferred from the ID). — [huggingface.co/papers/2605.26494](https://huggingface.co/papers/2605.26494) [fetched]
  - **RL algorithm:** CISPO with an asymmetrically clipped IS ratio.
  - **Agent RL framing:** the LLM is the policy; tools, context management and the harness count as environment.
  - **Composite reward:** dense *process* rewards, plus a task-completion-time reward that favours efficient and parallel execution, plus the outcome reward.
  - **Forge RL system:** windowed FIFO scheduling; prefix-tree merging (up to 40× training speedup); MTP heads co-trained for speculative rollouts.
  - **Self-evolution:** M2.7 debugs its own training runs and edits its scaffold, for about 30% in-house gains over 100 rounds.
  - **MiniMax M3:** no report found.
- **NVIDIA Nemotron 3 Ultra, arXiv 2606.15007.** Listed as an agentic-RL report. — [Paniego](https://huggingface.co/blog/sergiopaniego/agentic-rl-2026) [fetched; paper not opened]

**July–August 2026**
- **Kimi K3, "Kimi K3: Open Frontier Intelligence"** (Moonshot, arXiv 2607.24653, July 27, 2026). — [huggingface.co/papers/2607.24653](https://huggingface.co/papers/2607.24653) [fetched, abstract only]
  - **RL:** across general, agentic and coding domains, with multiple reasoning-effort levels.
  - **Agentic RL infrastructure:** *million-token agentic RL with persistent rollout/sandbox state*.
  - **Architecture:** Kimi Delta Attention (linear) and Attention Residuals; Stable LatentMoE with 16 of 896 experts active.
  - **Efficiency:** about 2.5× scaling efficiency vs K2.
- **Raschka book and Lambert RLHF book in print** (June–July 2026): see Part A.
- **Paniego/HF synthesis (Aug 10, 2026):**
  - "RL appears in every report, few labs run the original GRPO unchanged", and reports are moving "from single answers toward multi-step environments".
  - TRL `GRPOTrainer` default loss is now `"dapo"`; GSPO is available via `importance_sampling_level="sequence"`.
  - Small-model example: Liquid AI LFM2.5-2.6B was trained with GRPO in per-rollout sandboxes, using an LLM-judge rubric, programmatic checks and a safety gate.
  - Links: [HF blog](https://huggingface.co/blog/sergiopaniego/agentic-rl-2026) [fetched]; [Liquid AI blog](https://www.liquid.ai/blog/lfm2-5-2-6b) [not opened]
- **Closed-lab releases after April: UNVERIFIED.**
  - A Reuters factbox (July 2026) lists Gemini 3.5 Flash and "Claude Fable 5". The Register reports "GPT-6 Astra" (Sept 3, 2026) and "preserved thinking" in Claude Opus 5.5.
  - The two sources conflict, and none of these releases was checked against vendor pages. Do not cite them without checking. — [The Star/Reuters factbox](https://www.thestar.com.my/tech/tech-news/2026/07/08/factbox-major-ai-models-at-a-glance); [The Register](https://www.theregister.com/a/5298448)
  - Closed labs (OpenAI, Google, Anthropic) published no training-method detail that I found. Paniego also notes that Anthropic was not investigated and that OpenAI is covered only via o1.

**Research themes (2026 preprints, search-verified titles and snippets only)**
- **Rollout efficiency:** async RL, speculative decoding for rollouts, rollout allocation for group-based RL. — [arXiv 2609.25463](https://arxiv.org/pdf/2609.25463)
- **What outcome RL actually buys:** "Finishing, Reliability, Rarely Reach", i.e. RL mostly improves reliability and finishing rather than expanding reach. Title-level evidence only. — [arXiv 2610.34894](https://arxiv.org/pdf/2610.34894)
- **RLVR data allocation vs reasoning depth** (it also lists Kimi K2.6, GLM-5.1 and Qwen3.6 as recent open models). — [arXiv 2605.26934](https://arxiv.org/pdf/2605.26934)
- **Open problems named for 2026:** verifier generality, entropy collapse on long horizons, proxy over-optimisation. — [Preprints.org 202611.2848](https://www.preprints.org/manuscript/202611.2848) (non-peer-reviewed)

### Inferences
- **Methods.** The 2026 "recipe" in open reports is: pretrain → SFT cold start → RL per domain or specialist (GRPO-family with DAPO/CISPO/GSPO-style fixes) → merge via on-policy distillation. Agentic RL in sandboxes is now standard for frontier open models. This is consistent across DeepSeek-V4, MiMo-V2-Flash, GLM-5, MiniMax-M2.x and Kimi K3.
- **Reasoning-length efficiency.** It became a product feature (effort levels in GPT-5.5, DeepSeek-V4 and Kimi K3) and is trained through per-mode length penalties rather than only at inference. The 2025 papers on length bias (Dr. GRPO, DAPO overlong shaping) are the conceptual roots.
- **Process rewards.** They came back in agentic form (MiniMax's dense process rewards, generative and rubric reward models) rather than as the 2023-style math-step PRMs.
- **Latent / continuous reasoning.** I found no evidence that it entered production frontier models in 2026. It remains a research topic (see Weng's "Thinking in Continuous Space" section).
- **Architecture.** Hybrid linear/compressed attention (Gated DeltaNet, Kimi Delta Attention, CSA/HCA) is motivated largely by the cost of long reasoning and agent rollouts.
- **Relevance to this repo.** The user's testbed, Qwen3.5-0.8B-Base, belongs to the Qwen3.5 hybrid Gated DeltaNet family described above.

### Gaps
- No official Qwen3.5 or Qwen3.6 technical report with an RL recipe was found.
- No DeepSeek-R2 was found.
- **MiniMax M3 and Qwen3.8: UNVERIFIED.** My own searches did not surface them. The coordinator reports that separate searches in this session found them, from secondary sources only:
  - MiniMax M3: about 1 Jun 2026, with "MiniMax Sparse Attention" — [minimax.io/blog/minimax-m3](https://minimax.io/blog/minimax-m3)
  - Qwen3.8: Qwen3.8-27B, and Qwen3.8-Flash-Next about 26 Aug 2026 — [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/model/qwen-3-8-flash-next)

  I did not open either page, and no training-method details are known. The earlier "not found" statements in this file only mean my searches missed them; they are not evidence that these models do not exist.
- Kimi K3 RL algorithm specifics: only the abstract was read.
- GLM-5, Nemotron 3 Ultra and MiMo-V2-Flash papers: not opened; claims rely on the Paniego summary.
- Gemini, Claude and OpenAI 2026 reasoning *training* methods are not public. Their post-April model names and dates are UNVERIFIED and conflicting in secondary sources.
- Exact release dates: Qwen3.5 (approx. Feb 2026), Kimi K2.6 (approx. April 2026) and the MiniMax M2.x report (approx. May 2026) were not confirmed from primary pages.
- Developments from Sept–Dec 2026 are thinly covered here. Searches surfaced only the preprints above for that period, so a targeted pass on Q4 2026 releases is recommended.
