# What Limits SL? A Critical Gap Analysis

**Date:** July 9, 2026

---

## TL;DR

SL faces **four critical gaps** (severity 8.0–9.5), **three significant gaps** (6.0–7.5), and **three moderate/low gaps** (4.0–5.5). The hardest problem is not any individual component — each has partial precedents in the literature. The hardest problem is that **the anti-greedy PRM requires training data that literally does not exist**, and even if you had it, the **compute cost of running MCTS with 100+ rollouts per query is 10–100× standard inference**. The second-hardest problem is that **no one knows how to evaluate whether a reasoning system is actually reasoning well**. Without a benchmark for reasoning process quality, you cannot prove SL works. The most underrated gap is **human cognitive load**: designing a UI where users can meaningfully guide a live tree search is a genuine human-computer interaction research problem that has not been addressed in any existing system.

---

## 1. The Gap Landscape

![SL Implementation Gaps](sl_gaps.png)

The severity scores above reflect a composite of: (a) whether a solution exists in principle, (b) whether the engineering effort is tractable for a student/researcher team, (c) whether the gap blocks other components, and (d) whether the gap has been addressed in related systems. The following sections unpack each gap in detail.

---

## 2. Critical Gaps (Severity 8.0–9.5)

### 2.1 The Anti-Greedy PRM Has No Training Data

**Severity: 9.5**

This is the single hardest problem in the entire architecture. The R-PRM paper  [(arXiv.org)](https://arxiv.org/html/2503.21295v1)  — one of the most advanced PRM training frameworks to date — states explicitly: **"data for PRM is extremely scarce, and its annotation is costly."** The PRM800K dataset  [(OpenAI)](https://cdn.openai.com/improving-mathematical-reasoning-with-process-supervision/Lets_Verify_Step_by_Step.pdf) , the largest publicly available process-level supervision dataset, contains **800,000 step-level correctness labels** for mathematical reasoning. But every single label in PRM800K, Math-Shepherd  [(arXiv.org)](https://arxiv.org/html/2503.21295v1) , Math-PSA  [(arXiv.org)](https://arxiv.org/html/2503.21295v1) , and every other PRM dataset has the same property: **they reward correctness, exploration, and convergence**. None penalise coherence-at-cost-of-correctness. None penalise premature narrowing.

SL's PRM requires a fundamentally different reward structure:

```
reward(step) =
    0.30 × correctness_score
  + 0.30 × exploration_novelty
  + 0.20 × branch_opening_potential
  + 0.20 × challenge_to_current_best
  - 0.25 × premature_narrowing          ← NEGATIVE: no dataset has this
  - 0.15 × coherence_at_cost_of_correctness  ← NEGATIVE: no dataset has this
```

The negative terms are the architectural differentiator. Without them, SL's "anti-greedy" behaviour collapses into standard exploration — the PRM becomes indistinguishable from any other process reward model. But creating a dataset that labels **when coherence hurts correctness** requires:

1. **Expert annotators** who can distinguish between "this step is coherent but wrong" and "this step is incoherent but useful for exploration." This is a subtle judgment that even experienced researchers struggle with.

2. **Contrastive pairs** where the same reasoning state receives different rewards depending on whether coherence was achieved at the cost of correctness. These pairs do not exist in any current dataset.

3. **Domain generalisation** across mathematics, coding, logical reasoning, and open-ended questions. PRM800K is math-only. SL's PRM needs to generalise.

The R-PRM framework  [(arXiv.org)](https://arxiv.org/html/2503.21295v1)  proposes bootstrapping from limited annotations using stronger LLMs and preference optimisation (DPO), which could theoretically generate the negative-label data. But this has not been attempted, and the paper itself notes that **"the quality and quantity of step-level reasoning evaluation data are still limited, and this remains an unsolved challenge."** Even R-PRM, which achieves state-of-the-art PRM performance, was trained exclusively on GSM8K and MATH and struggles on out-of-domain datasets  [(arXiv.org)](https://arxiv.org/html/2503.21295v1) .

**What could bridge this gap:** A synthetic data generation pipeline using a large LLM (e.g., GPT-4o, DeepSeek-V3) to generate reasoning traces where coherence and correctness are explicitly decoupled, followed by human validation of a subset. This is feasible but requires substantial annotation effort — likely **10,000+ manually validated step-level labels** with the novel negative reward structure.

### 2.2 Compute Cost: 10–100× Standard Inference

**Severity: 9.0**

The three-model split (RolloutModel 7B INT8, MainModel full, PRMModel distilled) is architecturally sound, but the economics are brutal. Consider a single SL query on a medium-complexity problem:

| Component | Calls per Query | Cost per Call | Total Cost |
|---|---|---|---|
| RolloutModel (7B, INT8) | ~100 rollouts × 20 tokens each | ~$0.0001 | ~$0.01 |
| PRMModel scoring | ~100 steps × 4 branches | ~$0.00005 | ~$0.02 |
| MainModel (committed answer) | 1 × 200 tokens | ~$0.005 | ~$0.005 |
| **Total per query** | | | **~$0.035** |

By comparison, a single DeepSeek-R1 query costs **~$0.0014** (input $0.14/M, output $0.55/M at ~2K tokens). SL is **~25× more expensive** even with aggressive optimisation. Without the three-model split — if you used the full model for every rollout — the cost multiplier balloons to **100×+**.

The latency picture is equally challenging. At 100ms per rollout (the target for RolloutModel), 100 rollouts = **10 seconds** of pure simulation time, plus UCT computation, PRM scoring, SoC emission, and CommitmentGate evaluation. Even with speculative rollout (start rollout during UCT computation, 40–60% savings  [(arXiv.org)](https://arxiv.org/abs/2305.10601) ) and shared KV cache (60–70% attention compute reduction), the **time-to-committed-answer** is likely **15–30 seconds** for medium problems. DeepSeek-R1 delivers its full `<think>` + `<answer>` in **5–15 seconds**.

The TS-LLM paper  [(arXiv.org)](https://arxiv.org/html/2309.17179v2)  trained an AlphaZero-style value network to skip 80% of rollouts, which is the right direction. But TS-LLM required **iterative training** of policy, value, and outcome networks over many rounds — a significant compute investment before the system becomes efficient. For a student/researcher team, this training cost (likely **$10,000–$50,000** in GPU hours) is prohibitive.

**What could bridge this gap:** Start with a **heuristic-based PRM** (rule-based scoring of reasoning steps) rather than a learned one, and a **small RolloutModel** (3B rather than 7B) running on local hardware. This sacrifices quality for feasibility but gets the architecture working end-to-end. The learned components can be added incrementally.

### 2.3 LLM Action Space Explosion

**Severity: 8.5**

MCTS was designed for domains with small, discrete action spaces: Go (~250 actions), Chess (~30), Checkers (~10). In these domains, the branching factor is bounded and the transition function is deterministic. LLM reasoning has none of these properties.

The "action" at each MCTS node is a **reasoning step** — a continuation of the current reasoning trajectory. But the space of possible continuations is the entire vocabulary (50,000+ tokens), and the quality of a continuation depends on the full context window (which may be 4K–128K tokens). This is not a bounded action space; it is a **continuous, high-dimensional, context-dependent** space where the "rules" are learned, not explicit.

MCTS handles large branching factors through **asymmetric tree growth** — it explores promising branches deeply and ignores unpromising ones  [(Medium)](https://medium.com/data-science/the-animated-monte-carlo-tree-search-mcts-c05bb48b018c) . But this assumes that early random rollouts can distinguish promising from unpromising branches. In LLM reasoning, a single random rollout may not reveal whether a reasoning direction is fruitful — the quality of a reasoning path often only becomes clear after 5–10 steps. This means MCTS needs **more rollouts per node** to get reliable value estimates, compounding the compute cost problem.

LATS  [(Emergent Mind)](https://www.emergentmind.com/topics/language-agent-tree-search-lats)  addresses this by using the LLM itself to generate a small set of **diverse continuations** (branching factor ~3–5) rather than sampling from the full vocabulary. RAP  [(ACL Anthology)](https://aclanthology.org/2023.emnlp-main.507.pdf)  uses the LLM as a **world model** to predict next states, effectively learning a structured action space. But both approaches rely on the LLM's ability to generate "good" branches — if the LLM's initial continuations are poor, the entire search is wasted. SL's progressive widening (`branching_factor(visits) = floor(1.5 × visits^0.5)`) helps but does not solve the fundamental problem.

**What could bridge this gap:** Start with **very small branching factors** (K=2–3) and shallow depths (D=2–3). The Behavioural Modeling simulation in the SL session already demonstrated that meaningful reasoning can happen at shallow depth with few branches. The key is quality of expansion, not quantity.

### 2.4 No Metric for SoC Faithfulness

**Severity: 8.0**

SL claims that the SoC stream is **"causally honest"** — it reflects the actual computation at each MCTS phase transition, not a post-hoc narration of what happened. But there is **no existing metric** for verifying this claim. How would you know if the SoC is confabulating?

Consider the difference:

- **Causally honest SoC** (T=3): "Branch B scored 0.42, lower than A's 0.61 — wait, let me check the adversarial pass on A before committing —" (this reflects the actual BACKPROPAGATE + adversarial trigger)
- **Post-hoc confabulated SoC** (T=3): "After careful consideration, branch A appears strongest due to its robust handling of edge cases." (this narrates a conclusion that was reached through search, but the stream text was generated after the fact)

Both look like reasoning. Both could be correct. But one is generated **during** computation and the other **after** it. The difference matters architecturally — causally honest SoC enables real-time human intervention; post-hoc SoC is just a fancy explanation.

The SoC faithfulness question (R-03 in SL's open research problems) has **no answer in the literature**. StreamingThinker  [(OpenReview)](https://openreview.net/pdf?id=10Iiew095e)  generates intermediate reasoning states but does not claim they are causally connected to any search process. DeepSeek-R1's thinking tokens  [(SitePoint)](https://www.sitepoint.com/build-reasoning-uis-with-deepseek-r1-visualize-chainofthought-2026/)  are causally connected to the model's forward pass, but R1 does not use MCTS — the connection is to a linear chain-of-thought, not a tree search. SL needs a **new kind of faithfulness**: the SoC token at time T must be a function of the MCTS tree state at time T, not a summary of the path from root to leaf.

**What could bridge this gap:** Define a formal **faithfulness score** that measures the mutual information between MCTS tree state transitions and SoC token emissions. If the SoC reliably predicts which branch was selected (SELECT), which branches were expanded (EXPAND), and which values were backpropagated (BACKPROP), it is likely causally honest. This metric can be computed automatically from search traces.

---

## 3. Significant Gaps (Severity 6.0–7.5)

### 3.1 No Benchmark for Reasoning Process Quality

**Severity: 7.5**

Existing benchmarks (MATH, GSM8K, HumanEval, SWE-bench) measure **final answer correctness**. They do not measure:

- Whether the reasoning process explored enough branches
- Whether the model avoided premature convergence
- Whether human-in-the-loop interaction improved the outcome
- Whether the SoC stream was useful to a human observer
- Whether the CommitmentGate opened at the right time

SL could score perfectly on MATH and still be a bad SL — if it always commits after the first branch because the CommitmentGate is too permissive, or if the SoC stream is incoherent and useless. Conversely, SL could fail on MATH questions but be a great reasoning collaborator — if the human-in-the-loop primitives enabled the user to guide the model to the right answer.

This is a **deep epistemological problem**: we do not know how to evaluate reasoning quality independently of outcome quality. The R-PRM paper  [(arXiv.org)](https://arxiv.org/html/2503.21295v1)  evaluates PRMs on ProcessBench and PRMBench, which measure step-level correctness detection — but this is still about correctness, not about the quality of the search process. The PRM survey  [(arXiv.org)](https://arxiv.org/html/2510.08049v3)  identifies this as an open problem: **"How to evaluate the quality of reasoning process beyond final answer correctness remains underexplored."**

**What could bridge this gap:** Create a **SL-specific benchmark** that measures:
1. **Search coverage**: Did the system explore ≥3 distinct approaches before committing?
2. **Adversarial robustness**: Did the committed answer survive the adversarial branch?
3. **Human utility**: Did human HITL interaction improve the outcome (A/B test)?
4. **SoC coherence**: Did the SoC stream maintain logical consistency (measured via entailment model)?
5. **Latency efficiency**: Time-to-answer vs. quality tradeoff curve.

### 3.2 Integration Complexity: Six Complex Subsystems

**Severity: 7.0**

SL is not a single model; it is a **system of systems**: MCTS Engine + PRM + SoC Emitter + CommitmentGate + Actor Model + Human Interface + Episodic Memory + CSP Solver. Each component is individually complex; getting them to work together correctly is harder than any individual component.

The synergies identified in the architecture (E ↔ H for nogood memory, C ↔ D for actor messaging, A ↔ G for speculative rollout) are elegant on paper but create **tight coupling** in practice. If the CSP solver (E) needs nogoods from episodic memory (H), then memory retrieval latency becomes a bottleneck for gate evaluation. If human edits (C) go through the actor model (D), then message-passing latency affects the responsiveness of the HITL interface. If the RolloutModel (A) needs to speculatively start rollouts while the value network (G) is still computing, then pipeline stalls become a real problem.

LATS  [(Emergent Mind)](https://www.emergentmind.com/topics/language-agent-tree-search-lats)  integrates MCTS + LLM generation + LLM evaluation + reflection + environment interaction, and it is already one of the most complex LLM reasoning systems in the literature. SL adds **four additional subsystems** (SoC Emitter, CommitmentGate, Actor Model, Human Interface) on top of that. The engineering effort to build, test, and debug this system is substantial — likely **6–12 months** of full-time work for a small team.

**What could bridge this gap:** Build incrementally. Start with MCTS + PRM + SoC Emitter (the core loop). Add CommitmentGate next. Then Actor Model. Then Human Interface. Then Episodic Memory and CSP. Each increment adds value and can be evaluated independently.

### 3.3 Human Cognitive Load: Can Users Actually Use This?

**Severity: 6.5**

This is the most underrated gap. SL's human-in-the-loop primitives (BOOST, PRUNE, INJECT) assume that a human can:

1. **Read** a live SoC stream at 15 chars/sec
2. **Understand** the current reasoning state of an MCTS search
3. **Decide** whether to boost a branch, prune a branch, or inject knowledge
4. **Act** before the search commits to an answer

This is a **high cognitive load** task. The SoC stream is raw, incomplete, and self-contradictory by design. The MCTS tree may have 20+ nodes across 3+ branches. The human must process all of this in real time and make decisions that affect the search outcome.

No existing system has attempted this. LATS  [(Emergent Mind)](https://www.emergentmind.com/topics/language-agent-tree-search-lats)  uses external feedback (code execution, web search) but not human guidance during search. DeepSeek-R1  [(SitePoint)](https://www.sitepoint.com/build-reasoning-uis-with-deepseek-r1-visualize-chainofthought-2026/)  shows thinking tokens but does not allow interaction with them. The entire field of **interactive machine learning**  [(Purdue University Graduate School research repository)](https://hammer.purdue.edu/articles/thesis/_b_HUMAN_IN_THE_LOOP_AN_APPROACH_TO_OPTIMIZE_LLM_BASED_ROBOT_TASK_PLANNING_b_/28828253/1/files/53805116.pdf)  studies human-AI collaboration, but primarily for supervised learning (labeling data, correcting models), not for real-time guidance of a search process.

The UX design challenge is substantial: How do you visualise a live MCTS tree + SoC stream + CommitmentGate progress + HITL controls in a way that a non-expert can use effectively? The SL.jsx UI artifact from the original session is a start — it shows an SVG tree + SoC panel + inject input + boost/prune controls. But a research prototype is not a usable interface.

**What could bridge this gap:** Run **user studies** with the React UI artifact on simple reasoning problems. Measure task completion time, user satisfaction, and whether HITL interaction actually improves outcomes. Iterate on the UI based on feedback. Start with a simplified version: only INJECT (add knowledge) and PRUNE (remove obvious dead ends), without BOOST.

---

## 4. Moderate/Low Gaps (Severity 4.0–5.5)

### 4.1 Latency Budget: 60+ Seconds Before Any Answer

**Severity: 6.0**

At 15 chars/sec, a 1000-character SoC stream takes **67 seconds** to display. The committed answer only emits after the CommitmentGate opens, which requires ≥3 branches, ≥2 depth, ≥2 challenges survived, novelty <5%, improvement <3%, and adversarial completion. For a medium-complexity problem, this could easily be **30–60 seconds** of search before the gate opens, plus the SoC display time.

This is not inherently a problem — DeepSeek-R1 routinely takes **10–30 seconds** to generate its full `<think>` block, and users accept this for hard problems. But R1 delivers value throughout: the thinking tokens are visible and useful from the first second. SL's SoC stream is also visible from the first second, but it is raw and contradictory — the value to the user may not be apparent until later in the stream.

The semantic pacing (15 chars/sec baseline, importance-modulated) helps, but it also means that high-importance tokens (contradictions, branch switches) are displayed **more slowly**, increasing the total time. The auto-pause at branch switches (500ms) adds further latency.

**What could bridge this gap:** The latency is acceptable for hard problems where the user expects to wait. For simple problems, SL should **fast-path**: if the first branch's value is high and the problem is classified as "easy" by the strategy classifier, skip to CommitmentGate evaluation immediately. The 15 chars/sec rate is a parameter, not a constant — it can be adjusted based on problem difficulty and user preference.

### 4.2 Industry Trend Mismatch: Hidden Reasoning Is Winning

**Severity: 5.5**

OpenAI's o1/o3  [(Simon Willison’s Weblog)](https://simonwillison.net/2024/Sep/12/openai-o1/) , Google's Gemini 2.5  [(arXiv.org)](https://arxiv.org/html/2507.06261v1) , and likely other major labs have all moved toward **hidden or summarised reasoning tokens**. The rationale is twofold: (1) competitive advantage — the reasoning process is a proprietary asset; (2) safety — hidden reasoning enables monitoring and intervention without exposing the model's "thought process" to adversarial manipulation.

SL's transparent, interactive approach runs counter to this trend. This has practical consequences:

- **No API support**: Major LLM APIs do not expose intermediate reasoning states in a way that supports MCTS integration. The `reasoning_content` field in DeepSeek-R1  [(SitePoint)](https://www.sitepoint.com/build-reasoning-uis-with-deepseek-r1-visualize-chainofthought-2026/)  is a linear CoT, not a tree-structured search state.
- **Less funding**: Research funding and industry investment flow toward systems that can be deployed at scale with hidden reasoning. Transparent reasoning is seen as a "nice to have" feature, not a core architecture.
- **Benchmark bias**: Standard benchmarks measure final answer quality, not reasoning transparency or interactivity. A transparent system that scores 85% on MATH is ranked below a hidden system that scores 87%.

However, this gap is also an **opportunity**: SL's differentiation is precisely that it does what the industry is not doing. If the architecture works, it occupies a unique niche.

### 4.3 The Salman Khan Premise: Is It Actually Useful?

**Severity: 4.0**

The observation that Salman Khan externalises thoughts at the moment of first formation is a **compelling metaphor**. It identified a real pattern: some people (and potentially some systems) emit partial, incomplete thoughts before they have fully resolved them. The question is whether this pattern, when implemented as an architectural property, produces better reasoning outcomes.

The argument for: Externalising intermediate states creates an **audit trail** that enables human intervention, error detection, and collaborative refinement. It makes the reasoning process **inspectable** and **correctable**, which is valuable for high-stakes applications (medical diagnosis, legal reasoning, scientific analysis).

The argument against: Externalising at first formation may **increase noise** in the output. A system that "thinks out loud" may produce more contradictions, more false starts, and more cognitive load for the user. The standard LLM approach — internalise fully, then externalise cleanly — may be more efficient for most use cases.

This is ultimately an **empirical question** that can only be answered by building and evaluating SL. The low severity reflects that this gap does not block implementation — it is a research question that the implementation itself will answer.

---

## 5. Dependency Graph: Which Gaps Block What

Not all gaps are independent. Some block other components, creating **critical paths** in the implementation plan.

| Gap | Blocks | Unblocks |
|---|---|---|
| PRM Training Data | MCTS Engine (no reliable node scoring), CommitmentGate (no value estimates), Anti-greedy behaviour | All downstream components |
| Compute Cost | Deep search (limited to shallow trees), RAVE/AlphaZero (need many rollouts to train value net) | Feasibility of deployment |
| Action Space Explosion | Effective branching (poor branch quality wastes compute) | Meaningful search coverage |
| SoC Faithfulness | Human-in-the-Loop (if SoC is confabulated, human guidance is meaningless) | Trust in the system |
| Evaluation Benchmark | Proof that SL is better than alternatives | Funding, adoption, publication |
| Integration Complexity | Everything (the system doesn't work until all parts integrate) | End-to-end functionality |
| HITL UX | Human-in-the-Loop (if users can't use it, the feature is wasted) | Real-world utility |
| Latency Budget | User acceptance for simple queries | Scalability to production |
| Industry Trend | Funding, API access, benchmark relevance | Long-term viability |
| Salman Khan Premise | Nothing directly | The core research question |

The **critical path** is: PRM Training Data → Compute Cost → Action Space Explosion → Integration Complexity → Evaluation Benchmark. Until the PRM can reliably score reasoning steps, the entire MCTS loop is unreliable. Until the compute cost is manageable, the search cannot run deep enough to be useful. Until the action space is controlled, branch quality is poor. Until integration works, the system is not end-to-end. Until evaluation exists, improvement cannot be measured.

---

## 6. What Would a Pragmatic First Version Look Like?

Given these gaps, a **minimum viable SL** would make the following compromises:

| Component | Full Vision | MVP Compromise |
|---|---|---|
| RolloutModel | 7B INT8, <100ms | 3B INT4, local GPU, ~200ms |
| MainModel | Full-size, fires once | Same as RolloutModel (one model, not three) |
| PRMModel | Learned, anti-greedy | Heuristic-based (rule scoring of steps) |
| MCTS Depth | D=3–5 with iterative deepening | D=2, K=2 branches |
| CommitmentGate | 6-condition CSP | 3-condition checklist (branches≥2, depth≥1, adversarial complete) |
| SoC Stream | Causally honest, all phase transitions | Emitted at SELECT and BACKPROP only |
| Human-in-the-Loop | BOOST/PRUNE/INJECT | INJECT only (add knowledge) |
| Actor Model | Four actors, message passing | Single-threaded with locks |
| RAVE | Cross-branch AMAF table | Absent (standard UCT only) |
| AlphaZero Value Net | Learned policy + value | Absent (heuristic rollouts only) |
| Dynamic CSP | Weighted constraints + nogood learning | Absent (checklist gate) |
| Fork/COW Editing | COW tree + OT | Absent (no editing) |
| Semantic Pacing | 15 chars/sec, importance-modulated | Fixed rate, 20 chars/sec |
| Episodic Memory | k-NN retrieval + strategy transfer | Absent |

This MVP sacrifices:
- **Quality** (heuristic PRM instead of learned, shallow search)
- **Features** (no RAVE, no AlphaZero net, no CSP, no memory, no editing)
- **Concurrency** (single-threaded instead of actor model)

But it preserves:
- **Core architecture** (MCTS + SoC + CommitmentGate + two-channel output)
- **Anti-greedy intent** (heuristic PRM can still penalise premature narrowing)
- **Human interaction** (INJECT primitive)
- **Feasibility** (can be built in 2–3 months by a small team)

The MVP is **SL-lite**: it demonstrates the core architectural ideas and generates the data needed to train the full system. Once the MVP runs, it produces:
1. **Search traces** with MCTS tree states and SoC emissions → training data for learned PRM
2. **Human interaction logs** → data for evaluating HITL utility
3. **CommitmentGate outcomes** → data for calibrating the CSP formulation

---

## 7. Summary: The Honest Assessment

| Aspect | Assessment |
|---|---|
| **Is the architecture sound?** | Yes. Each component has theoretical justification and partial precedents. |
| **Is it implementable?** | Yes, but only as an MVP first. The full vision requires significant resources. |
| **What is the hardest gap?** | Anti-greedy PRM training data. Without it, the core differentiator disappears. |
| **What is the most underrated gap?** | Human cognitive load. A system that users cannot effectively interact with is useless. |
| **What is the most tractable gap?** | The Salman Khan premise. This will be answered by the implementation itself. |
| **What should be built first?** | MCTS + heuristic PRM + SoC Emitter + simplified CommitmentGate. Everything else is an upgrade. |
| **How long to MVP?** | 2–3 months for a skilled student/researcher with GPU access. |
| **How long to full vision?** | 12–18 months with a small team, assuming PRM data can be generated. |

SL's greatest strength is also its greatest risk: it is a **system architecture**, not a model training recipe. This means it cannot be validated by training a model and running a benchmark. It must be validated by building the system, running it on real problems, and measuring whether the human-in-the-loop interaction produces better outcomes than autonomous reasoning. That validation loop is longer and harder than standard ML research — but if it works, the payoff is a genuinely new kind of AI system.

---

*Analysis based on landscape survey of 12 systems, PRM literature review, MCTS theory, and actor model concurrency research.*
