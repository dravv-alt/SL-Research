# SL — Complete Temporal Audit
**Document type:** Chronological development record
**Coverage:** Full conversation, start to current state
**Purpose:** Exact reconstruction of how every idea, decision, and artifact emerged

---

## PHASE 0 — THE OBSERVATION THAT STARTED EVERYTHING

### The Salman Khan Signal

The conversation began not with a technical proposal but with a behavioural observation.

The user noticed that Salman Khan's tweets share a specific, identifiable pattern that
is distinct from normal communication: they feel incomplete, out-of-context, and as if
they were written the moment the thought was processed — before it resolved into a
complete communicable unit.

This was not framed as a style quirk. It was identified as a fundamentally different
mechanism of externalisation.

The pattern was broken down into five specific linguistic signatures:

```
1. Subject elision
   Assumes you are already inside his mental context.
   ("She did it again" with no established "she")

2. Mid-clause publishing
   Ends exactly where a normal person would place a comma, not a period.

3. No temporal scaffolding
   No setup, no conclusion — only the dense cognitive middle of a thought.

4. Pronoun without antecedent
   References concepts not yet surface-level introduced.

5. Thought decay
   The tweet ends because his attention moved on, not because the thought completed.
```

**The core insight stated explicitly:**
Normal humans complete a thought internally, then externalise it.
Salman Khan externalises at the moment of first formation.

This single observation became the generative premise of the entire project.

**The question that followed:**
"Is it possible to create a stream of consciousness for a custom LLM?"

---

## PHASE 1 — FIRST ARCHITECTURAL EXPANSION

### Translating the Observation into Mechanism

The first technical challenge was identifying WHY current LLMs cannot do this natively.

Standard autoregressive transformers commit every token after a full forward pass through
all N layers. By the time a token is output, the model has "thought completely" about it.
There is no mechanism for partial processing leakage — internal cognitive state bleeding
into output before it is resolved. Additionally, RLHF specifically kills this behaviour
because human raters consistently reward completeness, coherence, and contextual grounding.

**Five architectural approaches were explored in the first pass:**

```
Approach 1 — Anti-CoT Fine-tuning
The scratchpad IS the output. No separation layer.
Fine-tune on curated SoC corpus (Joyce, unedited transcripts, therapy sessions).
Custom reward model penalises complete sentences and rewards associative jumps.
Feasibility: HIGH. Buildable in weeks.

Approach 2 — Token Budget Truncation with Associative Injection
Force early commitment via interruption_prob parameter.
Inject new thought tokens from a parallel thought buffer.
Crude but effective for mimicking the output pattern.
Feasibility: HIGH. But produces style mimicry, not genuine SoC.

Approach 3 — Residual Stream Tapping (Early-Exit Decoding)
Decode and output from a shallow, random layer instead of the final one.
Layer 4 output = raw, associative. Layer 32 = refined, complete.
Prior work: DejaVu, ConsistencyLM.
Problem: models not trained for intermediate layers to produce decodable tokens.
Feasibility: MEDIUM. Requires auxiliary decoding heads at each layer.

Approach 4 — Diffusion LM Early Commit
Diffusion LMs generate by denoising a noisy sequence over T steps.
Intermediate denoising steps are literally partially-formed thoughts.
SL commits at step 15-20 instead of step 50.
Most architecturally honest implementation.
Feasibility: MEDIUM. Research-adjacent.

Approach 5 — CTM Inverted (Continuous Thought Machine)
Sakana AI's CTM (2025) gives models internal thinking time before output.
SL inverts this: expose every internal thinking cycle as output.
The output stream IS the model's deliberation, not its conclusion.
Feasibility: HARD. 6+ months.
```

**Training data strategy defined:**
Salman Khan tweets (~12k), James Joyce (Ulysses/Finnegans Wake), unedited phone
transcripts, therapy sessions (de-identified), Reddit r/showerthoughts raw dumps.
Excluded: news, Wikipedia, code, anything edited for completeness.

**Feasibility verdict at this stage:**
Fine-tuned version (Tier 1): buildable in a month on Llama 3.2 or Mistral.
Architecturally novel version (Diffusion/CTM): legitimate research contribution.

**Name established:** SL (Sallu = short for Salman).

---

## PHASE 2 — THE ANTI-GREEDY REQUIREMENT EMERGES

### The Problem With Local Optima

The user introduced a second, distinct requirement that changed the architecture
fundamentally.

The observation: current models find what looks like a locally optimal reasoning path
and stop exploring. The model commits to the first good-looking approach.

The requirement: SL should explore multiple reasoning paths simultaneously,
"multifold times", such that the committed solution is the global optimum, not the
local one. The model should parallel-check multiple approaches before committing.

**This introduced the search framing:**

The analogy to optimisation was made explicit:

```
Standard reasoning     = greedy descent (commits to first good-looking path)
SL reasoning     = global search (explores solution space before committing)
Local optima           = first good approach model finds
Global optima          = best solution found after exhausting exploration budget
CoT / o1 thinking      = sequential, cannot go back
SL               = tree search with mandatory exploration
```

**Four architectural components introduced to solve this:**

```
Component 1 — Tree of Thoughts as Base
Reasoning is a tree where each node is a partial step.
Branches are alternative continuations.
Model does not commit at round 1 just because one branch looks good.
All branches are mandatorily explored before aggregation.

Component 2 — MCTS (Monte Carlo Tree Search) as Reasoning Engine
Borrowed from AlphaZero/AlphaGo.
Four phases per step:
  SELECT:      Pick which branch to explore (UCT formula)
  EXPAND:      Generate next reasoning step
  SIMULATE:    Rollout to completion, evaluate quality
  BACKPROPAGATE: Update ALL parent nodes based on rollout

UCT formula:
  UCT(i) = V(i) + C × √(ln(N) / n(i))
  V(i)   = exploitation (quality of this branch)
  C × √  = exploration bonus (penalty for over-visited branches)

Component 3 — Process Reward Model (PRM)
Rewards exploration novelty.
Penalises premature narrowing.
Penalises coherence-at-cost-of-correctness.
Directly encodes anti-greedy behaviour in the reward signal.

Component 4 — Iterative Deepening
Round 1: Find apparent best approach
Round 2: Stress-test it, may overturn Round 1 winner
Round 3: Cross-pollinate insights across branches
Commit: ONLY after mandatory rounds complete
```

**The CommitmentGate introduced:**

```python
class CommitmentGate:
    def should_commit(self, reasoning_tree):
        return (
            branches_explored >= min_branches
            and depth_reached >= min_depth
            and challenges_survived >= min_challenges
        )
    # Model CANNOT output final answer until gate opens
```

**Key property:** The gate is non-negotiable.
Depth alone never justifies commitment. Value score alone never justifies commitment.

---

## PHASE 3 — SoC AS LIVE SIDE CHANNEL

### The Integration of Both Concepts

At this point the conversation held two separate ideas:
1. Stream of Consciousness (Phase 1) — externalise at moment of formation
2. Anti-Greedy MCTS search (Phase 2) — explore before committing

The user proposed integrating them: during MCTS exploration, the model should actively
output its consciousness as a stream.

**This produced the Two-Channel Output architecture:**

```
CHANNEL 1 — SoC STREAM (continuous)
  Starts:     immediately when MCTS begins
  Properties: raw, incomplete, self-contradictory, causally honest
  Ends:       when CommitmentGate opens

CHANNEL 2 — COMMITTED ANSWER (single emission)
  Starts:     when CommitmentGate opens
  Properties: clean, complete, globally optimal
  Emitted:    ONCE
```

**SoC emission triggers defined — one per MCTS phase:**

```
SELECT node       → "this branch looks worth exploring because—"
EXPAND            → "wait, what if instead—"
SIMULATE rollout  → "running this through... breaks at the edge case where—"
BACKPROPAGATE     → "actually that changes my earlier read on—"
```

**The key property — self-contradiction as feature:**

```
T=1:  "approach X is clearly the move here—"
T=7:  "—wait X breaks when input hits zero, scratch that, B's bounds handling—"
```

This is NOT an error. The SoC stream at T=7 contradicting T=1 is the model's internal
state genuinely updating. It is causally honest output. No current AI does this —
they either hide thinking entirely (GPT-4) or present it as a clean linear narrative (o3).

**Temperature variation across the stream established:**

```
Early exploration  → chaotic, associative, high uncertainty
Mid exploration    → comparative, branch-switching
Late exploration   → narrowing, stress-testing
Pre-commit         → decisive, certainty accumulating
```

---

## PHASE 4 — HUMAN-IN-THE-LOOP INTERFACE

### The "Bonus" That Became Core Architecture

The observation was made that because the SoC stream is live and visible, the human
can interrupt it. The user can watch the model exploring branch B and know B fails
for a reason the model hasn't hit yet. They can inject that knowledge mid-stream.

**Three interaction primitives established:**

```
BOOST(node_id)
  Effect: increase node's backpropagated value
  When:   human recognises a promising branch being underweighted
  Implementation: value(node) += boost_delta; backpropagate

PRUNE(node_id)
  Effect: remove branch from UCT selection
  When:   human has domain knowledge making a branch obviously wrong
  Implementation: mark PRUNED, exclude from UCT

INJECT(text)
  Effect: add knowledge to SoC stream mid-exploration
  When:   API constraints, domain facts, business rules
  Implementation: fold into next MCTS context window
```

**The vision stated:**
Model's exploration bandwidth + human's domain knowledge = neither could achieve alone.

This reframed SL from a reasoning replacement into a **reasoning amplifier**.

---

## PHASE 5 — UI VISUALISATION

### Making the Search Visible

The user requested a UI showing the MCTS tree growing in real time alongside the
SoC stream, with the ability to interact with nodes mid-exploration.

**SL.jsx built — first version:**

```
Layout:
  Left panel (58%):  Live SVG MCTS tree
    - Nodes grow as MCTS expands
    - Bezier edges between nodes
    - Colour-coded: active (blue glow), high value (green), low/pruned (red)
    - Value bar under each node
    - Click node → boost/prune context menu

  Right panel (42%): SoC stream
    - Colour-coded by event type
    - italic = raw SoC fragments
    - purple = branch switches
    - amber = contradictions (left-bordered)
    - dim = backprop updates
    - orange = human injections

  Bottom bar: CommitmentGate progress bar
    - Shows branches/3, depth/2 conditions
    - Fills as gate conditions approach
    - Opens with ⚡ animation

  Inject input: live during exploration
```

**Technical implementation:**
- Called Anthropic API (claude-sonnet-4-6)
- System prompt generated MCTS events as JSON array
- Events processed sequentially with per-type delays
- State managed with useState, positions recomputed on node addition

---

## PHASE 6 — THREE MCTS SIMULATIONS RUN

### Testing the System on Real Problems

Three full SL-style MCTS explorations were run as text simulations.

---

### Simulation 1 — Behavioral Modeling System

**Problem:** Design a system estimating latent beliefs, biases, goals, emotional state,
and behavioral trajectories from longitudinal conversation only. No sensors, no
demographics, no direct questioning.

**Branches explored:** Bayesian PGM, Active Inference (FEP), LLM Memory + Knowledge
Graph, Predictive Processing Hierarchy, Neuro-Symbolic Hybrid.

**Key contradictions found:**
- Bayesian PGM requires embedded LLM to compute emission probabilities — not self-contained
- Full FEP is computationally intractable at implementation level
- LLM confidence scores are not calibrated probabilities

**Key insight that emerged mid-stream:**
Three types of contradiction discovered:
- Type 1 (Temporal Revision): same context, explicit reversal
- Type 2 (Context-Dependent): P(belief|context_A) and P(belief|context_B) both valid
- Type 3 (Genuine Inconsistency): **stated vs. revealed preference gap**

Type 3 was the critical discovery. It is the most information-rich signal in the
entire system — not noise to handle but the primary feature. A person claiming
to be data-driven who makes gut decisions under pressure tells you more about their
actual belief structure than ten consistent statements ever could.

**Committed architecture: H-Revised (Four-Layer Hybrid)**

```
Layer 1: LLM Interpretive Encoder (Predictive Processing hierarchy)
Layer 2: Context-Conditional Particle Filter P(belief|context) + GP trajectory
Layer 3: Precision-Weighted Contradiction Resolution Engine (3-way classifier)
Layer 4: GP Trajectory Projector + Constrained Explainer
```

**Novel contributions:**
- Track P(belief|context) not P(belief) — solves context-dependent contradictions
- GP uncertainty inflates between conversations — epistemic humility built in
- Stated vs. revealed preference gap is positive signal, not error

**Status: Parked in Claude memory. Potentially publishable. Resume from Layer 3.**

---

### Simulation 2 — Reasoning Process Inference Engine (RPIE)

**Problem:** Infer HOW a person arrives at beliefs, not WHAT they believe.
Additional constraint: 4-layer meta-model separation.

```
Layer A: beliefs
Layer B: reasoning mechanisms
Layer C: confidence in A
Layer D: confidence in B
Evidence for one MUST NOT auto-update others.
```

**Critical failure discovered early:**
Branch E (LLM Theory of Mind) received a HARD SPECIAL REQUIREMENT VIOLATION for
inferring reasoning from belief content. This is the exact confusion the constraint
was designed to prevent. Score collapsed from 0.72 → 0.49.

**Key insight from Branch A (Bayesian):**
UPDATE EVENTS are the primary Layer B signal. An update event is:
(prior_position, evidence_type, posterior_position, arousal_context, domain).

The update asymmetry — if a person updates more when confirmed than when disconfirmed —
is a reasoning mechanism signature (confirmation bias parameter), not a belief content
signal. This correctly operates at Layer B without reading Layer A.

**Committed architecture: RPIE-Revised**

```
Update Event Detector      → primary Layer B signal (from Branch A)
Argument Structure Analyzer → secondary Layer B signal (from Branch C)
Arousal Stability Filter    → separates stable/emotional effects (from Branch H)
Precision Parameter Estimator → Layer B core (from Branch B / FEP)
Self-Report Tracker         → divergence between self-report and Layer B = signal
Reasoning Trajectory Projector → distribution, not point estimate
Epistemic Audit Trail       → every Layer B estimate citation-required
```

**Unresolved weaknesses acknowledged:**
- Belief-reasoning circularity: irreducible architectural coupling
- Meta-reasoning self-bias: bounded to Level 1, not eliminated
- Strategic presentation degradation over longitudinal interactions

---

### Simulation 3 — Free Energy Principle

**Problem (self-selected):** Is the Free Energy Principle a genuine scientific theory
or an elegant tautology? This was chosen because FEP had been referenced throughout
the architectural sessions without being examined directly.

**Branches explored:** FEP as Falsifiable Theory, FEP as Mathematical Framework,
FEP as Computational Brain Model, FEP as Theory of Life, FEP as Consciousness Theory.

**Key contradiction found and resolved:**
Branches B and C were in tension — B treated FEP as a framework (mathematical claim),
C treated it as a brain model (empirical claim). These cannot both be right about
what FEP IS.

Resolution: FEP operates at THREE distinct levels. Critics and defenders are arguing
at different levels and both sides are right about their own level.

```
Level 1: Mathematical  → unfalsifiable, definitionally true, wide deductive reach
Level 2: Normative     → what optimal systems should do, testable in principle
Level 3: Mechanistic   → how brains actually implement it, empirically contested
```

**Committed answer:**
FEP is a mathematical framework that generates empirically testable hypotheses.
Like information theory — not true or false in itself, but provides the language in
which specific true-or-false claims can be precisely stated. Strong on the structure
of perception. Silent on consciousness. Empirically active and contested at Level 3.

---

## PHASE 7 — THE ACRONYM

### SL Becomes a Technical Name

The user wanted SL to have technical weight — not just a nickname but an acronym
where each letter maps to a concrete architectural decision.

Three alternatives were offered and declined:
- PRISM (Parallel Reasoning with Iterative Search and Metacognitive output)
- TRACE (Tree-search Reasoning with Active Consciousness Externalization)
- SCOUT (Stream of Consciousness Under Tree-search)

User kept SL as the name and asked for the acronym expansion.

**Final expansion:**

```
S  — Stream-of-Consciousness
A  — Anti-Greedy
L  — Latent-Space
L  — Live-Output
U  — Uncertainty-Calibrated
L  — Large
L  — Language
M  — Model
```

Each term maps to a concrete architectural decision — not decorative:

```
Stream-of-Consciousness → SoC emitter at every MCTS phase transition
Anti-Greedy             → MCTS + UCT prevents greedy local optima
Latent-Space            → search over latent reasoning space, not token space
Live-Output             → two-channel decoupled output (SoC + Committed)
Uncertainty-Calibrated  → CommitmentGate with formal uncertainty thresholds
Large Language Model    → architectural wrapper around a base LLM
```

---

## PHASE 8 — COMPLETE TECHNICAL ARCHITECTURE DOCUMENT

### Full System Specification

A comprehensive technical architecture document was produced covering all 9 components.

**Component summary:**

```
Component 1 — MCTS Reasoning Engine
  Node definition with 6 fields (id, state, depth, parent, children, value, visits)
  Four phases: SELECT (UCT), EXPAND (K children), SIMULATE (PRM score), BACKPROP
  UCT formula: V(i) + C × √(ln(N)/n(i)), C=1.41 default
  Iterative deepening: D1 → D2 → D3 → cross-pollination → commit

Component 2 — Process Reward Model
  reward(step) = 0.30×correctness + 0.30×novelty + 0.20×branch_opening
               + 0.20×challenge - 0.25×premature_narrowing - 0.15×coherence_penalty
  Penalises what RLHF rewards. Anti-greedy by reward design.

Component 3 — SoC Emitter
  5 triggers: SELECT, EXPAND, SIMULATE, BACKPROPAGATE, CONTRADICTION
  4 token properties: INCOMPLETE, CAUSALLY HONEST, SELF-CONTRADICTORY (feature), TEMPERATURE VARIATION

Component 4 — CommitmentGate
  6 conditions: branches≥3, depth≥2, challenges≥2, novelty_rate<5%,
                expected_improvement<3%, adversarial_complete=True
  ALL must pass. Depth alone never justifies commitment.

Component 5 — Branch Scoring
  4 scores per branch: value, visits, confidence, novelty
  Update rules for simulation, contradiction, adversarial attack, modification

Component 6 — Adversarial Search Module
  Mandatory attack branch once leader emerges
  12 attack vectors including: hidden assumptions, circular reasoning,
  Goodhart effects, calibration failures, scaling breakpoints
  Survival: unchanged / modified / rejected

Component 7 — Human-in-the-Loop Interface
  BOOST, PRUNE, INJECT primitives
  Human edits never block MCTS — they interact with the live stream

Component 8 — Two-Channel Output
  Channel 1 (SoC): continuous, raw, starts immediately
  Channel 2 (Committed): single emission, clean, fires on gate open
  Not redundant — disabling C1 doesn't speed up C2

Component 9 — Contradiction Detection
  3-type taxonomy: Temporal Revision, Context-Dependent, Genuine Inconsistency
  ContradictionGraph with typed edges: CONTRADICTS, REVISES, CONDITIONALLY-HOLDS
```

**8 open research problems documented:**
R-01 through R-08 covering optimal C constant, PRM generalisation, SoC faithfulness,
branching factor, HITL injection timing, cross-branch synthesis, adversarial automation,
long-context coherence.

---

## PHASE 9 — SELF-IMPROVEMENT SIMULATION

### SL Reasoning About Its Own Architecture

A full breadth-first MCTS simulation was run on the meta-problem:
"Improve SL's compute efficiency, pacing, human editing, concurrency, accuracy,
and overall architecture."

**8 improvement branches explored:**

```
Branch A — Compute Efficiency
  Three-model split: RolloutModel (7B INT8, <100ms) / MainModel (full, fires once)
                    / PRMModel (distilled)
  Shared prefix KV cache across branches (~60-70% compute reduction)
  Progressive widening: branching_factor = floor(1.5 × visits^0.5)
  Speculative rollout: start rollout during UCT computation (40-60% savings)

Branch B — Inference Pacing
  Target: 15 chars/sec for SoC stream
  Leaky bucket rate limiter decouples generation from display
  Semantic importance modulates rate: contradictions slower, filler faster
  Auto-pause 500ms at branch switches
  Rate drops 50% when human is actively typing

Branch C — Human Collaboration
  Fork-based editing via Copy-on-Write tree
  Three modes: EDIT (fork + re-simulate), ANNOTATE (overlay only), INJECT (context)
  Operational Transform for concurrent human+model editing
  Re-simulation uses RolloutModel (fast), not MainModel

Branch D — Race Conditions
  Source 1: MCTS + SoC emitter concurrent reads/writes
    Fix: Lock-free reads with versioned snapshots (COW)
  Source 2: Human edit arriving mid-simulation
    Fix: Event sourcing with write-ahead log
  Source 3: Parallel rollouts writing to shared parent nodes
    Fix: Lock-free CAS (compare-and-swap) updates
  Complete solution: Actor Model
    TreeActor, MCTSActor, SoCEmitter, HumanActor — message passing only
    No shared mutable state → race conditions architecturally impossible

Branch E — Dynamic CSP for CommitmentGate
  Replace checklist with weighted CSP solver
  Hard constraints: adversarial complete, minimum branches (mandatory)
  Soft constraints: depth, novelty rate, expected improvement (with weights)
  Nogood learning: failed paths stored as persistent constraints
  Constraint decay: nogood_weight(age) = base × e^(-λ × age)
  Arc consistency propagation: prune dead branches at selection time, not simulation

Branch F — Accuracy
  Ensemble PRM: three models (correctness / novelty / robustness objectives)
  Disagreement between ensemble members = uncertainty signal for UCT
  Calibrate PRM outputs via Platt scaling on held-out search traces
  Cross-branch verification: if A and C independently reach same answer → confidence×
  Contrastive decoding pass on final output

Branch G — MCTS Algorithm Improvements
  RAVE (Rapid Action Value Estimation):
    Cross-branch action value sharing via all-moves-as-first table
    UCT_RAVE = (1-β)×Q(i) + β×Q_AMAF(i) + C×√(ln(N)/n(i))
    At low visits: RAVE provides good initialisation
    At high visits: direct rollouts dominate
  AlphaZero-style value network:
    Skip rollouts when confidence high (80% of nodes)
    20% of nodes: full rollout for uncertain cases
    Expected speedup: 5-10× fewer rollouts
  Transposition table: cache repeated sub-problem values

Branch H — Cross-Problem Memory
  Episodic memory store keyed by problem embeddings
  k-NN retrieval initialises branch priors from similar past problems
  Strategy classifier: maps problem type to recommended search configuration
  Persistent nogoods from failed branches with domain-specific decay
  Self-improvement loop: fine-tune RolloutModel on successful traces (gated)
```

**Key synergies identified:**
- E ↔ H: episodic nogoods as dynamic CSP constraints
- C ↔ D: human edits via actor messaging (never blocking)
- A ↔ G: speculative rollout + value network pipeline

**Priority order committed:**
G (RAVE+AlphaZero) → A (3-model split) → D (actor model) → E (dynamic CSP)
→ C (fork editing) → B (semantic pacing) → H (episodic memory) → F (ensemble PRM)

---

## PHASE 10 — CHAT HANDOFF SKILL

### Building a Reusable Skill

The user asked for a markdown summary of everything covered in this chat for use
in a fresh conversation.

**First version created:** `chat-handoff-summary/SKILL.md`

Defines 11 output sections, formatting rules, length guidance, what-not-to-do list.
Core principle: write for the reader who has never seen this conversation.

**Modification requested:** When the skill is invoked, the summary should act as
a cached memory. Only fall through to the full chat when something is not in the summary.

**Key insight identified:**
"Search the full chat" as a fallback does not work in fresh conversations because
the full chat is not available. The correct fallback is: **ask the user**.

**Two-tier protocol established:**
```
Tier 1: Summary (structured, fast, primary)
  → Cache hit → answer directly from summary
  → Cache miss → go to Tier 2

Tier 2: Ask user explicitly
  → "That detail isn't in my cached summary — can you clarify?"
  → Never invent or interpolate missing information
```

**v2 installed at:** `/mnt/skills/user/chat-summary-handoff-skill/SKILL.md`

---

## PHASE 11 — UI ARTIFACT UPDATED (v2)

### SL.jsx Rewritten With All Improvements

The original React artifact was rewritten to incorporate all improvements from the
self-improvement simulation. Three new panels and significantly richer event types.

**New layout (3-panel):**

```
Left (44%):    MCTS Tree (SVG)
  - Nodes with value bars and PRM avg dot indicators
  - Bezier edges (dashed for fork nodes)
  - Context menu: BOOST / FORK+EDIT / PRUNE
  - Depth guide lines with D0/D1/D2 labels

Center (32%):  Tabbed: SoC Stream | Actor Log
  - SoC stream: colour-coded by event type
  - Actor Log: TreeActor, MCTSActor, SoCEmitter, HumanActor, PRMModel
    Each with its own colour
  - Human Interface: INJECT / ANNOTATE / EDIT tabs
    - INJECT: adds knowledge to next MCTS context
    - ANNOTATE: overlay only, no tree state change
    - EDIT: creates COW fork + triggers re-simulation

Right (24%):   Three information panels
  - Ensemble PRM: CORRECTNESS / NOVELTY / ROBUSTNESS bars per node
    Click any node to view its breakdown
  - RAVE Cross-Branch: action → AMAF value bars
  - Episodic Memory: retrieved episode card (similarity, prior winner, strategy)
  - Nogood counter (shows failed paths cached)
```

**New event types added:**
```
memory      → episodic recall (similarity, priorWinner, strategy)
actor       → actor model message (TreeActor/MCTSActor/SoCEmitter/HumanActor)
value_net   → AlphaZero estimate (estimate, confidence, skipped_rollout)
perm_score  → ensemble PRM (correctness, novelty, robustness)
rave_update → cross-branch transfer (action, amaf_value)
csp_update  → gate progress (hardSatisfied, softScore, nogoods)
```

**Model string used:** `claude-sonnet-4-6`

**File:** `/mnt/user-data/outputs/SL.jsx`

---

## PHASE 12 — GAP ANALYSIS REVIEW

### External Assessment of Implementation Gaps

User uploaded a gap analysis document and chart (`sl_gaps.png`,
`sl_gap_analysis.md`) identifying 10 implementation gaps with severity scores.

**Gaps and responses:**

```
Gap                          Score   Assessment
────────────────────────────────────────────────────────────────────────────────
PRM Training Data             9.5    Real but solvable via synthetic contrastive pairs.
                                     DPO-style training, no annotation needed.

Compute Cost / Latency        9.0    Honest blocker at API prices. Solved by running
                                     local (Ollama + Qwen2.5-3B on RTX 3060 ≈ free).
                                     Latency remains real but manageable.

LLM Action Space Explosion    8.5    Partially solved by K=2-3 constraint +
                                     progressive widening. Prompt engineering for
                                     structural distinctness collapses effective space.

SoC Faithfulness Metric       8.0    Framed as gap; argued as manageable.
                                     SoC is no worse than CoT (which is also post-hoc).
                                     Contradiction visibility is a positive differential.

Evaluation Benchmark          7.5    Genuine academic credibility problem.
                                     No benchmark exists for reasoning process quality.
                                     Requires novel evaluation framework.

Integration Complexity        7.0    Solved by MVP-first approach.
                                     Each component is independently testable.

HITL UX / Cognitive Load      6.5    Most underrated gap per analysis. Agreed.
                                     Fix: async intervention (review SoC after run,
                                     not live during).

Latency Budget (15 chars/sec) 6.0    1000-char SoC = 66 seconds. Real.
                                     Mitigated by speculative SoC (pre-generate,
                                     drain at paced rate).

Industry Trend Mismatch       5.5    Fine. SL is not competing with o3.
                                     Different use case: high-stakes reasoning where
                                     process matters as much as answer.

Salman Khan Premise Validity  4.0    Lowest priority. Answers itself when MVP runs.
                                     Either the SoC is useful or it isn't.
                                     Build first, evaluate.
```

**On speculative decoding (user-raised question):**

Standard speculative decoding: draft model generates tokens, verifier checks in batch.
2-3× speedup per generation. Relevant but not the primary lever.

The bottleneck in SL is NUMBER OF ROLLOUTS, not token generation speed per rollout.

Two SL-specific applications identified:
```
Application 1 — Speculative Rollout (already in architecture)
  Start rollout during UCT computation on likely next selection.
  ~65-75% hit rate. 40-60% latency savings.

Application 2 — Speculative SoC (novel)
  Pre-generate SoC tokens during computation phase they describe.
  Buffer them. Drain at 15 chars/sec paced rate.
  On contradiction: partial invalidation, regenerate from contradiction point.
  Perfectly decouples generation speed from display speed.
```

Honest priority order: AlphaZero value network (skips 80% of rollouts) >
speculative rollout > speculative decoding. Spec decoding is a v3 optimisation.

**Where the project is going:**

```
Trajectory 1 — Portfolio / Proof of Concept (2-3 months)
  MVP as specified. Run on 20-30 benchmark problems.
  Compare committed answers to greedy baseline.
  Strong portfolio piece. Pre-print possible.
  Aligned with placement timeline (April).

Trajectory 2 — Research Publication (12-18 months)
  Full architecture with learned PRM, synthetic contrastive dataset,
  AlphaZero value network, full HITL.
  Requires post-placement resources.
```

---

## PHASE 13 — MVP BUILD SPECIFICATION

### Concrete Build Plan

The user asked for a complete, concrete build plan for the MVP — what to build,
how to verify each component, and what done looks like.

**Full MVP specification produced and saved to:**
`/mnt/user-data/outputs/sl-mvp/MVP_SPEC.md`

**7 components defined:**

```
Component 1 — Node (core/node.py)
  UCT formula implemented. Backpropagation up ancestor chain.
  Verification: 4 unit tests including exact UCT math check.

Component 2 — HeuristicPRM (core/prm.py)
  Rule-based scoring. No training needed.
  Three signal categories with weights:
    Exploration signals: +0.08 per hit, max +0.30
    Commitment signals:  -0.15 per hit, max -0.30
    Coherence signals:   -0.12 per hit, max -0.25
  Verification: 5 unit tests on known good/bad reasoning steps.

Component 3 — OllamaClient (models/ollama_client.py)
  generate() and generate_branches() wrapper.
  JSON parsing with fallback to newline splitting.
  Verification: manual test, must return 2 distinct strings.

Component 4 — SoCEmitter (core/soc.py)
  Colour-coded Rich console output.
  7 phase-specific emitters: on_select, on_expand, on_soc,
  on_backprop, on_prm, on_contradiction, on_gate_open, on_commit.
  Audit log stored for every emission.
  Verification: manual test prints 7 colour-coded lines.

Component 5 — CommitmentGate (core/gate.py)
  3 conditions: branches≥2, depth≥1, adversarial_done
  Returns GateStatus with missing conditions listed.
  Verification: 5 unit tests including exact boundary conditions.

Component 6 — MCTSEngine (core/mcts.py)
  Orchestrates 4 phases per iteration.
  Adversarial check: heuristic (best/worst value gap > 0.2).
  Safety cap: max_iterations = K^depth × 3.
  Returns: committed_answer, best_value, branches_explored, soc_log.

Component 7 — Runner (main.py)
  CLI entry point. Takes problem from argv or uses default.
  Prints SoC stream live, committed answer at end.
```

**Stack:**
```
Language:    Python 3.11+
Model:       qwen2.5:3b via Ollama (local, free, ~2GB)
Libraries:   ollama, pytest, rich
GPU needed:  No (CPU sufficient for 3B model)
```

**Build timeline:**
```
Day 1 (2-3 hrs): Setup → Node → PRM → 9 unit tests passing
Day 2 (2-3 hrs): OllamaClient → SoCEmitter → Gate → 5 more tests passing
Day 3 (2-3 hrs): MCTSEngine → Runner → main.py end-to-end
Day 4 (1-2 hrs): Benchmark 5 problems → answer files → manual review
Total: 8-11 hours focused work
```

**Verification checklist (must pass in order):**
```
[ ] ollama run qwen2.5:3b responds within 10 seconds
[ ] pytest tests/test_node.py  — 4/4
[ ] pytest tests/test_prm.py   — 5/5
[ ] generate_branches returns 2 distinct strings
[ ] SoCEmitter prints 7 colour-coded lines
[ ] pytest tests/test_gate.py  — 5/5
[ ] python main.py runs end-to-end
[ ] benchmark.py produces results table + 5 answer files
[ ] SL answers feel more considered than baseline on 3/5 problems
```

---

## PHASE 14 — OLLAMA FINE-TUNING QUESTION

### Whether to Tune Ollama or Build a New LLM

The user asked whether the Ollama model can be tuned/adjusted, or whether they should
build their own LLM from scratch.

**Direct answer given:** Do not build from scratch.

**Four-level spectrum clarified:**

```
Level 1 — Prompt Engineering (free, immediate)
  System prompts baked into every call.
  Strong role definition: "You are the ROLLOUT ENGINE for SL..."
  Covers ~70% of behavioural changes needed for MVP.

Level 2 — Sampling Parameters (still prompting, more control)
  temperature: 0.9 for rollout (exploratory), 0.3 for commit (focused)
  top_p, top_k, repeat_penalty for diversity
  num_predict to stop before the model concludes

Level 3 — LoRA Fine-tuning (actual weight changes, Kaggle T4 viable)
  Unsloth + PEFT library on Kaggle free T4 GPU
  Only trains ~1-5% of parameters (adapter matrices, not full weights)
  Runtime: 2-4 hours on T4
  Import to Ollama via GGUF + Modelfile
  When needed: specifically for the PRM, after MVP generates training data

Level 4 — Pre-training from scratch (NOT for SL, NOT for Dravvya)
  Petabytes of data, millions in compute, team of researchers
  Different project entirely
```

**Component-specific guidance:**

```
RolloutModel:     Level 1/2 for MVP, Level 3 in v2
PRM scoring:      Level 1/2 partially, Level 3 required eventually
CommittedAnswer:  Level 1/2 always sufficient
SoC emission:     Level 1/2 always sufficient (it is just prompting)
```

**The MVP data flywheel insight:**
The MVP's heuristic PRM generates search traces and scores.
Those traces, once validated, become the training data for the Level 3 fine-tuned PRM.
The MVP builds v2's training set. You cannot skip to v2 without running v1.

**PRM training data format:**
```jsonl
{"input": "Therefore the answer is clearly to use a hash map.", "label": 0.15}
{"input": "But wait — this breaks when two requests arrive simultaneously...", "label": 0.87}
```

---

## CURRENT STATE SUMMARY

```
CONCEPT:        Fully defined and named. 8-letter acronym maps to architecture.
ARCHITECTURE:   Complete. 9 components. All algorithms specified.
SIMULATIONS:    3 run (Behavioral Modeling, RPIE, FEP). All committed.
UI ARTIFACT:    SL.jsx v2 built and presented. 3-panel layout.
IMPROVEMENTS:   8-branch improvement roadmap committed with priority order.
SKILLS:         chat-summary-handoff-skill v2 installed.
GAP ANALYSIS:   10 gaps reviewed. Responses documented.
MVP SPEC:       Complete. 7 components. 4-day build timeline.
                File: /mnt/user-data/outputs/sl-mvp/MVP_SPEC.md
NEXT ACTION:    Run: curl -fsSL https://ollama.com/install.sh | sh
                Then: ollama pull qwen2.5:3b
                Then: build Node → PRM → Gate (day 1)
```

---

## FULL DECISION LOG

```
Decision                                    Reason                              Phase
──────────────────────────────────────────────────────────────────────────────────────
Name stays SL (not PRISM/TRACE/SCOUT) User preference                    7
S-A-L-L-U-L-L-M each maps to architecture  Technical grounding                 7
Two-channel output (SoC + committed)        Non-redundant, decoupled            3
CommitmentGate is non-negotiable           Depth alone ≠ commitment             2
PRM penalises coherence                    Anti-greedy requires reward enforcement 2
SoC contradiction = feature               Causally honest output                3
MCTS over token-level generation          Latent reasoning space search         2
Actor model for concurrency               Race conditions architecturally impossible 9
Dynamic CSP for gate (planned)            Checklist → solver                    9
Fork-based human editing (planned)        COW tree, never blocks MCTS           9
LoRA fine-tuning over building from scratch Correct scope for student project    14
Heuristic PRM for MVP                     MVP generates training data for v2    13
qwen2.5:3b as base model                  Fast, local, free, CPU-viable         13
K=2, D=2 for MVP                          Tractable, verifiable, correct scope  13
Behavioral Modeling System parked         Resume from Layer 3 later             6
```

---

## ARTIFACTS PRODUCED

```
Artifact                                          Status     Location
──────────────────────────────────────────────────────────────────────────────────────
SL.jsx (v1)                                 Superseded In conversation
SL.jsx (v2 — full improvements)             Current    /mnt/user-data/outputs/
chat-handoff-summary/SKILL.md (v1)                Superseded /mnt/user-data/outputs/
chat-summary-handoff-skill/SKILL.md (v2)          Current    /mnt/skills/user/
MVP_SPEC.md                                       Current    /mnt/user-data/outputs/sl-mvp/
handoff-summary.md (session summary)              Current    /mnt/user-data/outputs/
```
