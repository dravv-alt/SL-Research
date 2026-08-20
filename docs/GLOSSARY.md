# SL — Complete Concept & Key Terms Glossary

Every term used in this project, explained simply.
No assumed knowledge. No jargon left unexplained.

---

## HOW TO USE THIS GLOSSARY

Terms are grouped by topic, not alphabetically.
Read in order if you're new. Jump around if you need a specific term.

```
Section 1: Core SL Concepts     ← what SL IS
Section 2: MCTS & Search              ← how the reasoning engine works
Section 3: Reward & Scoring           ← how the system judges reasoning
Section 4: Output & Streaming         ← what you see
Section 5: Human Interaction          ← how you interact with it
Section 6: Compute & Architecture     ← how it runs efficiently
Section 7: Contradiction Handling     ← how it deals with conflicting thoughts
Section 8: Memory & Learning          ← how it improves over time
Section 9: AI/ML Foundations          ← background concepts from the field
Section 10: Research Concepts         ← advanced theory referenced in sessions
```

---

# SECTION 1 — CORE SL CONCEPTS

---

### SL
**What it is:** The project. A new type of AI reasoning system.

**Simple explanation:**
Normal AI thinks completely in silence, then speaks one clean answer.
SL thinks out loud — you watch it explore multiple approaches simultaneously,
see it change its mind, and only gets a final answer after it has genuinely searched
for the best one.

**The acronym:**
```
S — Stream-of-Consciousness   (thinks out loud, in real time)
A — Anti-Greedy               (doesn't just pick the first good answer)
L — Latent-Space              (searches through reasoning space, not just words)
L — Live-Output               (you see it thinking as it happens)
U — Uncertainty-Calibrated    (has formal rules for when it's confident enough)
L — Large                     )
L — Language                  ) — it's built on top of an LLM
M — Model                     )
```

---

### The Salman Khan Observation
**What it is:** The insight that started this project.

**Simple explanation:**
Salman Khan's tweets feel incomplete and out-of-context because he publishes thoughts
the moment they form — before they're resolved into a complete communicable sentence.
Normal people finish a thought internally, then say it.
He externalises at the moment of first formation.

SL does the same thing — but for AI reasoning.

---

### Stream of Consciousness (SoC)
**What it is:** The live output channel of SL.

**Simple explanation:**
While SL is exploring different reasoning approaches, it continuously prints
raw, incomplete, mid-thought text. This is Channel 1.

It looks like this:
```
"this approach assumes the input is always sorted but what if—"
"—wait that breaks when two users hit the endpoint simultaneously—"
"↺ branch A → 73% quality"
"⚡ scratch that, approach B handles edge cases better—"
```

Key properties:
- Sentences don't finish (that's intentional)
- Earlier statements can be contradicted by later ones (that's intentional)
- It reflects what the model actually computed at that exact moment
- It is NOT cleaned up or post-processed

---

### Anti-Greedy Reasoning
**What it is:** The core departure from how normal AI reasons.

**Simple explanation:**
Greedy = taking the first good-looking option.

Normal AI finds an approach that seems correct and runs with it.
SL is forced to explore multiple completely different approaches before
it's allowed to commit to any one of them.

Analogy: Imagine you're solving a maze.
Greedy = take the first path that doesn't immediately dead-end.
Anti-greedy = explore at least 3 different paths before deciding which is best.

---

### CommitmentGate
**What it is:** The formal lock that prevents SL from answering too early.

**Simple explanation:**
SL cannot produce its final answer until ALL of these are true:
```
✓ At least 3 different approaches explored
✓ Explored to at least depth 2 (approaches were stress-tested, not just identified)
✓ At least 2 challenges to the current best answer survived
✓ Novel discovery rate dropped below 5% (no new ideas emerging)
✓ Expected improvement dropped below 3% (more searching won't help much)
✓ Adversarial attack completed (actively tried to destroy the best answer)
```

The gate is non-negotiable. The model cannot bypass it.

**Why it matters:**
Without the gate, any exploration system will still find a locally good answer
and commit. The gate enforces that commitment only happens after genuine global search.

---

### Two-Channel Output
**What it is:** SL has two separate outputs running simultaneously.

```
Channel 1 — SoC Stream
  Starts: immediately
  Style:  raw, incomplete, contradictory
  Ends:   when CommitmentGate opens

Channel 2 — Committed Answer
  Starts: when CommitmentGate opens
  Style:  clean, complete, final
  Emitted: ONCE
```

These are NOT the same thing. Channel 1 is the thinking. Channel 2 is the conclusion.
Disabling Channel 1 doesn't speed up Channel 2 — it just removes the transparency.

---

### Local Optima vs Global Optima
**What it is:** The core problem SL is designed to solve.

**Simple explanation:**
Imagine you're on a hilly landscape trying to find the highest point.

Local optima = the nearest hill. You climb it and think you're at the top.
But there might be a much higher mountain somewhere else you never explored.

Global optima = the actual highest point across the entire landscape.

Normal AI (greedy) = climbs the nearest hill, stops.
SL = explores multiple hills before declaring which one is highest.

In reasoning terms:
Local optima = first reasonable-sounding approach to a problem.
Global optima = best approach after genuinely comparing alternatives.

---

### Latent Space
**What it is:** The "space of reasoning" that SL searches through.

**Simple explanation:**
Latent = hidden, not directly visible.

Normal MCTS (like in chess) searches through possible moves — concrete, enumerable.
SL searches through possible *reasoning approaches* — abstract, infinite.

Each node in SL's tree is not a word or a move.
It's a partial reasoning state: "the thinking that has happened so far on this branch."

---

# SECTION 2 — MCTS & SEARCH

---

### MCTS (Monte Carlo Tree Search)
**What it is:** The search algorithm powering SL's reasoning engine.

**Where it comes from:** Chess and Go engines. AlphaGo used it to beat the world champion.

**Simple explanation:**
MCTS explores a tree of possibilities by running many "simulations" (quick test runs)
to estimate which branches are most promising, then focusing on the best ones.

It has exactly four steps, repeated in a loop:

```
1. SELECT    → which branch to explore next (using UCT formula)
2. EXPAND    → generate new branches from the selected point
3. SIMULATE  → quickly test a branch to see how good it is
4. BACKPROP  → update all parent branches with what we learned
```

In SL, each "branch" is a different reasoning approach, not a game move.

---

### The Four MCTS Phases

**SELECT**
Choosing which branch to explore next.
Uses the UCT formula (see below) to balance:
- Exploring branches that have been good in the past (exploitation)
- Exploring branches that haven't been tried much yet (exploration)

**EXPAND**
Generating new child branches from the selected node.
In SL: asking the model to generate K structurally different reasoning continuations.
"Structurally different" means different assumptions, not different wording.

**SIMULATE (Rollout)**
Running a quick test of a branch to estimate its quality.
In chess: play random moves to the end of the game.
In SL: score the reasoning step using the PRM.

**BACKPROPAGATE (Backprop)**
After simulating, update the quality estimates of all ancestor nodes.
If branch C1 scores 0.85, branch C and the root also get updated.
Formula: new_value = (old_value × old_visits + score) / new_visits

---

### UCT Formula
**What it is:** The formula SL uses to decide which branch to explore next.

**The formula:**
```
UCT(node) = V(node) + C × √( ln(N) / n(node) )

V(node)  = how good this branch has been (exploitation)
C        = exploration constant (1.41 by default)
N        = total visits across all sibling branches
n(node)  = how many times this specific branch has been visited
```

**Simple explanation:**
The formula has two parts:
- Left part (V): goes to branches that have been good
- Right part (√): gives a bonus to branches that haven't been explored much

A branch nobody has visited gets infinite UCT score (always visited first).
A branch that's been visited many times gets a smaller exploration bonus.

This automatically balances exploring new ideas vs. exploiting good ones.

---

### Branching Factor (K)
**What it is:** How many child nodes are created at each expansion.

In the MVP: K=2 (two different reasoning approaches per step).
In the full system: K=3 or adaptive (grows as visits accumulate).

Lower K = fewer branches = faster but potentially misses good approaches.
Higher K = more branches = more thorough but slower.

---

### Tree Depth (D)
**What it is:** How many levels of expansion the MCTS tree goes through.

```
Root (problem)
  ├── Approach A (depth 1)
  │     ├── A deepened (depth 2)
  │     └── A alternative (depth 2)
  └── Approach B (depth 1)
        └── B deepened (depth 2)
```

Depth 1 = identify different approaches.
Depth 2 = stress-test those approaches, find failure modes.
Depth 3 = cross-pollinate insights across branches.

MVP uses D=2. Full system uses D=2-3.

---

### Node
**What it is:** A single point in the MCTS tree.

Each node contains:
```
state:   the reasoning context accumulated to this point
value:   quality score [0, 1] — updated by backpropagation
visits:  how many times MCTS selected this node
depth:   which level of the tree this is
parent:  pointer to the node above
children: list of nodes below
```

---

### Iterative Deepening
**What it is:** Running MCTS in rounds that go progressively deeper.

```
Round 1 (Depth 1): Identify N structurally distinct approaches
                   → apparent winner emerges

Round 2 (Depth 2): Explore top approaches deeper
                   → Round 1 winner may be overturned

Round 3 (Depth 3): Stress-test depth-2 winner against edge cases
                   → Round 2 winner may be overturned

Commit:            Only after CommitmentGate opens
```

The model is explicitly permitted — and incentivised — to overturn every
previous round's winner. This is what makes it genuinely anti-greedy.

---

### RAVE (Rapid Action Value Estimation)
**What it is:** A smarter version of MCTS that shares learning across branches.

**Simple explanation:**
Normal MCTS: if "challenge the current leader" worked well in Branch A,
Branch B doesn't know about it.

RAVE: if "challenge the current leader" worked well ANYWHERE in the tree,
ALL branches benefit from that information.

It maintains an AMAF table (All-Moves-As-First):
every "reasoning move" that's been useful anywhere accumulates a global value estimate.

This massively reduces the number of simulations needed for good value estimates —
branches start with informed priors instead of zero knowledge.

---

### Transposition Table
**What it is:** A cache of previously computed values for repeated sub-problems.

**Simple explanation:**
If the same reasoning sub-problem appears in Branch A and Branch C,
there's no need to solve it twice. Store the result in a hash table.
Look it up the second time instead of recomputing.

Used in chess engines for the same reason — many positions can be reached
through different move sequences, but the position itself is the same.

---

# SECTION 3 — REWARD & SCORING

---

### PRM (Process Reward Model)
**What it is:** The component that scores each REASONING STEP (not the final answer).

**Why "process" matters:**
Normal reward models score whether the final answer is correct.
SL's PRM scores whether each reasoning STEP is worth exploring —
specifically whether it opens new directions or closes them prematurely.

**The reward formula:**
```
reward(step) =
    0.30 × correctness_score           (is this step correct?)
  + 0.30 × exploration_novelty         (how different is it from visited branches?)
  + 0.20 × branch_opening_potential    (does it open new directions?)
  + 0.20 × challenge_to_current_best   (does it threaten the leading solution?)
  - 0.25 × premature_narrowing         (does it collapse solution space too early?)
  - 0.15 × coherence_penalty           (does it prioritise sounding good over being right?)
```

**Key insight:** The PRM explicitly PENALISES coherence and convergence.
This is the opposite of what standard RLHF training rewards.
This is the architectural enforcement of anti-greedy behaviour.

---

### Heuristic PRM
**What it is:** The MVP version of the PRM — rule-based, no training required.

Instead of a trained neural network, uses linguistic markers as proxies:

```
Exploration signals (increases score):
  "however", "alternatively", "but wait", "actually", "fails when",
  "what if", "edge case", "breaks if", "on the other hand"

Commitment signals (decreases score):
  "therefore", "thus", "clearly", "obviously", "the answer is",
  "it is clear", "we can conclude"

Coherence signals (decreases score):
  "in summary", "to conclude", "in conclusion", "to wrap up"
```

Not perfect, but directionally correct. Generates training data for the real PRM.

---

### Ensemble PRM
**What it is:** Three PRMs running simultaneously, each trained on a different objective.

```
PRM 1: Correctness (is this step factually sound?)
PRM 2: Novelty    (is this step distinct from what's been explored?)
PRM 3: Robustness (does this step hold up under adversarial pressure?)
```

When the three models disagree strongly → high uncertainty → more exploration needed.
When they agree → high confidence → can weight this node more heavily.

---

### AlphaZero-Style Value Network
**What it is:** A neural network that estimates branch quality WITHOUT running a rollout.

**Simple explanation:**
Rollout = run the branch all the way to completion, then score it. Slow.
Value network = look at the current node and estimate its quality immediately. Fast.

In chess: AlphaZero's value network could predict who was winning from any board position
without playing out the game. This reduced compute by ~100x.

In SL: when the value network is confident (>threshold), skip the full rollout.
Only run full rollouts when the network is uncertain.
Expected result: 80% of nodes use the fast estimate, 20% get full rollouts.

---

### Adversarial Branch
**What it is:** A dedicated attack branch whose sole purpose is to destroy the current best answer.

**Simple explanation:**
Once SL finds a leading solution, it creates a special branch that:
- Assumes the leading solution is WRONG
- Searches aggressively for failure modes, hidden assumptions, edge cases
- Is explicitly FORBIDDEN from defending the solution

Attack vectors it must check:
```
Hidden assumptions, circular reasoning, Goodhart effects,
calibration failures, observer effects, scaling breakpoints,
distribution shift, self-reinforcing errors, uncertainty collapse
```

After the attack, the solution either:
1. Survives unchanged
2. Survives with modifications (most common)
3. Gets rejected (rare but possible)

This is why the CommitmentGate requires adversarial completion.

---

# SECTION 4 — OUTPUT & STREAMING

---

### SoC Emission Triggers
**What it is:** The specific moments when the SoC stream emits tokens.

```
Trigger 1 — SELECT
  Fires when: MCTS picks a branch to explore
  Emits: "switching to this branch because—"

Trigger 2 — EXPAND
  Fires when: new child branches are generated
  Emits: raw fragments of each new branch, incomplete

Trigger 3 — SIMULATE
  Fires when: a branch is being scored
  Emits: running commentary on the evaluation

Trigger 4 — BACKPROPAGATE
  Fires when: quality scores are updated upward
  Emits: value update (may contradict earlier emissions)

Trigger 5 — CONTRADICTION DETECTED
  Fires when: a branch contradicts a prior one
  Emits: "—wait scratch that because—"
```

---

### Semantic Rate Control
**What it is:** Varying the display speed of SoC tokens based on their importance.

Target: 15 characters per second (average human reading pace for dense content).

But not all content gets the same rate:
```
Contradiction events:    displayed SLOWER (more reading time, it's important)
Branch switch events:    displayed SLOWER with auto-pause
Backprop updates:        displayed at normal rate
Filler fragments:        displayed FASTER or filtered out
```

Implemented via a leaky bucket rate limiter (like a token bucket):
- MCTS generates tokens as fast as it can → fills the bucket
- Emitter drains the bucket at the target rate → steady display
- If bucket overflows (generation too fast) → filter low-value tokens

---

### Causal Honesty
**What it is:** The property that what you read in the SoC is what the model actually computed.

**Why it matters:**
Standard chain-of-thought (CoT) in AI is often POST-HOC rationalisation —
the model decided the answer first, then generated a plausible-sounding explanation.

SL's SoC is designed to be CAUSALLY HONEST:
the token at position T reflects what was computed at that exact moment,
not a cleaned-up narrative constructed after the fact.

**The honest caveat:** There is currently no perfect way to verify causal honesty.
This is Open Research Problem R-03 in the architecture.

---

# SECTION 5 — HUMAN INTERACTION

---

### HITL (Human-in-the-Loop)
**What it is:** The human's ability to interact with SL during its reasoning.

SL has three interaction primitives:

**BOOST**
Increases a node's backpropagated value.
Use when: you know a branch is more promising than the model thinks.
Effect: that branch gets higher UCT priority, explored more deeply.

**PRUNE**
Removes a branch from UCT selection entirely.
Use when: you have domain knowledge making a branch obviously wrong.
Effect: MCTS never explores that branch again.
Example: "B won't work, the API doesn't support that call."

**INJECT**
Adds knowledge to the SoC stream mid-exploration.
Use when: you have information the model doesn't have.
Effect: subsequent simulations condition on the injected fact.
Example: "The rate limit is 100 req/s."

---

### Human MCTS
**What it is:** The vision of how human and SL work together.

```
Model provides: exploration bandwidth (tries many approaches fast)
Human provides: domain knowledge (knows which approaches are wrong/right)
Combined:       better than either alone
```

The SoC stream is the interface. You read it like a live feed of the model's thinking
and intervene when you spot something it's getting wrong.

---

### COW Tree (Copy-On-Write)
**What it is:** The mechanism that allows human edits without blocking MCTS.

**Simple explanation:**
When a human edits a past reasoning step, you can't just change it — everything
downstream already conditioned on it.

COW = instead of editing the original, create a FORK (copy) from the edit point.
The original branch continues. The fork explores what would have happened with the edit.
The human can then choose which version to keep.

Like Git branching, but for reasoning trees.

---

### Operational Transform (OT)
**What it is:** Algorithm ensuring consistent results when human and model edit simultaneously.

**Where you've seen it:** Google Docs. When two people type at the same time,
OT ensures the document ends up consistent regardless of who typed first.

In SL: when a human injects text at the same moment MCTS is writing to the tree,
OT ensures the final state is consistent and neither edit is silently lost.

---

# SECTION 6 — COMPUTE & ARCHITECTURE

---

### Three-Model Split
**What it is:** Using three separate models instead of one, each specialised for a different role.

```
RolloutModel:  Small (7B), quantised (INT8), fast (<100ms per call)
               Used for: MCTS simulations and SoC emission during exploration
               Runs: 95% of the time

MainModel:     Large, full precision, slow
               Used for: committed answer generation ONLY
               Runs: ONCE per query, when CommitmentGate opens

PRMModel:      Medium, specialised for scoring
               Used for: evaluating each reasoning step
               Can be distilled from MainModel
```

This is the single biggest compute reduction in the architecture.
The expensive MainModel fires once. The cheap RolloutModel handles everything else.

---

### Quantisation (INT8, INT4)
**What it is:** Compressing a model's weights to use less memory and run faster.

**Simple explanation:**
AI model weights are normally stored as 32-bit or 16-bit floating point numbers.
INT8 = store them as 8-bit integers instead → 4× smaller, 2-3× faster.
INT4 = store as 4-bit integers → 8× smaller, but some quality loss.

For SL's RolloutModel (which just needs to be "good enough, fast"):
INT8 or INT4 is appropriate.
For the MainModel (which needs to be as good as possible):
full precision (FP16 or FP32).

---

### KV Cache (Key-Value Cache)
**What it is:** Storing the results of attention computations to avoid recomputing them.

**Simple explanation:**
In a transformer model, computing attention is expensive.
If many branches share the same prefix (e.g., they all start with the same problem statement),
you only need to compute attention on that prefix ONCE and reuse the result.

Shared prefix KV cache in SL:
Problem statement + common early reasoning = computed once, shared by all branches.
Only the branch-specific parts need fresh computation.

Estimated savings: 60-70% on attention compute for a typical K=3, D=2 tree.

---

### Speculative Decoding
**What it is:** A technique where a small model drafts tokens, a large model verifies them.

**How it works:**
1. Small (fast) draft model generates N tokens speculatively
2. Large (slow) verifier model checks all N tokens in one parallel pass
3. Accepted tokens: free (cost one verification pass for N tokens)
4. Rejected tokens: discard, restart from rejection point

**In SL specifically:**
The bottleneck is NUMBER OF ROLLOUTS, not speed of each rollout.
Speculative decoding helps with rollout speed (2-3×) but doesn't reduce rollout count.

The AlphaZero value network (which skips rollouts entirely) is a bigger win.
Speculative decoding is a v3 optimisation.

---

### Actor Model
**What it is:** A concurrency pattern where each component is an independent "actor"
that only communicates via messages, never sharing memory directly.

**Why it matters for SL:**
Without it: MCTS engine and SoC emitter might both try to read/write the tree
simultaneously → race conditions → crashes or corrupted state.

With it:
```
TreeActor:   owns all tree state exclusively
MCTSActor:   sends "expand(node)" messages, receives results
SoCEmitter:  sends "read_state" requests, receives snapshots
HumanActor:  sends "edit(node)" messages, receives fork confirmations
```

No shared state → race conditions are architecturally impossible.

---

### Race Condition
**What it is:** A bug that happens when two processes try to use the same resource simultaneously.

**Simple example:**
Thread A reads value (0.5), Thread B reads value (0.5).
Thread A writes 0.7, Thread B writes 0.8.
Final value is 0.8 — Thread A's update is lost.

SL has three distinct race condition sources:
```
1. MCTS + SoC emitter reading/writing tree simultaneously
2. Human edit arriving while MCTS is mid-simulation
3. Parallel rollouts trying to write to shared parent nodes
```

Solutions: versioned snapshots (source 1), event sourcing (source 2),
CAS lock-free updates (source 3), or Actor model (all three).

---

### CAS (Compare-And-Swap)
**What it is:** A low-level hardware operation for lock-free concurrent updates.

```python
# Pseudocode:
loop:
    old_value = node.value
    new_value = update_fn(old_value, score)
    if CAS(node.value, old_value, new_value):
        break   # success — nobody else changed it
    # else: retry — somebody else updated first
```

"Compare": check the value is still what I read.
"Swap": only update if nobody else changed it in the meantime.

This eliminates locks while still being safe under concurrency.

---

### Event Sourcing
**What it is:** Instead of updating state directly, append every change as an event to an immutable log.

**Simple explanation:**
Normal approach: "balance = 100", then "balance = 90" (overwrites).
Event sourcing: [deposit 100] → [withdraw 10] → replay to get current state.

For SL: every MCTS step, human edit, and SoC emission is an EVENT appended
to a log. The current state is always reconstructible by replaying the log.

Benefits:
- Full audit trail of every reasoning step
- Rollback = replay to a previous log position
- Conflicts resolved by canonical event ordering

---

# SECTION 7 — CONTRADICTION HANDLING

---

### Contradiction Types (Three-Way Classification)

**Type 1 — Temporal Revision**
Same context, explicit position reversal.
The model changed its mind.
```
T=1: "approach X is optimal"
T=7: "—wait X fails at the edge case, scratch that"
```
Handling: sharp backpropagation update, clear revision marker.
PRM: +0.10 (correct epistemic behaviour — updating is good).

**Type 2 — Context-Dependent**
P(belief in context A) and P(belief in context B) are both valid.
Not a contradiction — just context sensitivity.
```
"works well for small inputs—"  ... "—different story at scale"
```
Handling: maintain both positions with context tags. No CONTRADICTS edge.
PRM: +0.05

**Type 3 — Genuine Inconsistency**
Same context, same premises, contradictory conclusions.
```
"X is faster because of Y" ... "Y actually makes X slower"
```
Handling: flag for adversarial branch. Reduce node value.
PRM: -0.15

---

### Contradiction Graph
**What it is:** A persistent graph storing every contradiction discovered during search.

Each contradiction becomes an edge:
```
CONTRADICTS(timestamp_A, timestamp_B, type, precision_weight)
REVISES(old_belief, new_belief, triggering_event)
CONDITIONALLY_HOLDS(belief, context_tag)
```

This graph persists even after a contradiction is "resolved."
"You changed your mind on X at step 7" is a fact worth preserving.

---

### Stated vs. Revealed Preference Gap
**What it is:** The most information-rich signal in the behavioral modeling system.

**Simple explanation:**
Stated preference = what someone SAYS they do.
Revealed preference = what they ACTUALLY do.

The GAP between the two is not noise — it's data.
A person who claims to be data-driven but makes gut decisions under pressure tells
you more about their actual belief structure than ten consistent statements ever could.

This insight came from the behavioral modeling simulation (Phase 6, Simulation 1)
and changed the entire design of Layer 3 of that architecture.

---

# SECTION 8 — MEMORY & LEARNING

---

### Episodic Memory
**What it is:** SL storing records of past searches to inform future ones.

After each successful run, stored:
```
problem_embedding: dense vector of problem type
search_trace:      full MCTS tree (compressed)
branch_outcomes:   which approaches worked, which failed
winning_synthesis: what the committed answer looked like
meta_tags:         domain, difficulty, reasoning type
```

On a new problem: find the K most similar past problems,
initialise branch priors from their outcomes.

This is how SL gets faster on domains it has seen before.

---

### Nogood Learning
**What it is:** Storing failed reasoning paths as constraints to avoid repeating them.

**From CSP (Constraint Satisfaction Problems):**
A "nogood" is a combination of choices that was proven to fail.
Store it. Never explore that combination again.

In SL: if "pure Bayesian without language model" failed in 5 different
AI architecture problems, that's a persistent nogood — never explore it again
without human override.

**Constraint decay:**
Old nogoods should fade over time (what failed a year ago might work now).
```
nogood_weight(age) = base_weight × e^(-λ × age)
```

---

### LoRA (Low-Rank Adaptation)
**What it is:** A technique for fine-tuning AI models without retraining all parameters.

**Simple explanation:**
A 7B model has 7 billion parameters. Retraining all of them requires:
- Massive GPU resources
- Months of compute time
- Huge dataset

LoRA says: instead of updating all weights, add small "adapter" matrices
to a few key layers. Only train the adapters (~1-5% of total parameters).

Result:
- Runs on a single Kaggle T4 GPU (free)
- Takes 2-4 hours instead of months
- Quality comparable to full fine-tuning for most tasks

For SL: used to fine-tune the PRM once the MVP has generated training data.

---

### Self-Improvement Loop
**What it is:** SL using its own outputs to improve itself.

```
1. Run MVP on 100 problems (heuristic PRM)
2. Collect (reasoning_step, heuristic_score) pairs
3. Human validates ~100 most informative examples
4. Fine-tune PRM on validated data (LoRA on Kaggle T4)
5. New PRM is better than heuristic
6. Run improved system on 100 more problems
7. Repeat
```

The MVP generates its own training data for v2.
The data flywheel: you cannot get to v2 without running v1.

---

# SECTION 9 — AI/ML FOUNDATIONS

---

### LLM (Large Language Model)
**What it is:** The base AI model SL is built on top of.

Models like GPT-4, Claude, Llama, Qwen2.5.
Trained on massive text datasets to predict the next token.
SL does not replace these — it wraps them with the MCTS+SoC architecture.

---

### Autoregressive Generation
**What it is:** How standard LLMs generate text — one token at a time, left to right.

```
Input: "The capital of France is"
Step 1: predict "Paris"    (most likely next token)
Step 2: predict "."        (most likely next token given "Paris")
```

Each token is generated after a full forward pass through all model layers.
By the time a token appears, the model has "thought completely" about it.
SL's SoC breaks this — emitting tokens at intermediate computation stages.

---

### RLHF (Reinforcement Learning from Human Feedback)
**What it is:** The training method that makes AI assistants helpful and harmless.

Humans rate AI outputs (good/bad). A reward model learns these preferences.
The AI is then trained to maximise that reward.

**Why it's relevant to SL:**
RLHF specifically rewards coherence, completeness, and contextual grounding.
SL's PRM penalises exactly these things.
This means standard RLHF training would destroy SL's anti-greedy behaviour.
Fine-tuning SL requires a custom reward signal, not standard RLHF.

---

### Fine-Tuning
**What it is:** Taking a pre-trained model and continuing training on a smaller, specific dataset.

The model has already learned language from billions of examples.
Fine-tuning teaches it to behave differently in a specific domain or for a specific role.

For SL: fine-tuning the PRM model to score anti-greedy reasoning steps correctly.

---

### Ollama
**What it is:** A tool for running AI models locally on your own machine.

Instead of calling an API (OpenAI, Anthropic) and paying per token,
Ollama runs the model on your CPU or GPU. Free, private, no internet required.

Models available: Qwen2.5, Llama3.2, Mistral, Phi-3.5, etc.

For SL MVP: run Qwen2.5:3B locally via Ollama.

---

### Quantisation (in Ollama context)
**What it is:** Running models in compressed form to use less RAM.

Ollama supports:
```
:3b      = 3 billion parameters, standard precision
:3b-q4   = 3B parameters, 4-bit quantised (smaller, faster, slightly worse)
:7b      = 7 billion parameters
```

Qwen2.5:3B needs ~2GB RAM. Full-precision 7B needs ~14GB. 4-bit 7B needs ~4GB.

---

### Temperature
**What it is:** A sampling parameter controlling how random/creative the model's outputs are.

```
Low (0.1-0.3):  Very focused. Almost always picks highest probability token.
                Good for: committed answers, factual queries.

Medium (0.7-0.9): Balanced. Creative but coherent.
                Good for: most tasks.

High (1.0-1.3): Very random. Unexpected word choices.
                Good for: SL's rollout model (we WANT unpredictable exploration).
```

SL uses:
- Temperature 0.9 for the RolloutModel (exploratory SoC)
- Temperature 0.3 for the MainModel (committed answer)

---

### System Prompt
**What it is:** Permanent instructions given to the model before every conversation.

```python
messages = [
    {
        "role": "system",
        "content": "You are the ROLLOUT ENGINE for SL.
                    Never conclude. Never say 'therefore'.
                    Only explore. Generate branches, not answers."
    },
    {
        "role": "user",
        "content": "Problem: Design a rate limiter..."
    }
]
```

System prompts are the primary mechanism for controlling model behaviour
before reaching for fine-tuning. Covers ~70% of needed behaviour changes for the MVP.

---

# SECTION 10 — RESEARCH CONCEPTS

---

### Free Energy Principle (FEP)
**What it is:** Karl Friston's theory that all adaptive systems minimise variational free energy.

**Simple explanation:**
Perception = the brain generating predictions about the world and updating them
when predictions don't match reality (prediction error minimisation).

Action = instead of updating your beliefs, change the world to match your predictions.

Both perception and action are explained by one principle: minimise surprise (free energy).

**In SL:** FEP's precision-weighting mechanism was borrowed for the Contradiction
Resolution Engine. Precision = how confident the model is in a prior belief.
High precision → needs strong evidence to update. Low precision → updates easily.

**The three-level insight (from Phase 6 simulation):**
FEP is not falsifiable at the mathematical level (it's definitionally true for adaptive systems).
It IS empirically testable at the neuroscientific level (specific predictions about cortex).
Critics and defenders argue at different levels and are both right about their own.

---

### Active Inference
**What it is:** The action-selection component of the Free Energy Principle.

**Simple explanation:**
Instead of just updating beliefs (perception), an agent can take actions that make
the world match its predictions. It chooses actions that minimise expected free energy.

In SL's context:
The user is modelled as an active inference agent. Their statements are "actions"
they take to minimise their prediction error about the world.
The system does meta-inference — recovering their belief model from observing their verbal actions.

---

### Predictive Processing
**What it is:** A theory of how the brain works as a hierarchical prediction machine.

Each level of the cortical hierarchy:
- Sends down predictions to the level below
- Receives prediction errors back from below
- Updates its model to minimise those errors

Levels go from: raw sensory → sentiment/tone → topics/goals → values/beliefs → meta-beliefs.

In SL: the feature extraction hierarchy for the behavioral modeling system
was structured around this (fast → medium → slow timescale features).

---

### Bayesian Updating
**What it is:** Formally updating beliefs when new evidence arrives.

```
P(belief | evidence) = P(evidence | belief) × P(belief) / P(evidence)

Prior:     P(belief) — what you thought before the evidence
Likelihood: P(evidence | belief) — how likely this evidence if belief is true
Posterior: P(belief | evidence) — updated belief after seeing evidence
```

**In SL:** The behavioral modeling system's particle filter uses Bayesian
updating to track P(belief | context) — the probability that a user holds a belief
given a specific conversational context.

---

### Particle Filter
**What it is:** A computational method for tracking probability distributions over time
when the state space is too large to enumerate.

**Simple explanation:**
Instead of tracking every possible belief state (impossible for open-domain beliefs),
maintain N "particles" — N sampled belief configurations.
When new evidence arrives, weight particles by how well they explain the evidence.
Resample: keep particles consistent with the evidence, discard those that don't fit.

For SL's behavioral modeling:
Each particle = one possible configuration of the user's beliefs.
Over time, the particle cloud converges toward the most plausible belief configuration.

---

### Gaussian Process (GP)
**What it is:** A probabilistic model for functions — instead of a single prediction,
gives a distribution over predictions including uncertainty estimates.

**In SL:** Used in the behavioral modeling system's trajectory projector.

Key property relevant to SL:
GP uncertainty INFLATES when data is sparse (no recent observations → become less certain).
This is "epistemic humility built in" — the system correctly becomes less confident
the longer it goes without new evidence from the user.

---

### Dynamic CSP (Constraint Satisfaction Problem)
**What it is:** Finding an assignment that satisfies a set of constraints, where the
constraints themselves can change as search progresses.

**Simple explanation:**
A Sudoku puzzle is a CSP: fill in numbers such that every row, column, and box
has each number exactly once.

Dynamic CSP = constraints can be added or removed mid-solve.

In SL: CommitmentGate conditions are constraints.
At depth 1: "explore at least 3 branches" is a hard constraint.
At depth 3: "adversarial branch complete" becomes a new constraint.
Nogoods from past searches are constraints loaded at the start.

**Why better than a checklist:**
CSP with soft weights can find the best satisfying assignment,
not just check a binary pass/fail list.

---

### Nogood (CSP Term)
**What it is:** A combination of assignments proven to be inconsistent — a constraint
saying "never combine these choices."

In SL: a failed reasoning path.
If "pure Bayesian without language model" failed in multiple problems,
store it as a nogood — never explore that combination again.

---

## QUICK REFERENCE — MOST USED TERMS

```
Term                   One-Line Definition
──────────────────────────────────────────────────────────────────────────
SL               AI that thinks out loud via MCTS before committing
SoC (Stream of Cons.)  Live raw output channel showing reasoning as it happens
MCTS                   Search algorithm: Select → Expand → Simulate → Backprop
UCT                    Formula for choosing which branch to explore next
PRM                    Model that scores reasoning STEPS (not final answers)
CommitmentGate         Lock preventing final answer until exploration is complete
Anti-greedy            Forced exploration of alternatives before committing
Two-channel output     SoC stream (continuous) + Committed answer (once)
HITL                   Human interaction: BOOST, PRUNE, INJECT
BOOST                  Tell SL a branch is more promising than it thinks
PRUNE                  Tell SL to abandon a branch (you know it's wrong)
INJECT                 Add knowledge to the reasoning mid-exploration
RAVE                   Cross-branch action value sharing (makes MCTS faster)
AlphaZero value net    Skip rollouts when confident (5-10x fewer simulations)
Three-model split      Rollout (fast/small) + Main (slow/big) + PRM (specialised)
Actor model            No shared state; components communicate via messages only
Race condition         Two processes trying to use same resource simultaneously
KV cache               Store attention results to avoid recomputing shared prefixes
LoRA                   Fine-tune only 1-5% of weights using adapter matrices
Ollama                 Run AI models locally for free
Temperature            Controls how random/exploratory model outputs are
Local optima           First good-looking answer (the trap)
Global optima          Best answer after genuine exploration (the goal)
Adversarial branch     Dedicated attack on the best solution to find failure modes
Type 1 contradiction   Model changed its mind (temporal revision)
Type 2 contradiction   Context-dependent — not a real contradiction
Type 3 contradiction   Genuine inconsistency — most information-rich signal
Stated vs revealed     Gap between what someone says they do vs what they do
Episodic memory        Store of past searches to inform future ones
Nogood                 Failed reasoning path stored as a constraint to avoid
CSP                    Constraint Satisfaction Problem (CommitmentGate formulation)
FEP                    Free Energy Principle — minimise surprise
Active inference        Take actions that make world match predictions
Bayesian updating       Formally update beliefs when new evidence arrives
Particle filter         Track belief distribution using N sampled configurations
Gaussian Process        Probabilistic model whose uncertainty inflates with sparse data
```
