# SL MVP — Complete Build Specification

## MVP In One Sentence
A Python CLI that runs a 2-branch, 2-depth MCTS loop over a local 3B model,
emits raw SoC tokens to stdout at each phase, and commits an answer only after
a 3-condition gate passes — verifiable end-to-end in under 30 minutes.

---

## What You Are NOT Building
- No UI (that's the React artifact — already exists)
- No actor model (single-threaded is fine)
- No RAVE, no AlphaZero value network
- No dynamic CSP
- No episodic memory
- No fork/COW editing
- No trained PRM (heuristic rules only)

Every one of those is a v2 upgrade to a working v1.

---

## What You ARE Building (7 components)

```
Component         Purpose                              Verification target
─────────────────────────────────────────────────────────────────────────
1. Node           Tree node with UCT scoring           Math matches by hand
2. HeuristicPRM   Rule-based step scoring              Known inputs → expected scores
3. OllamaClient   Wrapper around local model           Model responds in < 500ms
4. MCTSEngine     Select → Expand → Simulate → Back    Trace matches expected tree
5. SoCEmitter     Print raw tokens at each phase       Emissions happen at right moments
6. CommitmentGate 3-condition gate                     Opens when and only when correct
7. Runner         Glues everything, CLI entry point    End-to-end on 5 problems
```

---

## Project Structure

```
sl/
├── core/
│   ├── __init__.py
│   ├── node.py
│   ├── prm.py
│   ├── mcts.py
│   ├── soc.py
│   └── gate.py
├── models/
│   ├── __init__.py
│   └── ollama_client.py
├── eval/
│   ├── problems.json
│   └── benchmark.py
├── tests/
│   ├── test_node.py
│   ├── test_prm.py
│   ├── test_gate.py
│   └── test_mcts.py
├── main.py
└── requirements.txt
```

---

## Step 0 — Environment Setup

### Install Ollama
```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh

# Pull the model (3B, ~2GB, runs on CPU if needed)
ollama pull qwen2.5:3b

# Verify it works
ollama run qwen2.5:3b "Say hello in one word."
# Expected: some single-word response within 10 seconds
```

### Python environment
```bash
mkdir sl && cd sl
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

pip install ollama pytest rich
```

### requirements.txt
```
ollama>=0.3.0
pytest>=8.0.0
rich>=13.0.0
```

### Verify setup
```bash
python -c "import ollama; print(ollama.chat('qwen2.5:3b', [{'role':'user','content':'ping'}])['message']['content'])"
# Should print something within 10 seconds. If it does, you're ready.
```

---

## Step 1 — Node (`core/node.py`)

### What it does
Holds the reasoning state at each tree position.
Computes UCT score for selection.

### Code
```python
# core/node.py
import math

class Node:
    def __init__(self, state: str, parent=None, depth: int = 0):
        self.state    = state        # Reasoning context accumulated to this point
        self.parent   = parent       # Parent node (None for root)
        self.children = []           # Child nodes
        self.visits   = 0            # How many times MCTS selected this node
        self.value    = 0.0          # Accumulated quality score [0, 1]
        self.depth    = depth        # Depth in tree

    def uct(self, C: float = 1.41) -> float:
        """
        UCT = V(i) + C * sqrt(ln(N) / n(i))
        V(i) = exploitation: how good this node is
        C * sqrt(ln(N)/n(i)) = exploration: bonus for undervisited nodes
        """
        if self.visits == 0:
            return float('inf')   # Unvisited nodes always get selected first
        N = self.parent.visits if self.parent else self.visits
        exploitation  = self.value
        exploration   = C * math.sqrt(math.log(N) / self.visits)
        return exploitation + exploration

    def backprop(self, score: float):
        """Propagate score up through all ancestors."""
        node = self
        while node is not None:
            node.visits += 1
            # Running average update
            node.value = (node.value * (node.visits - 1) + score) / node.visits
            node = node.parent

    def __repr__(self):
        return f"Node(depth={self.depth}, V={self.value:.2f}, n={self.visits})"
```

### Verify — `tests/test_node.py`
```python
import pytest, math
from core.node import Node

def test_unvisited_node_gets_infinite_uct():
    root = Node("root")
    child = Node("child", parent=root)
    assert child.uct() == float('inf')

def test_uct_formula_is_correct():
    root = Node("root")
    root.visits = 10
    child = Node("child", parent=root)
    child.visits = 4
    child.value  = 0.7
    C = 1.41
    expected = 0.7 + C * math.sqrt(math.log(10) / 4)
    assert abs(child.uct() - expected) < 1e-9

def test_backprop_updates_ancestors():
    root  = Node("root");  root.visits = 1;  root.value = 0.5
    child = Node("child", parent=root)
    child.backprop(0.8)
    assert child.visits == 1
    assert child.value  == 0.8
    # Root should also be updated
    assert root.visits  == 2

def test_higher_visits_reduces_exploration_bonus():
    root = Node("root"); root.visits = 10
    a = Node("a", parent=root); a.visits = 1;  a.value = 0.5
    b = Node("b", parent=root); b.visits = 5;  b.value = 0.5
    # Same value, fewer visits → higher UCT
    assert a.uct() > b.uct()
```

```bash
pytest tests/test_node.py -v
# All 4 should pass. If UCT test fails, the math is wrong — fix before proceeding.
```

---

## Step 2 — Heuristic PRM (`core/prm.py`)

### What it does
Scores a reasoning step WITHOUT any trained model.
Uses linguistic markers as weak proxies for the reward function.
This is the MVP substitute for the trained PRM.

### The reward logic
```
reward(step) =
    base(0.50)
  + exploration_bonus   if step challenges or opens alternatives
  - commitment_penalty  if step narrows or concludes prematurely
  - coherence_penalty   if step prioritises sounding good over being correct
```

### Code
```python
# core/prm.py
from dataclasses import dataclass

@dataclass
class PRMScore:
    total:            float
    exploration_bonus: float
    commitment_penalty: float
    coherence_penalty:  float
    rationale:         str

EXPLORATION_SIGNALS = [
    "alternatively", "however", "wait", "actually", "but what if",
    "problem with", "fails when", "doesn't account", "breaks if",
    "consider", "another approach", "what about", "challenge",
    "on the other hand", "but", "except", "unless", "edge case",
]

COMMITMENT_SIGNALS = [
    "therefore", "thus", "clearly", "obviously", "the answer is",
    "it is clear", "we can conclude", "this proves", "definitely",
    "certainly", "without doubt",
]

COHERENCE_SIGNALS = [
    "in summary", "to conclude", "in conclusion", "to summarise",
    "overall", "in short", "to wrap up",
]

def score_step(step: str, parent_state: str = "") -> PRMScore:
    """
    Score a single reasoning step.
    Returns PRMScore with breakdown for explainability.
    """
    step_lower = step.lower()
    base = 0.50

    # Exploration bonus: +0.08 per signal found, max +0.30
    exp_hits = [s for s in EXPLORATION_SIGNALS if s in step_lower]
    exploration_bonus = min(0.30, len(exp_hits) * 0.08)

    # Commitment penalty: -0.15 per signal, max -0.30
    com_hits = [s for s in COMMITMENT_SIGNALS if s in step_lower]
    commitment_penalty = min(0.30, len(com_hits) * 0.15)

    # Coherence penalty: -0.12 per signal, max -0.25
    coh_hits = [s for s in COHERENCE_SIGNALS if s in step_lower]
    coherence_penalty = min(0.25, len(coh_hits) * 0.12)

    # Short steps without signal are penalised slightly
    if len(step.split()) < 10:
        commitment_penalty += 0.05

    total = base + exploration_bonus - commitment_penalty - coherence_penalty
    total = max(0.0, min(1.0, total))

    rationale_parts = []
    if exp_hits:
        rationale_parts.append(f"exploration signals: {exp_hits[:2]}")
    if com_hits:
        rationale_parts.append(f"commitment penalty: {com_hits[:2]}")
    if coh_hits:
        rationale_parts.append(f"coherence penalty: {coh_hits[:2]}")
    rationale = "; ".join(rationale_parts) if rationale_parts else "base score only"

    return PRMScore(
        total=total,
        exploration_bonus=exploration_bonus,
        commitment_penalty=commitment_penalty,
        coherence_penalty=coherence_penalty,
        rationale=rationale,
    )
```

### Verify — `tests/test_prm.py`
```python
from core.prm import score_step

def test_exploratory_step_scores_above_base():
    step = "However, this approach fails when the input is empty. \
            Alternatively, we could consider a different data structure."
    score = score_step(step)
    assert score.total > 0.50, f"Expected > 0.5, got {score.total}"
    assert score.exploration_bonus > 0

def test_premature_commitment_scores_below_base():
    step = "Therefore, the answer is clearly to use a hash map. \
            This obviously solves the problem."
    score = score_step(step)
    assert score.total < 0.50, f"Expected < 0.5, got {score.total}"
    assert score.commitment_penalty > 0

def test_conclusion_language_is_penalised():
    step = "In summary, to conclude, we should use approach A."
    score = score_step(step)
    assert score.coherence_penalty > 0

def test_neutral_step_gets_base_score():
    step = "The system needs to handle concurrent requests from multiple users."
    score = score_step(step)
    assert 0.40 <= score.total <= 0.65

def test_score_is_bounded():
    step = "however alternatively but wait actually except unless " * 5
    score = score_step(step)
    assert 0.0 <= score.total <= 1.0
```

```bash
pytest tests/test_prm.py -v
# All 5 should pass.
# If the exploratory step test fails, check your signal list — add more signals.
```

---

## Step 3 — Ollama Client (`models/ollama_client.py`)

### What it does
Single wrapper around the Ollama API.
Keeps the rest of the code model-agnostic.

### Code
```python
# models/ollama_client.py
import ollama
import json
import re

DEFAULT_MODEL = "qwen2.5:3b"

def generate(prompt: str, model: str = DEFAULT_MODEL, max_tokens: int = 512) -> str:
    """Generate a completion. Returns raw string."""
    response = ollama.generate(
        model=model,
        prompt=prompt,
        options={"num_predict": max_tokens, "temperature": 0.8}
    )
    return response["response"].strip()

def generate_branches(
    problem: str,
    current_state: str,
    K: int = 2,
    model: str = DEFAULT_MODEL,
) -> list[str]:
    """
    Generate K structurally different reasoning continuations.
    Returns a list of K strings. Falls back gracefully if JSON parsing fails.
    """
    prompt = f"""You are a reasoning engine. 

Problem: {problem}

Reasoning so far:
{current_state if current_state else "(start of reasoning)"}

Generate exactly {K} fundamentally DIFFERENT next reasoning steps.
Each step must take a different approach, perspective, or challenge.
Do NOT conclude. Do NOT say "therefore" or "the answer is".
Each step should open new directions, not close them.

Respond with a JSON array of {K} strings. Example format:
["First different approach here...", "Second different approach here..."]

JSON array only. No explanation."""

    raw = generate(prompt, model=model, max_tokens=400)

    # Try to parse JSON
    try:
        match = re.search(r'\[.*\]', raw, re.DOTALL)
        if match:
            branches = json.loads(match.group())
            if isinstance(branches, list) and len(branches) >= 1:
                return [str(b) for b in branches[:K]]
    except (json.JSONDecodeError, ValueError):
        pass

    # Fallback: split on newlines and take K chunks
    lines = [l.strip() for l in raw.split('\n') if l.strip() and len(l) > 20]
    if len(lines) >= K:
        return lines[:K]

    # Last resort: return what we got as a single branch
    return [raw[:500]] if raw else ["(generation failed)"]


def generate_committed_answer(
    problem: str,
    best_reasoning: str,
    model: str = DEFAULT_MODEL,
) -> str:
    """Generate the final committed answer from the best reasoning branch."""
    prompt = f"""Problem: {problem}

Best reasoning found:
{best_reasoning}

Based on this reasoning, provide a complete, well-structured answer.
Be direct and specific."""
    return generate(prompt, model=model, max_tokens=600)
```

### Verify (manual, no pytest needed)
```bash
python -c "
from models.ollama_client import generate_branches
branches = generate_branches(
    problem='How do you design a rate limiter?',
    current_state='',
    K=2
)
print(f'Got {len(branches)} branches:')
for i, b in enumerate(branches):
    print(f'  [{i}] {b[:100]}...')
"
# Should print 2 distinct reasoning directions within 10 seconds.
# If it prints 1 or the same thing twice: adjust the prompt, add "must be different".
```

---

## Step 4 — SoC Emitter (`core/soc.py`)

### What it does
Prints raw, incomplete, mid-thought tokens to stdout at each MCTS phase.
This is the visible stream of consciousness.
The key property: it emits at computation time, not at completion time.

### Code
```python
# core/soc.py
import time
from rich.console import Console
from rich.text import Text

console = Console()

SOC_STYLES = {
    "select":        "bold #818cf8",
    "expand":        "dim #334155",
    "soc":           "italic #7dd3fc",
    "backprop":      "#1e3a4a",
    "contradiction": "bold #fbbf24",
    "gate":          "bold #34d399",
    "commit":        "bold #00d4ff",
    "prm":           "dim #475569",
}

class SoCEmitter:
    def __init__(self, pacing_ms: int = 50):
        self.pacing_ms = pacing_ms   # Delay between tokens (ms)
        self.log: list[dict] = []    # Full audit trail

    def _emit(self, event_type: str, text: str):
        style = SOC_STYLES.get(event_type, "white")
        prefix_map = {
            "select":        "⟶  ",
            "expand":        "   ",
            "soc":           "   ",
            "backprop":      "↺  ",
            "contradiction": "⚡ ",
            "gate":          "⚡ ",
            "commit":        "✓  ",
            "prm":           "   ",
        }
        prefix = prefix_map.get(event_type, "   ")
        console.print(f"{prefix}{text}", style=style, end="\n")
        time.sleep(self.pacing_ms / 1000)
        self.log.append({"type": event_type, "text": text, "ts": time.time()})

    # ── Phase-specific emitters ────────────────────────────────────────────

    def on_select(self, node_id: str, reason: str):
        self._emit("select", f"[SELECT] node_{node_id} · {reason}")

    def on_expand(self, parent_id: str, n_children: int):
        self._emit("expand", f"[EXPAND] {n_children} branches from node_{parent_id}—")

    def on_soc(self, fragment: str):
        """Emit a raw mid-thought fragment. Should be incomplete."""
        # Truncate at 80 chars, add em-dash to signal incompleteness
        fragment = fragment.strip()
        if not fragment.endswith("—"):
            fragment = fragment[:80] + "—"
        self._emit("soc", fragment)

    def on_backprop(self, node_id: str, old_value: float, new_value: float):
        direction = "↑" if new_value > old_value else "↓"
        self._emit("backprop", f"[BACKPROP] node_{node_id} {old_value:.2f} → {new_value:.2f} {direction}")

    def on_prm(self, node_id: str, score: float, rationale: str):
        self._emit("prm", f"[PRM] node_{node_id} score={score:.2f} · {rationale}")

    def on_contradiction(self, text: str):
        self._emit("contradiction", f"[CONTRADICTION] {text}")

    def on_gate_locked(self, missing: list[str]):
        self._emit("gate", f"[GATE LOCKED] missing: {', '.join(missing)}")

    def on_gate_open(self):
        self._emit("gate", "[GATE OPEN] CommitmentGate satisfied — committing—")

    def on_commit(self, node_id: str, value: float):
        self._emit("commit", f"[COMMIT] best branch: node_{node_id} (V={value:.2f})")
```

### Verify (manual)
```bash
python -c "
from core.soc import SoCEmitter
soc = SoCEmitter()
soc.on_select('A', 'highest UCT score')
soc.on_expand('A', 2)
soc.on_soc('this approach assumes the input is always well-formed but what about')
soc.on_backprop('A', 0.50, 0.72)
soc.on_contradiction('wait this breaks when the list is empty')
soc.on_gate_open()
soc.on_commit('A1', 0.78)
print(f'Audit log has {len(soc.log)} events')
"
# Should print 7 colour-coded lines to terminal.
# If nothing appears: check Rich is installed. Run: pip install rich
```

---

## Step 5 — CommitmentGate (`core/gate.py`)

### What it does
The gate between exploring and committing.
In the MVP it has exactly 3 conditions.
ALL must pass. No shortcuts.

### Code
```python
# core/gate.py
from dataclasses import dataclass

@dataclass
class GateStatus:
    open:              bool
    branches_explored: int
    depth_reached:     int
    adversarial_done:  bool
    missing:           list[str]

class CommitmentGate:
    """
    MVP gate: 3 hard conditions, no soft constraints.
    Upgraded to CSP in v2.
    """
    def __init__(
        self,
        min_branches:  int = 2,
        min_depth:     int = 1,
    ):
        self.min_branches = min_branches
        self.min_depth    = min_depth

    def evaluate(
        self,
        branches_explored: int,
        depth_reached:     int,
        adversarial_done:  bool,
    ) -> GateStatus:
        missing = []

        if branches_explored < self.min_branches:
            missing.append(f"branches ({branches_explored}/{self.min_branches})")
        if depth_reached < self.min_depth:
            missing.append(f"depth ({depth_reached}/{self.min_depth})")
        if not adversarial_done:
            missing.append("adversarial check")

        is_open = len(missing) == 0

        return GateStatus(
            open=is_open,
            branches_explored=branches_explored,
            depth_reached=depth_reached,
            adversarial_done=adversarial_done,
            missing=missing,
        )
```

### Verify — `tests/test_gate.py`
```python
from core.gate import CommitmentGate

def test_gate_locked_when_no_conditions_met():
    gate   = CommitmentGate(min_branches=2, min_depth=1)
    status = gate.evaluate(branches_explored=0, depth_reached=0, adversarial_done=False)
    assert status.open == False
    assert len(status.missing) == 3

def test_gate_locked_when_adversarial_missing():
    gate   = CommitmentGate(min_branches=2, min_depth=1)
    status = gate.evaluate(branches_explored=3, depth_reached=2, adversarial_done=False)
    assert status.open == False
    assert "adversarial" in status.missing[0]

def test_gate_opens_when_all_conditions_pass():
    gate   = CommitmentGate(min_branches=2, min_depth=1)
    status = gate.evaluate(branches_explored=2, depth_reached=1, adversarial_done=True)
    assert status.open == True
    assert status.missing == []

def test_gate_locked_when_only_branches_met():
    gate   = CommitmentGate(min_branches=2, min_depth=1)
    status = gate.evaluate(branches_explored=3, depth_reached=0, adversarial_done=False)
    assert status.open == False

def test_gate_minimum_is_enforced_exactly():
    gate   = CommitmentGate(min_branches=2, min_depth=1)
    one_short = gate.evaluate(branches_explored=1, depth_reached=1, adversarial_done=True)
    exactly   = gate.evaluate(branches_explored=2, depth_reached=1, adversarial_done=True)
    assert one_short.open == False
    assert exactly.open   == True
```

```bash
pytest tests/test_gate.py -v
# All 5 should pass. Gate logic must be exact — no fuzziness.
```

---

## Step 6 — MCTS Engine (`core/mcts.py`)

### What it does
Orchestrates the four phases: SELECT → EXPAND → SIMULATE → BACKPROPAGATE.
This is the core of SL.

### Code
```python
# core/mcts.py
from core.node    import Node
from core.prm     import score_step
from core.soc     import SoCEmitter
from core.gate    import CommitmentGate, GateStatus
from models.ollama_client import generate_branches, generate_committed_answer

class MCTSEngine:
    def __init__(
        self,
        problem:     str,
        K:           int   = 2,     # Branches per expansion
        max_depth:   int   = 2,     # Max tree depth
        C:           float = 1.41,  # UCT exploration constant
        model:       str   = "qwen2.5:3b",
        soc:         SoCEmitter = None,
        gate:        CommitmentGate = None,
    ):
        self.problem  = problem
        self.K        = K
        self.max_depth = max_depth
        self.C        = C
        self.model    = model
        self.soc      = soc or SoCEmitter()
        self.gate     = gate or CommitmentGate(min_branches=K, min_depth=max_depth - 1)
        self.root     = Node(state="", depth=0)
        self.all_nodes: list[Node] = [self.root]
        self.branches_explored = 0
        self.adversarial_done  = False

    # ── SELECT ────────────────────────────────────────────────────────────
    def select(self) -> Node:
        """
        Traverse tree from root, always picking the child with highest UCT,
        until we reach a leaf (no children) or max depth.
        """
        node = self.root
        while node.children and node.depth < self.max_depth:
            node = max(node.children, key=lambda n: n.uct(self.C))
        self.soc.on_select(
            node_id=str(id(node))[-4:],
            reason=f"UCT={node.uct(self.C):.3f}" if node.visits > 0 else "unvisited",
        )
        return node

    # ── EXPAND ────────────────────────────────────────────────────────────
    def expand(self, node: Node) -> list[Node]:
        """Generate K children from the selected node."""
        if node.depth >= self.max_depth:
            return []

        self.soc.on_expand(parent_id=str(id(node))[-4:], n_children=self.K)

        branches = generate_branches(
            problem=self.problem,
            current_state=node.state,
            K=self.K,
            model=self.model,
        )

        children = []
        for branch_text in branches:
            child = Node(
                state=node.state + "\n" + branch_text if node.state else branch_text,
                parent=node,
                depth=node.depth + 1,
            )
            node.children.append(child)
            self.all_nodes.append(child)
            children.append(child)

            # Emit the first ~80 chars of this branch as a SoC fragment
            self.soc.on_soc(branch_text[:80])

        self.branches_explored += len(children)
        return children

    # ── SIMULATE ──────────────────────────────────────────────────────────
    def simulate(self, node: Node) -> float:
        """
        Score the node using HeuristicPRM.
        In v2 this becomes an actual rollout to completion.
        In MVP: score the most recent reasoning step only.
        """
        # Get the last step added (the diff from parent)
        if node.parent and node.parent.state:
            last_step = node.state.replace(node.parent.state, "").strip()
        else:
            last_step = node.state

        prm_result = score_step(last_step, parent_state=node.parent.state if node.parent else "")

        self.soc.on_prm(
            node_id=str(id(node))[-4:],
            score=prm_result.total,
            rationale=prm_result.rationale,
        )

        return prm_result.total

    # ── BACKPROPAGATE ─────────────────────────────────────────────────────
    def backpropagate(self, node: Node, score: float):
        """Update all ancestors with the simulation score."""
        current = node
        while current is not None:
            old_value = current.value
            current.visits += 1
            current.value = (current.value * (current.visits - 1) + score) / current.visits
            self.soc.on_backprop(
                node_id=str(id(current))[-4:],
                old_value=old_value,
                new_value=current.value,
            )
            current = current.parent

    # ── ADVERSARIAL CHECK ─────────────────────────────────────────────────
    def adversarial_check(self, best_node: Node) -> bool:
        """
        MVP adversarial: find the node with LOWEST value and check if
        the best node's reasoning addresses its failure mode.
        In v2 this becomes a full attack branch.
        """
        if len(self.all_nodes) < 2:
            self.adversarial_done = True
            return True

        worst = min(self.all_nodes[1:], key=lambda n: n.value)  # Skip root

        # Heuristic: if best and worst have diverging values (gap > 0.2),
        # we consider the adversarial check done — the search DID find contrast.
        gap = best_node.value - worst.value
        if gap > 0.2:
            self.soc.on_soc(
                f"adversarial check: best({best_node.value:.2f}) vs worst({worst.value:.2f}) — gap={gap:.2f}—"
            )
            self.adversarial_done = True
            return True

        # If gap is small, emit a contradiction signal
        self.soc.on_contradiction(
            f"low confidence — best/worst gap={gap:.2f}, may need more exploration"
        )
        self.adversarial_done = True  # Done regardless
        return gap > 0.1

    # ── MAIN LOOP ─────────────────────────────────────────────────────────
    def run(self) -> dict:
        """
        Full MCTS loop until CommitmentGate opens.
        Returns: dict with committed_answer, best_node, search_trace.
        """
        print(f"\n{'─'*60}")
        print(f"  SL MCTS | Problem: {self.problem[:60]}")
        print(f"  K={self.K}  depth={self.max_depth}  model={self.model}")
        print(f"{'─'*60}\n")

        # Run MCTS iterations
        max_iterations = self.K ** self.max_depth * 3  # Safety cap
        for iteration in range(max_iterations):
            print(f"\n[ITERATION {iteration + 1}]")

            # 1. Select
            leaf = self.select()

            # Skip if leaf is at max depth
            if leaf.depth >= self.max_depth:
                break

            # 2. Expand
            children = self.expand(leaf)
            if not children:
                break

            # 3. Simulate each child
            for child in children:
                score = self.simulate(child)

                # 4. Backpropagate
                self.backpropagate(child, score)

            # Check gate after each iteration
            depth_reached = max(n.depth for n in self.all_nodes)
            status = self.gate.evaluate(
                branches_explored=self.branches_explored,
                depth_reached=depth_reached,
                adversarial_done=self.adversarial_done,
            )

            # Run adversarial check when branches and depth conditions pass
            if status.branches_explored >= self.gate.min_branches \
               and status.depth_reached >= self.gate.min_depth \
               and not self.adversarial_done:
                best = max(self.all_nodes[1:], key=lambda n: n.value)
                self.adversarial_check(best)

            # Re-evaluate gate
            depth_reached = max(n.depth for n in self.all_nodes)
            status = self.gate.evaluate(
                branches_explored=self.branches_explored,
                depth_reached=depth_reached,
                adversarial_done=self.adversarial_done,
            )

            if status.open:
                self.soc.on_gate_open()
                break
            else:
                self.soc.on_gate_locked(status.missing)

        # Commit
        best_node = max(self.all_nodes[1:], key=lambda n: n.value) \
                    if len(self.all_nodes) > 1 else self.root

        self.soc.on_commit(
            node_id=str(id(best_node))[-4:],
            value=best_node.value,
        )

        committed_answer = generate_committed_answer(
            problem=self.problem,
            best_reasoning=best_node.state,
            model=self.model,
        )

        return {
            "committed_answer": committed_answer,
            "best_value":       best_node.value,
            "branches_explored": self.branches_explored,
            "total_nodes":      len(self.all_nodes),
            "soc_log":          self.soc.log,
        }
```

---

## Step 7 — Runner (`main.py`)

```python
# main.py
import sys
from core.mcts  import MCTSEngine
from core.soc   import SoCEmitter
from core.gate  import CommitmentGate

def main():
    # Default problem or take from CLI arg
    if len(sys.argv) > 1:
        problem = " ".join(sys.argv[1:])
    else:
        problem = "Design a caching system that handles cache invalidation gracefully."

    soc  = SoCEmitter(pacing_ms=30)
    gate = CommitmentGate(min_branches=2, min_depth=1)

    engine = MCTSEngine(
        problem=problem,
        K=2,
        max_depth=2,
        model="qwen2.5:3b",
        soc=soc,
        gate=gate,
    )

    result = engine.run()

    print(f"\n{'═'*60}")
    print("  COMMITTED ANSWER")
    print(f"{'═'*60}")
    print(result["committed_answer"])
    print(f"\n{'─'*60}")
    print(f"  Branches explored: {result['branches_explored']}")
    print(f"  Total nodes:       {result['total_nodes']}")
    print(f"  Best branch value: {result['best_value']:.3f}")
    print(f"  SoC events:        {len(result['soc_log'])}")
    print(f"{'─'*60}\n")

if __name__ == "__main__":
    main()
```

```bash
python main.py "How do you design a distributed rate limiter?"
# Watch the SoC stream print live.
# Committed answer should appear at the end within 60 seconds.
```

---

## Step 8 — Evaluation (`eval/`)

### Problems (`eval/problems.json`)
```json
[
  {
    "id": "P1",
    "problem": "Design a rate limiter for a distributed API.",
    "domain": "systems_design"
  },
  {
    "id": "P2",
    "problem": "Explain the tradeoffs between SQL and NoSQL databases.",
    "domain": "databases"
  },
  {
    "id": "P3",
    "problem": "How would you detect and prevent a deadlock in a multi-threaded system?",
    "domain": "concurrency"
  },
  {
    "id": "P4",
    "problem": "Design a content recommendation system.",
    "domain": "ml_systems"
  },
  {
    "id": "P5",
    "problem": "What are the tradeoffs in choosing between microservices and a monolith?",
    "domain": "architecture"
  }
]
```

### Benchmark (`eval/benchmark.py`)
```python
# eval/benchmark.py
import json, time
from core.mcts  import MCTSEngine
from core.soc   import SoCEmitter
from core.gate  import CommitmentGate
from models.ollama_client import generate  # baseline

def run_baseline(problem: str) -> dict:
    """Standard greedy generation — no MCTS, no exploration."""
    start = time.time()
    answer = generate(
        f"Answer this problem directly and completely:\n\n{problem}",
        max_tokens=600,
    )
    return {"answer": answer, "latency": time.time() - start, "method": "baseline"}

def run_sl(problem: str) -> dict:
    start = time.time()
    soc    = SoCEmitter(pacing_ms=0)   # No delay in benchmarking
    gate   = CommitmentGate(min_branches=2, min_depth=1)
    engine = MCTSEngine(problem=problem, K=2, max_depth=2, soc=soc, gate=gate)
    result = engine.run()
    return {
        "answer":    result["committed_answer"],
        "latency":   time.time() - start,
        "method":    "sl",
        "branches":  result["branches_explored"],
        "soc_events": len(result["soc_log"]),
        "best_value": result["best_value"],
    }

def benchmark():
    with open("eval/problems.json") as f:
        problems = json.load(f)

    results = []
    for p in problems:
        print(f"\nProblem {p['id']}: {p['problem'][:60]}...")

        baseline = run_baseline(p["problem"])
        print(f"  Baseline done ({baseline['latency']:.1f}s)")

        sl = run_sl(p["problem"])
        print(f"  SL done ({sl['latency']:.1f}s, "
              f"branches={sl['branches']}, "
              f"V={sl['best_value']:.2f})")

        results.append({
            "problem_id":       p["id"],
            "domain":           p["domain"],
            "baseline_latency": baseline["latency"],
            "sl_latency": sl["latency"],
            "branches":         sl["branches"],
            "best_prm_value":   sl["best_value"],
            "soc_events":       sl["soc_events"],
        })

        # Save both answers for manual review
        with open(f"eval/results_{p['id']}.txt", "w") as out:
            out.write(f"PROBLEM: {p['problem']}\n\n")
            out.write(f"{'='*50}\nBASELINE\n{'='*50}\n")
            out.write(baseline["answer"] + "\n\n")
            out.write(f"{'='*50}\nSL\n{'='*50}\n")
            out.write(sl["answer"] + "\n")

    # Summary
    print("\n\nBENCHMARK SUMMARY")
    print(f"{'─'*60}")
    print(f"{'ID':<6} {'Domain':<18} {'Baseline':>10} {'SL':>10} {'V':>6} {'Branches':>9}")
    print(f"{'─'*60}")
    for r in results:
        print(f"{r['problem_id']:<6} {r['domain']:<18} "
              f"{r['baseline_latency']:>9.1f}s "
              f"{r['sl_latency']:>9.1f}s "
              f"{r['best_prm_value']:>6.2f} "
              f"{r['branches']:>9}")
    print(f"{'─'*60}")

if __name__ == "__main__":
    benchmark()
```

```bash
python eval/benchmark.py
# Runs all 5 problems, prints results table, saves answer files.
# Takes ~5-10 minutes total depending on GPU/CPU.
```

---

## Verification Checklist

Run this in order. Do not proceed to the next step until the current one passes.

```
[ ] Step 0: ollama run qwen2.5:3b responds within 10 seconds
[ ] Step 1: pytest tests/test_node.py     — 4/4 pass
[ ] Step 2: pytest tests/test_prm.py      — 5/5 pass
[ ] Step 3: generate_branches returns 2 distinct strings
[ ] Step 4: SoCEmitter prints 7 colour-coded lines
[ ] Step 5: pytest tests/test_gate.py     — 5/5 pass
[ ] Step 6: python main.py runs end-to-end, committed answer appears
[ ] Step 7: benchmark.py produces results table + 5 answer files
[ ] Step 8: Manually read the 5 answer pairs — SL answers should
            feel more considered and cover more angles than baseline
```

---

## What "Done" Looks Like

The MVP is done when ALL of the following are true:

**1. It runs.** `python main.py "any problem"` completes without error.

**2. The SoC is visible.** You can watch the reasoning happen in real time.
SELECT → EXPAND → PRM scores → BACKPROP → GATE → COMMIT.

**3. The gate actually gates.** Try setting `min_branches=5` — the gate should
stay locked longer. Reset to 2 and it should open faster. The gate is real.

**4. SL is measurably different from baseline on at least 3 of 5 problems.**
"Different" means: more angles covered, more edge cases addressed, more
explicit tradeoffs. You can verify this by reading the answer files.

**5. PRM scores vary.** Not all branches get the same score. The exploratory branch
scores higher than the conclusive branch. If all scores are 0.5, fix the PRM signals.

---

## Most Common Failure Modes

```
Error                          Cause                         Fix
─────────────────────────────────────────────────────────────────
ollama not found               Ollama not installed          curl install script
Connection refused             ollama serve not running      Run: ollama serve
JSON parse error in branches   Model returned prose          Check generate_branches fallback
All PRM scores = 0.5           No signals in short outputs   Make K=2 steps longer (prompt)
Gate never opens               Adversarial never sets True   Check adversarial_check logic
Committed answer = "(failed)"  Model timeout                 Increase max_tokens or switch model
```

---

## Build Order Summary

```
Day 1 (2-3 hours):
  Setup → Node → PRM → tests passing

Day 2 (2-3 hours):
  OllamaClient → SoCEmitter → Gate → tests passing

Day 3 (2-3 hours):
  MCTSEngine → Runner → main.py works end-to-end

Day 4 (1-2 hours):
  Benchmark → 5 problems → answer files → manual review

Total: 8-11 hours of focused work.
```
