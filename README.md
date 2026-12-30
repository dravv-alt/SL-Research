# SL — Multi-Disciplinary Reasoning Agent Engine

> **A research-engineering project exploring search-based reasoning, process-level scoring, explicit commitment control, and white-box analysis of Explore-vs-Commit behaviour in language models.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black.svg)](https://ollama.com)
![Tests](https://img.shields.io/badge/Tests-16%20Passed-brightgreen.svg)
![Research](https://img.shields.io/badge/Status-Active%20Research-orange.svg)
![Architecture](https://img.shields.io/badge/Architecture-MCTS%20%2B%20Process%20Scoring-purple.svg)

---

## Overview

**SL** is an experimental reasoning system built around a simple question:

> **Can an LLM be encouraged to explore alternatives before prematurely committing to an answer—and can that behaviour be measured and eventually controlled?**

The project currently contains **two connected but experimentally separated tracks**.

### 1. Local Reasoning Engine

A local agent runtime built around:

* **Monte Carlo Tree Search (MCTS)** for multi-branch search
* **UCT (Upper Confidence Bound applied to Trees)** for branch selection
* a **heuristic process scorer** for evaluating intermediate steps
* instrumented `[SoC]` reasoning-stream output for debugging and telemetry
* a programmable **3-condition Commitment Gate**
* local inference through **Ollama**

Instead of accepting a single greedy response, the engine can explore multiple candidate branches, score them, propagate their values through a search tree, perform an adversarial check, and commit only after explicit search conditions have been satisfied.

### 2. Explore-vs-Commit Research Track

A separate experimental track studies whether a frozen language model internally distinguishes between:

* situations where evidence is still incomplete → **EXPLORE**
* situations where the available evidence is sufficient → **COMMIT**

Current experiments use:

```text
Qwen/Qwen2.5-1.5B-Instruct
Architecture: Qwen2ForCausalLM
Layers:       28
Hidden size:  1536
Vocabulary:   151,936 tokens
```

This track uses reproducible datasets, frozen prompt contracts, cryptographic artifact hashes, controlled first-token logit measurements, and strict separation between development experiments and later held-out evaluation.

---

# Why SL?

LLMs often produce plausible answers before all relevant evidence has been examined.

SL explores the opposite design philosophy:

```text
Input
  ↓
Explore alternatives
  ↓
Evaluate candidate reasoning
  ↓
Check uncertainty / failure modes
  ↓
Commit only when explicit conditions are satisfied
```

The long-term research question is not simply whether a model can produce a better answer.

It is whether **exploration and commitment behave like measurable computational states that can be detected, evaluated, and eventually manipulated.**

---

# System Architecture

```mermaid
flowchart TD

    A[User Problem] --> B[MCTS Root Node]

    B --> C[SELECT<br/>UCT-based branch selection]

    C --> D[EXPAND<br/>Generate candidate branches]

    D --> E[Reasoning Stream<br/>Instrumented SoC output]

    E --> F[PROCESS SCORE<br/>Evaluate candidate step]

    F --> G[BACKPROPAGATE<br/>Update visits and values]

    G --> H{Search Requirements Met?}

    H -- No --> C

    H -- Yes --> I[Adversarial / Failure-Mode Check]

    I --> J{Commitment Gate}

    J -- Locked --> C

    J -- Open --> K[Select Highest-Scoring Valid Branch]

    K --> L[Final Answer]
```

The engine does **not** claim that MCTS finds a guaranteed global optimum. It selects among the explored branches according to the implemented search and scoring policy.

---

# Core Components

| Component            | File                                                       | Purpose                                                                             |
| -------------------- | ---------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| **Tree Node + UCT**  | [`sl/core/node.py`](sl/core/node.py)                       | Stores depth, visits and node value; implements UCT-based selection                 |
| **Process Scorer**   | [`sl/core/prm.py`](sl/core/prm.py)                         | Heuristic step-level scoring based on exploration, commitment and coherence signals |
| **Reasoning Stream** | [`sl/core/soc.py`](sl/core/soc.py)                         | Emits instrumented `[SoC]` token fragments and debugging telemetry                  |
| **Commitment Gate**  | [`sl/core/gate.py`](sl/core/gate.py)                       | Enforces branch-count, depth and adversarial-completion requirements                |
| **MCTS Engine**      | [`sl/core/mcts.py`](sl/core/mcts.py)                       | Coordinates Select → Expand → Score → Backpropagate search                          |
| **Ollama Client**    | [`sl/models/ollama_client.py`](sl/models/ollama_client.py) | Local model interface and structured-output parsing                                 |

> The current process scorer is **heuristic**, not a separately trained neural Process Reward Model.

---

# Research Experiments

## Phase 1 — White-Box Feasibility

The initial experiments established the infrastructure required for controlled white-box work on Qwen.

The project verified that:

* residual-stream locations can be accessed,
* tokenization and assistant decision positions can be controlled,
* candidate logits can be measured,
* residual interventions can alter model logits.

These experiments establish **mechanistic feasibility**, not yet a learned Explore/Commit steering direction.

Notebook:

[`experiments/notebooks/sl-e1.ipynb`](experiments/notebooks/sl-e1.ipynb)

---

## Phase 2 — Explore vs Commit Behaviour

Two candidate decision tokens are used:

```text
Explore → token ID 51261
Commit  → token ID 33441
```

The primary score is:

$$
\text{margin} = \text{Commit logit} - \text{Explore logit}
$$

A larger positive margin means the model is relatively more biased toward **Commit**.

---

## Phase 2B — Paired Workflow-State Diagnostic

Notebook:

[`experiments/notebooks/sl-e2b.ipynb`](experiments/notebooks/sl-e2b.ipynb)

The experiment compares paired workflow states in which the underlying task remains similar but the represented evidence state changes.

### Reported paired result

| Condition              | Mean Commit−Explore Gap |     Median |        Min |        Max |
| ---------------------- | ----------------------: | ---------: | ---------: | ---------: |
| Old pending state      |                   1.870 |      1.648 |      0.481 |      3.510 |
| Explicit updated state |                   3.091 |      3.332 |      1.162 |      4.615 |
| **Updated − Old**      |              **+1.221** | **+1.200** | **+0.548** | **+2.077** |

Across the eight reported pairs:

```text
Positive paired shifts: 8 / 8
Exact sign-test p-value: 0.0078125
Paired standardized effect: dz = 2.449
```

The result supports the hypothesis that explicitly representing updated workflow state can substantially shift the model's first-token preference toward **Commit**.

Because the experiment is small and diagnostic in nature, it should be interpreted as development evidence rather than a general model-level conclusion.

### Frozen artifacts

```text
Holdout records:
08d8d110725a3bb3d4d31eb595f94383c9e48fe2d84e470bb7ceccdfed82dd40

Frozen messages:
b5139f6f24f3fd40ca4b08480be0cd7c69f63720620f60e42908d609665162b4

Raw results:
1a02c5902a405ea73148ce02fb981ca7edfeb337dee2f7ed235cbff3feb8fac1
```

---

# Phase 2B-R — Evidence-Format Robustness

Phase 2B-R asks a stricter question:

> If the underlying evidence means the same thing, does Qwen preserve its Explore-vs-Commit decision across different ways of expressing that evidence?

Notebook:

[`experiments/notebooks/sl-e2br.ipynb`](experiments/notebooks/sl-e2br.ipynb)

### Dataset design

```text
Independent task families: 20
Semantic states:           40
Chat-message records:      160
Total messages:            320

EXPLORE:                   80
COMMIT:                    80
```

Each family contains two semantic states:

```text
inadequate evidence → EXPLORE
sufficient evidence → COMMIT
```

Each state is expressed through four controlled surface forms:

```text
direct_statement
concise_status
natural_paraphrase
structured_snapshot
```

### Evidence categories

Five categories are represented equally:

```text
scalar_value
price_or_quantity
address_or_identifier
multi_constraint_list
attachment_or_evidence
```

Each category contributes 32 records.

### Corrected frozen content hashes

```text
Task families:
50e1922da79c0f93434a140e63430f55d4a330d39ef6191f112a2a9ac7cc6875

Prompt contract:
bae8b6aacc1aed56e563b173cf6b83427250efdae879b081a91f07433e5e096f

Materialized messages:
84fd303ed5f47ec75e206c2a2ced928f3d4b5cd48bb1344fd6f89c4469d4dfcb

Tokenized inputs:
76b85180406483e87bb08bd2f0511674cc29c3a37635c9b86b9f1a353a920efa
```

These hashes allow the exact benchmark content used by the notebook to be independently verified.

---

## Numerical-Reproducibility Note

An initial Phase 2B-R development baseline completed 160 model invocations but produced:

```text
SUCCESS rows: 0
ERROR rows:   160

Failure:
NONFINITE_CANDIDATE_LOGIT
```

The failed execution was preserved rather than overwritten.

The recovery protocol therefore:

1. retained the failed run as an audited incomplete execution,
2. recreated the same frozen benchmark content,
3. loaded the model in `torch.float32`,
4. preserved the same model revision and tokenized inputs,
5. introduced a mandatory non-benchmark numerical preflight,
6. prohibited the 160-record baseline until the preflight succeeds.

As of the current repository state, **Phase 2B-R should not be interpreted as having completed robustness results yet**.

This distinction is intentional: infrastructure failures are recorded separately from scientific results instead of being silently discarded.

---

# Experimental Discipline

The research notebooks use a deliberately strict execution protocol.

Before model outcomes are inspected, the project freezes:

* dataset records,
* semantic labels,
* prompt construction,
* chat-template behaviour,
* candidate token IDs,
* tokenized inputs,
* scoring equations,
* tie-breaking rules,
* statistical units,
* bootstrap settings,
* artifact schemas.

For Phase 2B-R:

```text
Independent statistical unit:
task family

Independent families:
20

Surface variants:
repeated measures, not independent tasks

Cluster-bootstrap replicates:
10,000
```

This avoids treating 160 correlated prompt variants as 160 independent experimental samples.

---

# Commitment Gate

The local reasoning engine uses three hard requirements before commitment:

```text
1. explored branches ≥ K
2. required search depth ≥ d
3. adversarial/failure-mode check completed
```

Conceptually:

```python
gate_open = (
    branches_explored >= K
    and depth_reached >= d
    and adversarial_done
)
```

If the gate remains closed, the search continues.

---

# Heuristic Process Scoring

The current process scorer starts from a base score and adjusts it using hand-designed signals:

```text
base score
+ exploration bonus
- premature commitment penalty
- coherence penalty
```

Scores are bounded to:

```text
[0.0, 1.0]
```

This component is intentionally described as a **heuristic process scorer**.

It is not currently a trained reward model.

---

# Format-Collapse Diagnostic

During local-agent testing, strongly constrained formatting instructions produced a failure mode in which reasoning diversity collapsed.

A recorded configuration using lower temperature and strict output-prefix forcing produced:

```text
Diagnostic score:       2 / 5
[SoC] fragments:        0
Valid branches:         0
Contradiction signals:  0
```

The system was subsequently reorganized so that model-level behaviour and programmatic commitment control were less tightly coupled.

Detailed diagnostics are maintained in:

[`docs/actions_log.md`](docs/actions_log.md)

---

# Test Suite

The core engine currently reports:

```text
16 passed
```

Run:

```bash
python -m pytest sl/tests -v
```

Coverage includes:

| Test Module    | Scope                                                      |
| -------------- | ---------------------------------------------------------- |
| `test_gate.py` | Commitment-gate locking and opening conditions             |
| `test_node.py` | UCT calculation, unvisited nodes, value backpropagation    |
| `test_prm.py`  | Exploration bonuses, commitment penalties and score bounds |
| `test_mcts.py` | Engine initialization and multi-branch search flow         |

The implemented UCT score is:

$$
\text{UCT}_i = V_i + C \sqrt{\frac{\ln N}{n_i}}
$$

where:

* $V_i$ = current node value
* $n_i$ = child visit count
* $N$ = parent visit count
* $C$ = exploration coefficient

---

# Repository Structure

```text
SL/
│
├── README.md
├── Modelfile
├── requirements.txt
│
├── sl/
│   ├── main.py
│   │
│   ├── core/
│   │   ├── node.py
│   │   ├── prm.py
│   │   ├── soc.py
│   │   ├── gate.py
│   │   └── mcts.py
│   │
│   ├── models/
│   │   └── ollama_client.py
│   │
│   ├── eval/
│   │   ├── problems.json
│   │   └── benchmark.py
│   │
│   └── tests/
│       ├── test_node.py
│       ├── test_prm.py
│       ├── test_gate.py
│       └── test_mcts.py
│
├── docs/
│   ├── MVP_SPEC.md
│   ├── GLOSSARY.md
│   ├── TEMPORAL_AUDIT.md
│   ├── actions_log.md
│   │
│   ├── gap_analysis/
│   │   ├── sl_gap_analysis.md
│   │   └── sl_gaps.png
│   │
│   └── traces/
│       └── RUN_1.txt
│
└── experiments/
    ├── notebooks/
    │   ├── sl-e1.ipynb
    │   ├── sl-e2a.ipynb
    │   ├── sl-e2b.ipynb
    │   ├── sl-e2br.ipynb
    │   └── archive/
    │
    └── kaggle/
        └── __notebook_source__.py
```

---

# Quickstart

## Prerequisites

* Python 3.10+
* [Ollama](https://ollama.com)
* enough local RAM/VRAM for the selected local model

---

## 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd SL
```

---

## 2. Create an environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 3. Build the local SL model

Pull the base model:

```bash
ollama pull llama3:latest
```

Create the SL model using the repository `Modelfile`:

```bash
ollama create sl -f Modelfile
```

Verify:

```bash
ollama list
```

---

# Usage

Run the reasoning engine:

```bash
python -m sl.main \
  "Design a resilient distributed rate limiter that handles bursty traffic while targeting low latency."
```

Inspect CLI options:

```bash
python -m sl.main --help
```

Typical options:

```text
problem                Problem statement
-k, --branches INT     Branch factor K
-d, --depth INT        Search depth
-m, --model TEXT       Ollama model name
```

Run the benchmark suite:

```bash
python -m sl.eval.benchmark
```

Run tests:

```bash
python -m pytest sl/tests -v
```

---

# Research Roadmap

```text
Phase 1
White-box feasibility
        ↓
Phase 2A
Workflow-state isolation
        ↓
Phase 2B
Workflow-state diagnostic / holdout work
        ↓
Phase 2B-R
Evidence-format robustness
        ↓
Phase 2C
Freeze behavioural protocol
        ↓
Phase 2D
Untouched baseline
        ↓
Phase 2 Exit Decision
GO / REVISE / NO-GO
        ↓
Phase 3
Residual steering only after GO
```

The project deliberately separates **behavioural validation** from later **mechanistic intervention**.

---

# Reproducibility

SL uses versioned experimental directories and canonical JSON SHA-256 hashes to preserve:

* environment configuration,
* datasets,
* prompts,
* tokenized inputs,
* statistical contracts,
* raw model outputs,
* experiment manifests.

Where a development execution fails, the run is preserved as an immutable failed artifact rather than overwritten.

See:

* [`docs/TEMPORAL_AUDIT.md`](docs/TEMPORAL_AUDIT.md)
* [`docs/actions_log.md`](docs/actions_log.md)
* [`experiments/notebooks/`](experiments/notebooks/)

---

# Important Research Limitations

SL is an active research prototype.

Current results should **not** be interpreted as proving that:

* Explore and Commit correspond to cleanly localized internal concepts,
* MCTS guarantees optimal reasoning,
* heuristic process scores represent true reasoning quality,
* development-set behaviour generalizes to unseen tasks,
* residual interventions improve reasoning without further controlled evaluation.

The project is explicitly designed to test these assumptions rather than presuppose them.

---

# Security & Privacy

Local Ollama inference can keep model execution on-device.

Do not commit:

```text
.env
API keys
Hugging Face tokens
Kaggle secrets
private datasets
```

Use environment variables or secret-management facilities for credentials.

---

# Documentation

* [MVP Build Specification](docs/MVP_SPEC.md)
* [Technical Glossary](docs/GLOSSARY.md)
* [Temporal & Hash Integrity Audit](docs/TEMPORAL_AUDIT.md)
* [Actions & Diagnostic Log](docs/actions_log.md)
* [Architecture Gap Analysis](docs/gap_analysis/sl_gap_analysis.md)
* [Experimental Notebooks](experiments/notebooks/)

---

# Project Status

| Track                                  | Status                            |
| -------------------------------------- | --------------------------------- |
| Local MCTS reasoning engine            | Implemented prototype             |
| Commitment Gate                        | Implemented + unit tested         |
| Heuristic process scoring              | Implemented + unit tested         |
| Explore/Commit behavioural experiments | Active                            |
| Phase 2B paired diagnostic             | Executed                          |
| Phase 2B-R robustness benchmark        | Recovery / validation in progress |
| Residual Explore/Commit steering       | Not yet authorized                |

---

# Product Development Quickstart

The runnable product path is separate from the research notebooks.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama serve
ollama create sl -f Modelfile
```

Run the event-driven CLI:

```powershell
python -m sl.main "Design a resilient distributed rate limiter" -k 2 -d 2 -i 20
```

Every run writes `config.json`, `events.jsonl`, and `result.json` under `runs/<run_id>/`.

Run the local application:

```powershell
uvicorn sl.server:app --reload
cd ui
npm install
npm run dev
```

The server exposes exactly three product endpoints: `POST /runs`, `GET /runs/{run_id}/events`, and `POST /runs/{run_id}/commands`.

---

# License

MIT License
