# SL — Audit & Implementation Timeline

> [!CAUTION]
> **HARDCORE RULE: THIS DOCUMENT IS APPEND-ONLY.**
> Do NOT modify, delete, or rewrite historical entries in the Timeline Log. New updates, changes, features, and experiment logs MUST be appended (added to the top of the Timeline Log section) to preserve a strict chronological history of the project's evolution. 

This document serves as a chronological log of changes, features implemented, and experiments run within the **SL** codebase. It also tracks the current status of the project and outlines actionable next steps.

---

## 📌 What Can Be Done Right Now? (Actionable Next Steps)

Based on the current project status and research roadmap, here are the immediate tasks that can be worked on:

### 1. Phase 2B-R (Evidence-Format Robustness) Recovery & Validation
- **Current State:** The initial 160-record baseline failed due to `NONFINITE_CANDIDATE_LOGIT` and is currently in a recovery/validation state. 
- **Actionable Task:** Implement and pass the mandatory non-benchmark numerical preflight (using `torch.float32`) to safely rerun the 160-record baseline.

### 2. Phase 2C (Freeze Behavioural Protocol)
- **Current State:** Awaiting completion of Phase 2B-R.
- **Actionable Task:** Once Phase 2B-R produces robust results, freeze the behavioural protocol before moving to the untouched baseline (Phase 2D).

### 3. Local MCTS Engine Enhancements
- **Current State:** The heuristic process scorer (`sl/core/prm.py`) and Commitment Gate (`sl/core/gate.py`) are implemented and tested.
- **Actionable Task:** Expand the test suite for edge cases in UCT branch selection, or refine the heuristic process scoring rules based on telemetry from the reasoning stream (`[SoC]`).

### 4. Residual Explore/Commit Steering (Phase 3 Prep)
- **Current State:** Not yet authorized.
- **Actionable Task:** Prepare the theoretical framework and scripts for residual interventions once the Phase 2 GO/NO-GO decision is made.

---

## 📅 Timeline Log

### [2026-10-09] - Product Application Backend and Live UI
- **Scope:** Development track only; research notebooks and experimental work were not changed.
- **Implemented:** Backend protocol with Ollama and fake adapters; model-backed JSON judge; locked composite rubric; structured adversarial attack; expanded node schema; typed monotonic event bus; crash-safe JSONL run storage; iteration-boundary command queue; production engine; event-subscriber CLI; three-endpoint FastAPI server with SSE; and a Vite React UI consuming real events.
- **Product controls:** Boost, prune, inject, pause, resume, stop, and extend-budget commands are accepted through the single-writer queue. Steering remains excluded because it depends on the deferred white-box backend.
- **Outputs:** Each run produces `config.json`, `events.jsonl`, and `result.json`; locked runs remain explicitly incomplete and never generate a committed answer.
- **Verification:** Python compile check and fake-backend product smoke test passed. Full dependency-backed pytest/server verification remains pending because package installation did not complete in the execution environment.
- **Status:** ✅ APPLICATION PATH IMPLEMENTED; dependency installation and end-to-end local launch verification remain.

### [2026-10-09] - Commitment Integrity Sprint
- **Files Changed:** `sl/core/gate.py`, `sl/core/mcts.py`, `sl/core/soc.py`, `sl/main.py`, `sl/tests/test_gate.py`, `sl/tests/test_mcts.py`
- **What Changed:**
  - Added explicit adversarial outcomes: `NOT_RUN`, `PASSED`, `INCONCLUSIVE`, and `FAILED`.
  - Changed the Commitment Gate so only a passed adversarial check satisfies the adversarial condition; retained compatibility with the previous Boolean gate argument.
  - Prevented final-answer generation unless the Commitment Gate is open. Locked runs now return `status="incomplete"`, `committed_answer=None`, the best uncommitted reasoning trajectory, and the missing gate conditions.
  - Changed MCTS selection to choose only from expandable frontier nodes, preventing exhausted maximum-depth branches from consuming the remaining iteration budget.
  - Updated the CLI to report locked/incomplete runs without presenting draft reasoning as a committed answer.
  - Added regression tests for locked-run final-generation suppression, explicit adversarial pass/inconclusive outcomes, gate rejection of inconclusive checks, and expandable-frontier selection.
- **Verification:** Python compilation passed; targeted runtime checks for locked commitment, successful commitment, and frontier selection passed. Full pytest execution was unavailable because dependency installation in the isolated virtual environment did not complete.
- **Status:** ✅ IMPLEMENTED; full suite rerun remains required when project dependencies are available.

### [2026-08-19] - Task 2: Tree Bookkeeping Audit & Deduplication of Backprop
- **Files Changed:** `sl/core/node.py`, `sl/core/mcts.py`, `sl/tests/test_node.py`, `sl/tests/test_mcts.py`
- **What Changed:**
  - **Eliminated duplicate backpropagation logic.** `MCTSEngine.backpropagate()` previously reimplemented the same running-average arithmetic as `Node.backprop()`. They could silently diverge. `MCTSEngine.backpropagate()` now delegates entirely to `Node.backprop()` via an `on_update` callback for SoC logging — arithmetic lives in exactly one place.
  - **Added `on_update` callback to `Node.backprop()`.** Signature: `on_update(node, old_value, new_value) -> None`. Called after each node is updated, bottom-up. Backward compatible: no callback = original behaviour.
  - **Added stable `node_id` to `Node`.** Previously node identity in SoC logs used `str(id(node))[-4:]` — a memory address, not stable across runs or after GC. Now every node gets a sequential integer `node_id` from a class-level counter. `Node._reset_id_counter()` exposed for test isolation.
  - **Replaced all `str(id(node))[-4:]` calls in `mcts.py`** with `str(node.node_id)`.
  - Added `Optional` type hints throughout `node.py`.
- **Tests Added (21 new in test_node.py, 1 new in test_mcts.py):**
  - `TestNodeId` (3 tests): unique IDs, sequential IDs, stability after mutation.
  - `TestPointers` (5 tests): root has no parent, child parent pointer, depth at every level, symmetric parent↔child, leaves have no children.
  - `TestBackpropArithmetic` (5 tests): single-leaf propagation, two-leaf running average, **exact 7-node tree propagation with numeric assertions**, zero initial state, sibling isolation.
  - `TestBackpropCallback` (4 tests): callback fires for each ancestor, sees correct old/new values, is optional, fires in bottom-up order.
  - `TestUCTEdgeCases` (3 tests): root without parent, unvisited returns inf, prefers unvisited over visited.
  - `test_mcts_tree_bookkeeping_exact`: full engine run → verifies total_nodes=7, parent pointers, child pointers, depths, all nodes visited ≥1, node_id uniqueness, root.visits == branches_explored.
- **Test Result:** `42 passed` (was 21 before Task 2).
- **Status:** ✅ COMPLETE.

### [2026-08-19] - Task 1: Fix MCTS Search-Loop Semantics (P0)
- **Files Changed:** `sl/core/mcts.py`, `sl/tests/test_mcts.py`, `sl/main.py`
- **What Changed:**
  - Added `max_iterations: int = 20` parameter to `MCTSEngine.__init__`. Iteration budget is now explicit — no longer silently derived from `K ** max_depth`.
  - Added `iterations_run` counter (incremented at the top of each loop body) and `termination_reason` field (one of `"gate_open"`, `"tree_exhausted"`, `"budget_exhausted"`). Both are returned in the `run()` result dict.
  - Added `_has_expandable_nodes()` helper: checks whether any node has `depth < max_depth` and no children. Called at the top of every iteration to detect genuine tree exhaustion before attempting selection.
  - Fixed **critical bug #1**: `if leaf.depth >= self.max_depth: break` → changed to `continue`. Hitting max depth on one branch no longer kills the entire search loop.
  - Fixed **critical bug #2**: `if not children: break` → changed to `continue`. A failed or empty expansion no longer kills the entire search loop.
  - Removed the implicit `max_iterations = (K ** max_depth) * 3` calculation from `run()`.
  - Updated `main.py` CLI to expose `-i / --iterations` argument wired to `max_iterations`. Updated stats printout to show `iterations_run` and `termination_reason`.
- **Tests Added (5 new, 2 updated):**
  - `test_mcts_complete_tree_shape` — K=2, max_depth=2 with gate that never opens produces exactly 7 nodes and terminates with `tree_exhausted`.
  - `test_mcts_budget_exhausted` — `max_iterations=1` stops after exactly 1 iteration with `budget_exhausted`.
  - `test_mcts_gate_opens_before_budget` — permissive gate opens before budget is consumed, reports `gate_open`.
  - `test_mcts_depth_node_does_not_terminate_search` — regression test confirming both depth-1 branches are expanded even when one path hits max depth first.
  - `test_mcts_empty_expansion_does_not_terminate_search` — regression test confirming a failed first expansion is skipped and the engine continues.
  - Updated `test_mcts_engine_initialization` to assert the new `iterations_run`, `max_iterations`, and `termination_reason` fields.
  - Updated `test_mcts_engine_run_flow` to assert `termination_reason == "gate_open"` and `iterations_run >= 1`.
- **Test Result:** `21 passed` (was 16 before Task 1).
- **Status:** ✅ COMPLETE. All acceptance criteria for Task 1 met.

### [2026-08-19] - Repository Hygiene & Public Release Prep
- **Features / Changes Implemented:**
  - **Secret Sanitization:** Removed all active credentials from `.env` and created a safe `.env.example`.
  - **Git Ignore:** Added a robust `.gitignore` to prevent caching artifacts, venvs, and secrets from being tracked.
  - **Path Sanitization:** Cleaned up local filesystem paths from `docs/actions_log.md` and other documentation files.
  - **Documentation Overhaul:** Replaced `README.md` with a comprehensive research-engineering specification detailing MCTS architecture, UCT selection, heuristic PRM scoring, and the Explore-vs-Commit research track.
- **Status:** The repository is now clean, reproducible, and ready for public GitHub commit as an active research prototype. All 16 unit tests pass.

### [2026-08-18] - Phase 2B-R Baseline Execution (Incomplete)
- **Features / Changes Implemented:**
  - Ran initial Phase 2B-R baseline consisting of 160 model invocations.
  - Encountered `NONFINITE_CANDIDATE_LOGIT` failures.
- **Status:** Execution frozen as an audited incomplete artifact. Recovery protocol established requiring `torch.float32` and numerical preflights.

### [Prior to 2026-08-18] - Engine Core & Phase 2B Diagnostics
- **Features / Changes Implemented:**
  - **Local Reasoning Engine:** Implemented `sl/core/mcts.py`, `gate.py`, `prm.py`, and `soc.py`.
  - **Ollama Integration:** Built local inference interface (`sl/models/ollama_client.py`).
  - **Phase 1:** Established white-box feasibility on Qwen (logit measurement, tokenization control).
  - **Phase 2B:** Executed paired workflow-state diagnostic showing explicit updated states shift first-token preference toward COMMIT.
- **Status:** Core engine implemented and tested. Phase 2B results frozen and documented.

---
*Note: Append new entries to the top of the **Timeline Log** as new features are developed or experiments are executed.*
