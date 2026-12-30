from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sl.core.mcts import MCTSEngine
from sl.core.soc import SoCEmitter
from sl.core.gate import AdversarialStatus, CommitmentGate


# ── Shared mock branch data ────────────────────────────────────────────────────

_BRANCH_A = "However, approach A has latency issues under burst load."
_BRANCH_B = "Alternatively, approach B uses ring buffers to stabilize throughput."
_TWO_BRANCHES = [_BRANCH_A, _BRANCH_B]


def _scores(*totals):
    """Fixed PRM results, so gate tests do not depend on the scoring heuristics."""
    return [SimpleNamespace(total=t, rationale="fixed test score") for t in totals]


# ── Existing tests (preserved) ────────────────────────────────────────────────

def test_mcts_engine_initialization():
    engine = MCTSEngine(problem="Test problem", K=2, max_depth=2)
    assert engine.problem == "Test problem"
    assert engine.root.depth == 0
    assert len(engine.all_nodes) == 1
    # New fields introduced in Task 1
    assert engine.iterations_run == 0
    assert engine.max_iterations == 20
    assert engine.termination_reason == "not_started"


@patch("sl.core.mcts.score_step", side_effect=_scores(0.3, 0.9))
@patch("sl.core.mcts.generate_branches")
@patch("sl.core.mcts.generate_committed_answer")
def test_mcts_engine_run_flow(mock_committed, mock_branches, mock_score):
    """Gate opens in the first iteration when conditions are already met."""
    mock_branches.return_value = _TWO_BRANCHES
    mock_committed.return_value = "Committed Architecture: Approach B with Ring Buffers."

    soc = SoCEmitter(pacing_ms=0)
    gate = CommitmentGate(min_branches=2, min_depth=1)
    engine = MCTSEngine(problem="Test rate limiter", K=2, max_depth=2, soc=soc, gate=gate)

    results = engine.run()

    # Original assertions preserved
    assert results["branches_explored"] >= 2
    assert "Approach B" in results["committed_answer"]
    assert results["best_value"] >= 0.0

    # Task 1: new fields must be present and meaningful
    assert results["iterations_run"] >= 1
    assert results["termination_reason"] == "gate_open"

    # A clear best/worst contrast passes the adversarial check and commits
    assert results["status"] == "committed"
    assert results["adversarial_status"] == "passed"
    assert results["gate_status"].open
    mock_committed.assert_called_once()
    assert mock_committed.call_args.kwargs["best_reasoning"] == _BRANCH_B


# ── New Task 1 tests ──────────────────────────────────────────────────────────

@patch("sl.core.mcts.generate_branches")
@patch("sl.core.mcts.generate_committed_answer")
def test_mcts_complete_tree_shape(mock_committed, mock_branches):
    """
    With K=2, max_depth=2 and a gate that never opens, the engine must
    exhaust the entire tree and produce exactly 7 nodes:

        root          (depth 0) = 1
        A, B          (depth 1) = 2
        A1, A2, B1, B2 (depth 2) = 4
        ─────────────────────────────
        total                   = 7
    """
    mock_branches.return_value = ["Step one.", "Step two."]
    mock_committed.return_value = "Final answer."

    soc  = SoCEmitter(pacing_ms=0)
    gate = CommitmentGate(min_branches=1000)   # effectively never opens
    engine = MCTSEngine(
        problem="Tree shape test",
        K=2,
        max_depth=2,
        max_iterations=20,
        soc=soc,
        gate=gate,
    )

    results = engine.run()

    assert results["total_nodes"] == 7, (
        f"Expected 7 nodes (root+2+4) but got {results['total_nodes']}. "
        "The engine likely exited early due to a depth/expansion break."
    )
    assert results["termination_reason"] == "tree_exhausted"
    assert results["branches_explored"] == 6   # A, B, A1, A2, B1, B2


@patch("sl.core.mcts.generate_branches")
@patch("sl.core.mcts.generate_committed_answer")
def test_mcts_budget_exhausted(mock_committed, mock_branches):
    """
    When max_iterations=1 and the gate never opens, the engine must stop
    after exactly 1 iteration and report budget_exhausted.
    """
    mock_branches.return_value = _TWO_BRANCHES
    mock_committed.return_value = "Final."

    soc  = SoCEmitter(pacing_ms=0)
    gate = CommitmentGate(min_branches=1000)
    engine = MCTSEngine(
        problem="Budget test",
        K=2,
        max_depth=2,
        max_iterations=1,
        soc=soc,
        gate=gate,
    )

    results = engine.run()

    assert results["iterations_run"] == 1
    assert results["termination_reason"] == "budget_exhausted"


@patch("sl.core.mcts.score_step", side_effect=_scores(0.3, 0.9))
@patch("sl.core.mcts.generate_branches")
@patch("sl.core.mcts.generate_committed_answer")
def test_mcts_gate_opens_before_budget(mock_committed, mock_branches, mock_score):
    """
    With a permissive gate (min_branches=2), clearly separated branch scores
    and 20 iterations, the gate must open in the first iteration and the engine must report gate_open,
    not budget_exhausted or tree_exhausted.
    """
    mock_branches.return_value = _TWO_BRANCHES
    mock_committed.return_value = "Committed."

    soc  = SoCEmitter(pacing_ms=0)
    gate = CommitmentGate(min_branches=2, min_depth=1)
    engine = MCTSEngine(
        problem="Gate test",
        K=2,
        max_depth=2,
        max_iterations=20,
        soc=soc,
        gate=gate,
    )

    results = engine.run()

    assert results["termination_reason"] == "gate_open"
    # Gate opened early — should not have consumed the full budget
    assert results["iterations_run"] < 20


@patch("sl.core.mcts.generate_branches")
@patch("sl.core.mcts.generate_committed_answer")
def test_mcts_depth_node_does_not_terminate_search(mock_committed, mock_branches):
    """
    Regression test for the original bug: reaching max_depth on one branch
    must NOT terminate the loop.  The engine must continue and expand the
    remaining depth-1 branch.

    Setup: K=2, max_depth=2, gate never opens.
    Expected: both depth-1 branches (A and B) are expanded → 7 total nodes.
    """
    mock_branches.return_value = ["Branch alpha.", "Branch beta."]
    mock_committed.return_value = "Done."

    soc  = SoCEmitter(pacing_ms=0)
    gate = CommitmentGate(min_branches=1000)
    engine = MCTSEngine(
        problem="Depth continuity test",
        K=2,
        max_depth=2,
        max_iterations=20,
        soc=soc,
        gate=gate,
    )

    results = engine.run()

    # If the old bug were present, one branch at depth 2 would have caused
    # the loop to break, leaving B unexpanded → total_nodes would be 5 not 7.
    assert results["total_nodes"] == 7, (
        f"Expected 7 nodes but got {results['total_nodes']}. "
        "A depth-limit break may be stopping the search prematurely."
    )
    assert results["termination_reason"] == "tree_exhausted"


@patch("sl.core.mcts.generate_branches")
@patch("sl.core.mcts.generate_committed_answer")
def test_mcts_empty_expansion_does_not_terminate_search(mock_committed, mock_branches):
    """
    Regression test for the original bug: an empty expansion result must NOT
    terminate the loop.

    Setup:
      - First generate_branches call (root) → [] (generation failure)
      - Second call (root retry) → two valid branches
    The engine must survive the failed first expansion and continue.
    """
    # First call fails, second succeeds on the next iteration's attempt on root
    mock_branches.side_effect = [
        [],           # iter 1: root expansion fails → continue
        _TWO_BRANCHES,  # iter 2: root expansion succeeds
        [],           # iter 3+: subsequent calls empty (A and B can't expand further
        [],           #          because gate opens first or we run out of iterations)
        [],
    ]
    mock_committed.return_value = "Done."

    soc  = SoCEmitter(pacing_ms=0)
    gate = CommitmentGate(min_branches=2, min_depth=1)
    engine = MCTSEngine(
        problem="Empty expansion test",
        K=2,
        max_depth=2,
        max_iterations=5,
        soc=soc,
        gate=gate,
    )

    results = engine.run()

    # Engine must not have crashed or stopped after the first empty expansion.
    # It must have run at least 2 iterations (iter 1 failed, iter 2 succeeded).
    assert results["iterations_run"] >= 2

    # And a valid result must exist (root was eventually expanded on iter 2)
    assert results["total_nodes"] >= 3   # root + at least 2 branches from iter 2


# ── Task 2: Tree bookkeeping integration ──────────────────────────────────────

@patch("sl.core.mcts.generate_branches")
@patch("sl.core.mcts.generate_committed_answer")
def test_mcts_tree_bookkeeping_exact(mock_committed, mock_branches):
    """
    After a complete K=2, max_depth=2 exhaustive run, verify every bookkeeping
    invariant on the resulting 7-node tree:

        root (depth 0)
         ├─ A  (depth 1)
         │  ├─ A1 (depth 2)
         │  └─ A2 (depth 2)
         └─ B  (depth 1)
            ├─ B1 (depth 2)
            └─ B2 (depth 2)
    """
    mock_branches.return_value = ["Branch alpha.", "Branch beta."]
    mock_committed.return_value = "Answer."

    soc  = SoCEmitter(pacing_ms=0)
    gate = CommitmentGate(min_branches=1000)      # never opens
    engine = MCTSEngine(
        problem="Bookkeeping integration test",
        K=2,
        max_depth=2,
        max_iterations=20,
        soc=soc,
        gate=gate,
    )
    results = engine.run()

    # ── Counter consistency ───────────────────────────────────────────────
    assert results["total_nodes"]       == 7
    assert len(engine.all_nodes)        == 7          # in-memory matches returned count
    assert results["branches_explored"] == 6          # all non-root nodes
    assert results["total_nodes"]       == results["branches_explored"] + 1

    # ── Root structure ────────────────────────────────────────────────────
    root = engine.root
    assert root.depth         == 0
    assert root.parent        is None
    assert len(root.children) == 2

    # ── Depth-1 nodes: both expanded, correct parent, correct depth ───────
    for depth1 in root.children:
        assert depth1.depth         == 1
        assert depth1.parent        is root
        assert len(depth1.children) == 2

    # ── Depth-2 nodes: leaves, correct parent, correct depth ─────────────
    for depth1 in root.children:
        for depth2 in depth1.children:
            assert depth2.depth         == 2
            assert depth2.parent        is depth1
            assert len(depth2.children) == 0

    # ── Visit propagation: every node visited at least once ───────────────
    for node in engine.all_nodes:
        assert node.visits >= 1, (
            f"Node id={node.node_id} depth={node.depth} has 0 visits — "
            "backpropagation failed to reach it"
        )

    # ── node_id uniqueness ────────────────────────────────────────────────
    ids = [n.node_id for n in engine.all_nodes]
    assert len(ids) == len(set(ids)), "Duplicate node_ids detected"

    # ── Root visit count equals total branches scored ─────────────────────
    # Each leaf score travels all the way to root via backprop.
    # branches_explored == 6, so root.visits must equal 6.
    assert root.visits == results["branches_explored"]


# ── Adversarial status and incomplete results ─────────────────────────────────

@patch("sl.core.mcts.score_step", side_effect=lambda *a, **k: _scores(0.5)[0])
@patch("sl.core.mcts.generate_branches", return_value=_TWO_BRANCHES)
@patch("sl.core.mcts.generate_committed_answer")
def test_mcts_inconclusive_check_never_commits(mock_committed, mock_branches, mock_score):
    """Equal scores give no contrast: the gate stays locked and no answer is generated."""
    engine = MCTSEngine(
        problem="No contrast",
        K=2,
        max_depth=2,
        soc=SoCEmitter(pacing_ms=0),
        gate=CommitmentGate(min_branches=2, min_depth=1),
    )

    results = engine.run()

    assert results["status"] == "incomplete"
    assert results["committed_answer"] is None
    assert results["draft_reasoning"]
    assert results["adversarial_status"] == "inconclusive"
    assert results["termination_reason"] == "tree_exhausted"
    assert results["gate_status"].missing == ["adversarial check (inconclusive)"]
    mock_committed.assert_not_called()


@patch("sl.core.mcts.generate_branches", return_value=[])
@patch("sl.core.mcts.generate_committed_answer")
def test_mcts_failed_generation_reports_incomplete(mock_committed, mock_branches):
    """If no branch is ever generated, stop at the budget without inventing an answer."""
    engine = MCTSEngine(
        problem="Model offline", max_iterations=3, soc=SoCEmitter(pacing_ms=0)
    )

    results = engine.run()

    assert results["iterations_run"] == 3
    assert results["termination_reason"] == "budget_exhausted"
    assert results["total_nodes"] == 1
    assert results["status"] == "incomplete"
    assert results["committed_answer"] is None
    assert results["draft_reasoning"] is None
    assert results["adversarial_status"] == "not_run"
    mock_committed.assert_not_called()


@pytest.mark.parametrize(
    "best, worst, expected",
    [
        (0.90, 0.30, AdversarialStatus.PASSED),
        (0.65, 0.50, AdversarialStatus.PASSED),
        (0.55, 0.50, AdversarialStatus.INCONCLUSIVE),
        (0.50, 0.50, AdversarialStatus.INCONCLUSIVE),
    ],
)
@patch("sl.core.mcts.generate_branches", return_value=_TWO_BRANCHES)
def test_adversarial_check_depends_on_score_gap(mock_branches, best, worst, expected):
    engine = MCTSEngine(problem="Gap", soc=SoCEmitter(pacing_ms=0))
    low, high = engine.expand(engine.root)
    low.value, high.value = worst, best

    assert engine.adversarial_check(high) is expected
    assert engine.adversarial_status is expected


def test_adversarial_check_fails_without_branches():
    engine = MCTSEngine(problem="Root only", soc=SoCEmitter(pacing_ms=0))

    assert engine.adversarial_check(engine.root) is AdversarialStatus.FAILED


# ── Selection ─────────────────────────────────────────────────────────────────

@patch("sl.core.mcts.generate_branches", return_value=_TWO_BRANCHES)
def test_select_only_returns_expandable_nodes(mock_branches):
    engine = MCTSEngine(problem="Select", max_depth=2, soc=SoCEmitter(pacing_ms=0))
    assert engine.select() is engine.root

    first, second = engine.expand(engine.root)
    engine.expand(first)
    assert engine.select() is second

    engine.expand(second)
    with pytest.raises(RuntimeError, match="no expandable nodes"):
        engine.select()
