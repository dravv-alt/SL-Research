import json

from sl.core.judge import ModelJudge, composite_score
from sl.models.backend import FakeBackend


def valid_rubric():
    return {
        "correctness": 1.0, "novelty": 1.0, "branch_opening": 1.0,
        "challenge_to_leader": 1.0, "premature_narrowing": 0.0,
        "coherence_over_correctness": 0.0,
        "contradiction": {"type": "none", "refers_to_node": None},
        "confidence": 0.8, "rationale": "Strong branch.",
    }


def test_composite_score_matches_locked_formula():
    assert composite_score(valid_rubric()) == 1.0


def test_invalid_judge_json_retries_then_fails_honestly():
    judge = ModelJudge(FakeBackend(["not json", "still not json"]))
    result = judge.score(problem="p", trajectory="", step="s", comparisons="", injected_facts=[])
    assert result.score is None
    assert result.score_status == "judge_failed"
    assert result.rubric is None


def test_valid_judge_result_exposes_rubric_and_confidence():
    judge = ModelJudge(FakeBackend([json.dumps(valid_rubric())]))
    result = judge.score(problem="p", trajectory="", step="s", comparisons="", injected_facts=[])
    assert result.score == 1.0
    assert result.confidence == 0.8
    assert result.score_status == "ok"
