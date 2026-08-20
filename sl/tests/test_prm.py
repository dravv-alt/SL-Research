import pytest
from sl.core.prm import score_step

def test_exploratory_step_scores_above_base():
    step = "However, this approach fails when the input is empty. Alternatively, we could consider a different data structure."
    score = score_step(step)
    assert score.total > 0.50, f"Expected > 0.5, got {score.total}"
    assert score.exploration_bonus > 0

def test_premature_commitment_scores_below_base():
    step = "Therefore, the answer is clearly to use a hash map. This obviously solves the problem."
    score = score_step(step)
    assert score.total < 0.50, f"Expected < 0.5, got {score.total}"
    assert score.commitment_penalty > 0

def test_conclusion_language_is_penalised():
    step = "In summary, to conclude, we should use approach A."
    score = score_step(step)
    assert score.coherence_penalty > 0

def test_neutral_step_gets_base_score():
    step = "The system needs to handle concurrent requests from multiple users with consistent latency metrics."
    score = score_step(step)
    assert 0.40 <= score.total <= 0.65

def test_score_is_bounded():
    step = "however alternatively but wait actually except unless " * 5
    score = score_step(step)
    assert 0.0 <= score.total <= 1.0
