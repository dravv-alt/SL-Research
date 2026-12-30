import pytest
from sl.core.gate import AdversarialStatus, CommitmentGate

def test_gate_locked_when_no_conditions_met():
    gate   = CommitmentGate(min_branches=2, min_depth=1)
    status = gate.evaluate(branches_explored=0, depth_reached=0, adversarial_done=False)
    assert status.open is False
    assert len(status.missing) == 3

def test_gate_locked_when_adversarial_missing():
    gate   = CommitmentGate(min_branches=2, min_depth=1)
    status = gate.evaluate(branches_explored=3, depth_reached=2, adversarial_done=False)
    assert status.open is False
    assert "adversarial" in status.missing[0]

def test_gate_opens_when_all_conditions_pass():
    gate   = CommitmentGate(min_branches=2, min_depth=1)
    status = gate.evaluate(branches_explored=2, depth_reached=1, adversarial_done=True)
    assert status.open is True
    assert status.missing == []

def test_gate_locked_when_only_branches_met():
    gate   = CommitmentGate(min_branches=2, min_depth=1)
    status = gate.evaluate(branches_explored=3, depth_reached=0, adversarial_done=False)
    assert status.open is False

def test_gate_minimum_is_enforced_exactly():
    gate   = CommitmentGate(min_branches=2, min_depth=1)
    one_short = gate.evaluate(branches_explored=1, depth_reached=1, adversarial_done=True)
    exactly   = gate.evaluate(branches_explored=2, depth_reached=1, adversarial_done=True)
    assert one_short.open is False
    assert exactly.open   is True

def test_gate_rejects_inconclusive_adversarial_check():
    gate = CommitmentGate(min_branches=2, min_depth=1)
    status = gate.evaluate(
        branches_explored=2,
        depth_reached=1,
        adversarial_status=AdversarialStatus.INCONCLUSIVE,
    )
    assert status.open is False
    assert status.adversarial_done is False
    assert "inconclusive" in status.missing[0]
