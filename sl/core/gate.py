# sl/core/gate.py
from dataclasses import dataclass
from enum import Enum


class AdversarialStatus(str, Enum):
    """Outcome of the mandatory adversarial failure-mode check."""

    NOT_RUN = "not_run"
    PASSED = "passed"
    INCONCLUSIVE = "inconclusive"
    FAILED = "failed"

@dataclass
class GateStatus:
    open:              bool
    branches_explored: int
    depth_reached:     int
    adversarial_status: AdversarialStatus
    missing:           list[str]

    @property
    def adversarial_done(self) -> bool:
        """Compatibility alias: only a passed check counts as complete."""
        return self.adversarial_status is AdversarialStatus.PASSED

class CommitmentGate:
    """
    SL Commitment Gate enforcing 3 hard conditions before committing to an answer:
    1. Minimum branch exploration count (min_branches)
    2. Minimum tree depth reached (min_depth)
    3. Adversarial failure-mode check passed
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
        adversarial_status: AdversarialStatus | bool | None = None,
        *,
        adversarial_done: bool | None = None,
    ) -> GateStatus:
        # Accept the original Boolean keyword while callers migrate to the
        # explicit outcome. False means the check has not produced a pass.
        if adversarial_status is None:
            adversarial_status = adversarial_done
        if isinstance(adversarial_status, bool):
            adversarial_status = (
                AdversarialStatus.PASSED
                if adversarial_status
                else AdversarialStatus.NOT_RUN
            )
        if adversarial_status is None:
            adversarial_status = AdversarialStatus.NOT_RUN

        missing = []

        if branches_explored < self.min_branches:
            missing.append(f"branches ({branches_explored}/{self.min_branches})")
        if depth_reached < self.min_depth:
            missing.append(f"depth ({depth_reached}/{self.min_depth})")
        if adversarial_status is not AdversarialStatus.PASSED:
            missing.append(f"adversarial check ({adversarial_status.value})")

        is_open = len(missing) == 0

        return GateStatus(
            open=is_open,
            branches_explored=branches_explored,
            depth_reached=depth_reached,
            adversarial_status=adversarial_status,
            missing=missing,
        )
