# sl/core/gate.py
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
    SL Commitment Gate enforcing 3 hard conditions before committing to an answer:
    1. Minimum branch exploration count (min_branches)
    2. Minimum tree depth reached (min_depth)
    3. Adversarial failure-mode check completed (adversarial_done)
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
