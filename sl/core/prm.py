# sl/core/prm.py
from dataclasses import dataclass

@dataclass
class PRMScore:
    total:              float
    exploration_bonus:  float
    commitment_penalty: float
    coherence_penalty:   float
    rationale:           str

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
    Score a single reasoning step using heuristic signal matching.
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
