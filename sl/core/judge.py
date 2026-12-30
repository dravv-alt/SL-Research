"""Model-backed process judge with an explicit, versioned scoring rubric."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

from sl.models.backend import Backend

RUBRIC_VERSION = "judge-v1"
CONTRADICTION_ADJUSTMENTS = {
    "none": 0.0,
    "temporal_revision": 0.10,
    "context_dependent": 0.05,
    "genuine_inconsistency": -0.15,
}


@dataclass
class JudgeResult:
    score: float | None
    rubric: dict[str, Any] | None
    confidence: float | None
    rationale: str
    score_status: str
    rubric_version: str = RUBRIC_VERSION


def parse_json_object(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("response contained no JSON object")
    value = json.loads(match.group())
    if not isinstance(value, dict):
        raise ValueError("response was not an object")
    return value


def composite_score(rubric: dict[str, Any]) -> float:
    def number(name: str) -> float:
        value = float(rubric[name])
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
        return value

    contradiction = rubric.get("contradiction", {})
    kind = contradiction.get("type", "none")
    if kind not in CONTRADICTION_ADJUSTMENTS:
        raise ValueError("invalid contradiction type")
    score = (
        0.30 * number("correctness")
        + 0.30 * number("novelty")
        + 0.20 * number("branch_opening")
        + 0.20 * number("challenge_to_leader")
        - 0.25 * number("premature_narrowing")
        - 0.15 * number("coherence_over_correctness")
        + CONTRADICTION_ADJUSTMENTS[kind]
    )
    return max(0.0, min(1.0, score))


class ModelJudge:
    def __init__(self, backend: Backend):
        self.backend = backend

    def score(self, *, problem: str, trajectory: str, step: str, comparisons: str, injected_facts: list[str]) -> JudgeResult:
        prompt = f"""Score one reasoning step. Return strict JSON only.
Rubric version: {RUBRIC_VERSION}
Problem: {problem}
Trajectory: {trajectory or '(root)'}
New step: {step}
Sibling and visited summaries: {comparisons or '(none)'}
Human facts (do not count as novelty): {injected_facts or '(none)'}

Required keys: correctness, novelty, branch_opening, challenge_to_leader,
premature_narrowing, coherence_over_correctness, contradiction, confidence, rationale.
All numeric fields are 0..1. contradiction.type is one of none,
temporal_revision, context_dependent, genuine_inconsistency and includes refers_to_node."""
        last_error = "invalid judge response"
        for _ in range(2):
            try:
                raw = self.backend.generate(
                    [{"role": "user", "content": prompt}],
                    params={"temperature": 0.2, "num_predict": 500},
                    stream=False,
                )
                rubric = parse_json_object(str(raw))
                score = composite_score(rubric)
                confidence = float(rubric["confidence"])
                if not 0.0 <= confidence <= 1.0:
                    raise ValueError("confidence must be in [0, 1]")
                return JudgeResult(score, rubric, confidence, str(rubric.get("rationale", "")), "ok")
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                last_error = str(exc)
        return JudgeResult(None, None, None, last_error, "judge_failed")
