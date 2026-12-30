"""Structured attack of the current leading reasoning trajectory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sl.core.gate import AdversarialStatus
from sl.core.judge import parse_json_object
from sl.models.backend import Backend


@dataclass
class AttackResult:
    outcome: AdversarialStatus
    verdict: str | None
    findings: list[dict[str, Any]]
    modifications: str | None = None
    error: str | None = None


class AdversarialAttacker:
    def __init__(self, backend: Backend):
        self.backend = backend

    def attack(self, *, problem: str, leader: str) -> AttackResult:
        prompt = f"""Attack the proposed reasoning. Do not defend it.
Problem: {problem}
Leader trajectory: {leader}
Address hidden assumptions, failure modes, edge cases, Goodhart effects,
scaling breakpoints, and self-reinforcing errors.
Return strict JSON: {{"findings":[{{"severity":"low|medium|high","text":"..."}}],
"verdict":"survives|survives_with_modifications|rejected", "modifications":"... or null"}}"""
        try:
            raw = self.backend.generate(
                [{"role": "user", "content": prompt}],
                params={"temperature": 0.2, "num_predict": 600},
                stream=False,
            )
            value = parse_json_object(str(raw))
            verdict = str(value["verdict"])
            findings = value.get("findings", [])
            if verdict == "survives":
                outcome = AdversarialStatus.PASSED
            elif verdict == "survives_with_modifications":
                outcome = AdversarialStatus.PASSED
            elif verdict == "rejected":
                outcome = AdversarialStatus.FAILED
            else:
                raise ValueError("invalid adversarial verdict")
            if not isinstance(findings, list):
                raise ValueError("findings must be a list")
            return AttackResult(outcome, verdict, findings, value.get("modifications"))
        except (KeyError, TypeError, ValueError) as exc:
            return AttackResult(AdversarialStatus.INCONCLUSIVE, None, [], error=str(exc))
