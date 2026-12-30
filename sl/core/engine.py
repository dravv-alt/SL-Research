"""Production SalluLLM engine: model-backed search, events, gate, and controls."""

from __future__ import annotations

import json
import math
import random
import re
import time
from typing import Any

from sl.core.adversarial import AdversarialAttacker
from sl.core.commands import CommandQueue
from sl.core.events import EventBus
from sl.core.gate import AdversarialStatus, CommitmentGate
from sl.core.judge import ModelJudge
from sl.core.node import Node
from sl.models.backend import Backend

CONCLUSION_PATTERNS = re.compile(
    r"\b(therefore|thus|the answer is|in conclusion|we can conclude)\b", re.I
)


class ProductEngine:
    def __init__(
        self,
        *,
        run_id: str,
        problem: str,
        backend: Backend,
        event_bus: EventBus,
        commands: CommandQueue | None = None,
        K: int = 2,
        max_depth: int = 2,
        max_iterations: int = 20,
        C: float = 1.41,
        seed: int = 0,
        min_branches: int | None = None,
        min_depth: int | None = None,
        neutral_prior: float = 0.5,
    ):
        self.run_id = run_id
        self.problem = problem
        self.backend = backend
        self.events = event_bus
        self.commands = commands or CommandQueue()
        self.K = K
        self.max_depth = max_depth
        self.max_iterations = max_iterations
        self.C = C
        self.seed = seed
        self.neutral_prior = neutral_prior
        self.gate = CommitmentGate(min_branches or K, max_depth - 1 if min_depth is None else min_depth)
        self.judge = ModelJudge(backend)
        self.attacker = AdversarialAttacker(backend)
        self.root = Node("", depth=0, origin="model")
        self.all_nodes = [self.root]
        self.injected_facts: list[str] = []
        self.adversarial_status = AdversarialStatus.NOT_RUN
        self.adversarial_findings: list[dict[str, Any]] = []
        self.attacked_leader_id: int | None = None
        self.branches_explored = 0
        self.iterations_run = 0
        self.termination_reason = "not_started"
        self.stopped = False
        self.paused = False
        random.seed(seed)

    def _emit(self, event_type: str, payload: dict[str, Any], node: Node | None = None):
        return self.events.emit(event_type, payload, node.node_id if node else None)

    def _frontier(self) -> list[Node]:
        return [
            node for node in self.all_nodes
            if node.depth < self.max_depth and not node.children and not node.pruned
        ]

    def select(self) -> Node:
        frontier = self._frontier()
        if not frontier:
            raise RuntimeError("no expandable frontier")
        node = max(frontier, key=lambda item: item.uct(self.C) + item.boosted)
        self._emit("select", {"uct": node.uct(self.C), "reason": "expandable_frontier"}, node)
        return node

    def _parse_branches(self, raw: str) -> list[str]:
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            raise ValueError("no JSON array")
        value = json.loads(match.group())
        if not isinstance(value, list) or not value:
            raise ValueError("branch output must be a non-empty array")
        return [str(item).strip() for item in value if str(item).strip()][: self.K]

    def _generation_prompt(self, node: Node) -> str:
        siblings = node.parent.children if node.parent else []
        sibling_steps = [item.step_text for item in siblings if item is not node]
        return f"""Generate exactly {self.K} reasoning steps as a JSON array of strings.
Problem: {self.problem}
Trajectory: {node.state or '(start)'}
Human-provided facts: {self.injected_facts or '(none)'}
Existing sibling approaches: {sibling_steps or '(none)'}
Each step must differ in assumptions, challenge existing approaches, and remain open.
Do not conclude and do not merely reword another step. JSON array only."""

    def expand(self, node: Node) -> list[Node]:
        prompt = self._generation_prompt(node)
        parse_path = "json"
        raw = ""
        branches: list[str] = []
        for attempt in range(2):
            generated = self.backend.generate(
                [{"role": "user", "content": prompt}],
                params={"temperature": 0.88, "repeat_penalty": 1.2, "num_predict": 400, "seed": self.seed},
                stream=True,
            )
            chunks = [generated] if isinstance(generated, str) else generated
            raw_parts = []
            for chunk in chunks:
                text = str(chunk)
                raw_parts.append(text)
                self._emit("soc", {"phase": "expand", "text": text})
            raw = "".join(raw_parts)
            try:
                branches = self._parse_branches(raw)
                if attempt == 0 and any(CONCLUSION_PATTERNS.search(step) for step in branches):
                    branches = []
                    prompt += "\nThe previous response concluded prematurely. Regenerate open reasoning steps."
                    continue
                parse_path = "json" if attempt == 0 else "retry"
                break
            except (ValueError, json.JSONDecodeError):
                continue
        if not branches:
            branches = [line.strip(" -0123456789.") for line in raw.splitlines() if len(line.strip()) > 15][: self.K]
            parse_path = "fallback"
        children = []
        for step in branches:
            child = Node(
                f"{node.state}\n{step}".strip(),
                parent=node,
                depth=node.depth + 1,
                step_text=step,
            )
            if CONCLUSION_PATTERNS.search(step):
                child.flags.append("premature_narrowing")
            node.children.append(child)
            self.all_nodes.append(child)
            children.append(child)
        self.branches_explored += len(children)
        self._emit("expand", {
            "parent_id": node.node_id,
            "child_ids": [child.node_id for child in children],
            "children": [
                {"node_id": child.node_id, "step_text": child.step_text, "depth": child.depth,
                 "origin": child.origin, "flags": child.flags}
                for child in children
            ],
            "parse_path": parse_path,
        }, node)
        return children

    def score(self, node: Node) -> float:
        comparisons = "\n".join(item.step_text for item in self.all_nodes if item is not node and item.step_text)[-2000:]
        result = self.judge.score(
            problem=self.problem,
            trajectory=node.parent.state if node.parent else "",
            step=node.step_text,
            comparisons=comparisons,
            injected_facts=self.injected_facts,
        )
        node.rubric = result.rubric
        node.confidence = result.confidence
        node.novelty = result.rubric.get("novelty") if result.rubric else None
        if result.score_status != "ok":
            node.flags.append("judge_failed")
        score = self.neutral_prior if result.score is None else result.score
        self._emit("score", {
            "rubric": result.rubric,
            "composite": result.score,
            "applied_score": score,
            "confidence": result.confidence,
            "rationale": result.rationale,
            "rubric_version": result.rubric_version,
            "score_status": result.score_status,
        }, node)
        if result.rubric and result.rubric.get("contradiction", {}).get("type") != "none":
            contradiction = result.rubric["contradiction"]
            self._emit("contradiction", {
                "refers_to_node": contradiction.get("refers_to_node"),
                "kind": contradiction.get("type"),
                "text": result.rationale,
            }, node)
        return score

    def backpropagate(self, node: Node, score: float) -> None:
        node.backprop(score, on_update=lambda item, old, new: self._emit(
            "backprop", {"old_value": old, "new_value": new}, item
        ))

    def leader(self) -> Node | None:
        candidates = [node for node in self.all_nodes[1:] if not node.pruned]
        return max(candidates, key=lambda item: item.value + item.boosted) if candidates else None

    def run_adversarial(self, leader: Node) -> None:
        self._emit("adversarial", {"stage": "started", "leader_id": leader.node_id}, leader)
        attack = self.attacker.attack(problem=self.problem, leader=leader.state)
        self.adversarial_status = attack.outcome
        self.adversarial_findings = attack.findings
        self.attacked_leader_id = leader.node_id
        if attack.verdict == "rejected":
            leader.value = max(0.0, leader.value - 0.2)
        elif attack.verdict == "survives_with_modifications" and attack.modifications:
            child = Node(
                f"{leader.state}\n{attack.modifications}", parent=leader,
                depth=leader.depth + 1, step_text=attack.modifications,
            )
            leader.children.append(child)
            self.all_nodes.append(child)
            self.branches_explored += 1
            self.backpropagate(child, self.score(child))
        self._emit("adversarial", {
            "stage": "verdict", "findings": attack.findings,
            "verdict": attack.verdict, "outcome": attack.outcome.value,
            "error": attack.error,
        }, leader)

    def _find_node(self, node_id: int) -> Node | None:
        return next((node for node in self.all_nodes if node.node_id == node_id), None)

    def apply_commands(self) -> None:
        for command in self.commands.drain():
            payload = command.payload
            accepted = True
            reason = "applied"
            node = self._find_node(int(payload.get("node_id", -1))) if "node_id" in payload else None
            if command.type == "boost" and node:
                delta = float(payload.get("delta", 0.2)); node.boosted += delta
                current = node
                while current is not None:
                    old = current.value
                    current.value = max(0.0, min(1.0, current.value + delta))
                    self._emit("backprop", {"old_value": old, "new_value": current.value, "source": "human_boost"}, current)
                    current = current.parent
                self.adversarial_status = AdversarialStatus.NOT_RUN
            elif command.type == "prune" and node and node is not self.root:
                stack = [node]
                while stack:
                    current = stack.pop(); current.pruned = True; stack.extend(current.children)
                self.adversarial_status = AdversarialStatus.NOT_RUN
            elif command.type == "inject" and str(payload.get("text", "")).strip():
                self.injected_facts.append(str(payload["text"]).strip())
            elif command.type == "pause": self.paused = True
            elif command.type == "resume": self.paused = False
            elif command.type == "stop": self.stopped = True
            elif command.type == "extend_budget": self.max_iterations += max(0, int(payload.get("n", 0)))
            else: accepted = False; reason = "unknown command or node"
            self._emit("command_applied" if accepted else "command_rejected", {
                "command": {"type": command.type, "payload": payload}, "reason": reason,
            }, node)

    def _gate_payload(self, status) -> dict[str, Any]:
        return {
            "open": status.open,
            "conditions": {
                "breadth": self.branches_explored >= self.gate.min_branches,
                "depth": max(node.depth for node in self.all_nodes) >= self.gate.min_depth,
                "adversarial": self.adversarial_status is AdversarialStatus.PASSED,
            },
            "adversarial_outcome": self.adversarial_status.value,
            "missing": status.missing,
        }

    def _answer(self, winner: Node) -> str:
        losing = [node.step_text for node in sorted(self.all_nodes[1:], key=lambda n: n.value, reverse=True) if node is not winner][:2]
        prompt = f"""Produce the final structured answer only.
Problem: {self.problem}
Winning trajectory: {winner.state}
Adversarial findings: {self.adversarial_findings}
Useful losing-branch notes: {losing}
Human facts: {self.injected_facts}"""
        return str(self.backend.generate(
            [{"role": "user", "content": prompt}],
            params={"temperature": 0.3, "num_predict": 800, "seed": self.seed},
            stream=False,
        ))

    def run(self) -> dict[str, Any]:
        config = {"K": self.K, "max_depth": self.max_depth, "max_iterations": self.max_iterations, "C": self.C, "seed": self.seed}
        self._emit("run_started", {"problem": self.problem, "config": config, "backend": self.backend.name, "steering": None})
        self.termination_reason = "budget_exhausted"
        status = self.gate.evaluate(0, 0, self.adversarial_status)
        while self.iterations_run < self.max_iterations:
            self.apply_commands()
            if self.stopped:
                self.termination_reason = "stopped_by_user"; break
            while self.paused and not self.stopped:
                time.sleep(0.05); self.apply_commands()
            frontier = self._frontier()
            if not frontier:
                self.termination_reason = "tree_exhausted"; break
            self.iterations_run += 1
            leaf = self.select()
            children = self.expand(leaf)
            for child in children:
                self.backpropagate(child, self.score(child))
            depth = max(node.depth for node in self.all_nodes)
            status = self.gate.evaluate(self.branches_explored, depth, self.adversarial_status)
            winner = self.leader()
            if winner and self.branches_explored >= self.gate.min_branches and depth >= self.gate.min_depth:
                if self.adversarial_status is not AdversarialStatus.PASSED or self.attacked_leader_id != winner.node_id:
                    self.run_adversarial(winner)
                    status = self.gate.evaluate(self.branches_explored, depth, self.adversarial_status)
            self._emit("gate_status", self._gate_payload(status))
            if status.open:
                self.termination_reason = "gate_open"; break

        winner = self.leader() or self.root
        if status.open:
            answer = self._answer(winner)
            result_status = "committed"
            summary = {"branches_explored": self.branches_explored, "winner_id": winner.node_id, "winner_value": winner.value, "remaining_uncertainty": None}
            self._emit("commit", {"answer": answer, "search_summary": summary}, winner)
        else:
            answer = None
            result_status = "incomplete"
            summary = {"branches_explored": self.branches_explored, "winner_id": winner.node_id, "winner_value": winner.value, "remaining_uncertainty": status.missing}
        result = {
            "status": result_status, "committed_answer": answer,
            "best_trajectory": winner.state or None, "best_value": winner.value,
            "branches_explored": self.branches_explored, "total_nodes": len(self.all_nodes),
            "iterations_run": self.iterations_run, "termination_reason": self.termination_reason,
            "missing_conditions": status.missing, "summary": summary,
        }
        self._emit("run_finished", {
            "status": result_status, "termination_reason": self.termination_reason,
            "iterations_run": self.iterations_run, "missing_conditions": status.missing,
        })
        return result
