import json

from sl.core.commands import Command, CommandQueue
from sl.core.engine import ProductEngine
from sl.core.events import EventBus
from sl.models.backend import FakeBackend


def rubric(**overrides):
    value = {
        "correctness": 0.8,
        "novelty": 0.8,
        "branch_opening": 0.8,
        "challenge_to_leader": 0.8,
        "premature_narrowing": 0.0,
        "coherence_over_correctness": 0.0,
        "contradiction": {"type": "none", "refers_to_node": None},
        "confidence": 0.9,
        "rationale": "Useful open branch.",
    }
    value.update(overrides)
    return json.dumps(value)


def test_product_engine_runs_without_a_model_and_commits_once():
    backend = FakeBackend([
        json.dumps(["Explore queue isolation assumptions.", "Challenge consistency during failover."]),
        rubric(novelty=0.9),
        rubric(novelty=0.7),
        json.dumps({"findings": [], "verdict": "survives", "modifications": None}),
        "Final structured answer.",
    ])
    bus = EventBus("test-run")
    engine = ProductEngine(
        run_id="test-run", problem="Design a service", backend=backend,
        event_bus=bus, K=2, max_depth=1, max_iterations=2,
    )

    result = engine.run()

    assert result["status"] == "committed"
    assert result["committed_answer"] == "Final structured answer."
    assert [event.type for event in bus.events].count("commit") == 1
    assert bus.events[-1].type == "run_finished"
    assert [event.seq for event in bus.events] == list(range(1, len(bus.events) + 1))


def test_injected_fact_is_applied_and_logged_before_generation():
    commands = CommandQueue()
    commands.put(Command("inject", {"text": "The hard limit is 100 requests per second."}))
    backend = FakeBackend([
        json.dumps(["Explore enforcement boundaries."]),
        rubric(),
        json.dumps({"findings": [], "verdict": "survives", "modifications": None}),
        "Answer.",
    ])
    bus = EventBus("injected-run")
    engine = ProductEngine(
        run_id="injected-run", problem="Design a limiter", backend=backend,
        event_bus=bus, commands=commands, K=1, max_depth=1, max_iterations=1,
    )

    result = engine.run()

    assert result["status"] == "committed"
    assert any(event.type == "command_applied" for event in bus.events)
    first_prompt = backend.calls[0]["messages"][0]["content"]
    assert "100 requests per second" in first_prompt
