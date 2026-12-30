"""Typed in-process events and crash-safe JSONL run persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable


@dataclass(frozen=True)
class Event:
    run_id: str
    seq: int
    ts: float
    type: str
    payload: dict[str, Any]
    node_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EventBus:
    def __init__(self, run_id: str):
        self.run_id = run_id
        self._seq = 0
        self._events: list[Event] = []
        self._subscribers: list[Callable[[Event], None]] = []
        self._condition = threading.Condition()

    @property
    def events(self) -> tuple[Event, ...]:
        with self._condition:
            return tuple(self._events)

    def subscribe(self, subscriber: Callable[[Event], None]) -> None:
        self._subscribers.append(subscriber)

    def emit(self, event_type: str, payload: dict[str, Any], node_id: int | None = None) -> Event:
        with self._condition:
            self._seq += 1
            event = Event(self.run_id, self._seq, time.time(), event_type, payload, node_id)
            self._events.append(event)
            self._condition.notify_all()
        for subscriber in tuple(self._subscribers):
            subscriber(event)
        return event

    def wait_after(self, seq: int, timeout: float = 1.0) -> list[Event]:
        with self._condition:
            available = [event for event in self._events if event.seq > seq]
            if not available:
                self._condition.wait(timeout)
                available = [event for event in self._events if event.seq > seq]
            return available


class JsonlRunStore:
    def __init__(self, root: Path, run_id: str):
        self.run_dir = root / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.run_dir / "events.jsonl"

    def write_config(self, config: dict[str, Any]) -> None:
        self._write_json(self.run_dir / "config.json", config)

    def append_event(self, event: Event) -> None:
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
            handle.flush()

    def write_result(self, result: dict[str, Any]) -> None:
        serializable = dict(result)
        gate = serializable.get("gate_status")
        if gate is not None and hasattr(gate, "__dataclass_fields__"):
            serializable["gate_status"] = asdict(gate)
        self._write_json(self.run_dir / "result.json", serializable)

    @staticmethod
    def _write_json(path: Path, value: dict[str, Any]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
