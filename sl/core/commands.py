"""Thread-safe command inbox; the engine applies commands at boundaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from queue import Empty, Queue
from typing import Any


@dataclass(frozen=True)
class Command:
    type: str
    payload: dict[str, Any] = field(default_factory=dict)


class CommandQueue:
    def __init__(self):
        self._queue: Queue[Command] = Queue()

    def put(self, command: Command) -> None:
        self._queue.put(command)

    def drain(self) -> list[Command]:
        commands = []
        while True:
            try:
                commands.append(self._queue.get_nowait())
            except Empty:
                return commands
