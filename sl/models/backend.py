"""Small model-backend interface used by the product engine."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any, Protocol


class Backend(Protocol):
    name: str

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        params: dict[str, Any] | None = None,
        stream: bool = False,
    ) -> str | Iterator[str]: ...

    def capabilities(self) -> set[str]: ...


class FakeBackend:
    """Deterministic scripted backend for tests and model-free development."""

    name = "fake"

    def __init__(self, responses: Iterable[str]):
        self._responses = iter(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(self, messages, *, params=None, stream=False):
        self.calls.append({"messages": messages, "params": params or {}, "stream": stream})
        response = next(self._responses)
        return iter([response]) if stream else response

    def capabilities(self) -> set[str]:
        return {"stream", "json"}
