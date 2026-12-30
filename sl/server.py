"""Local FastAPI surface: create runs, stream SSE events, submit commands."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import uuid
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from sl.core.commands import Command, CommandQueue
from sl.core.engine import ProductEngine
from sl.core.events import EventBus, JsonlRunStore
from sl.models.ollama_client import OllamaBackend


class RunConfig(BaseModel):
    K: int = Field(2, ge=1, le=8)
    max_depth: int = Field(2, ge=1, le=8)
    max_iterations: int = Field(20, ge=1, le=1000)
    C: float = Field(1.41, ge=0.0, le=10.0)
    seed: int = 0
    model: str = "sl"


class StartRunRequest(BaseModel):
    problem: str = Field(min_length=1)
    config: RunConfig = Field(default_factory=RunConfig)


class CommandRequest(BaseModel):
    type: str
    payload: dict[str, Any] = Field(default_factory=dict)


class RunHandle:
    def __init__(self, run_id: str, request: StartRunRequest, root: Path):
        self.run_id = run_id
        self.request = request
        self.bus = EventBus(run_id)
        self.commands = CommandQueue()
        self.store = JsonlRunStore(root, run_id)
        self.finished = False
        self.result: dict[str, Any] | None = None
        self.bus.subscribe(self.store.append_event)

    def execute(self) -> None:
        config = self.request.config
        config_dict = config.model_dump() if hasattr(config, "model_dump") else config.dict()
        self.store.write_config({"run_id": self.run_id, "problem": self.request.problem, "config": config_dict})
        try:
            engine = ProductEngine(
                run_id=self.run_id,
                problem=self.request.problem,
                backend=OllamaBackend(config.model),
                event_bus=self.bus,
                commands=self.commands,
                K=config.K,
                max_depth=config.max_depth,
                max_iterations=config.max_iterations,
                C=config.C,
                seed=config.seed,
            )
            self.result = engine.run()
            self.result["log_path"] = str(self.store.events_path)
            self.store.write_result(self.result)
        except Exception as exc:
            self.bus.emit("error", {"where": "run", "message": str(exc)})
            self.result = {"status": "error", "committed_answer": None, "error": str(exc), "log_path": str(self.store.events_path)}
            self.bus.emit("run_finished", {
                "status": "error", "termination_reason": "error",
                "iterations_run": 0, "missing_conditions": [],
            })
            self.store.write_result(self.result)
        finally:
            self.finished = True


RUNS_ROOT = Path("runs")
RUNS: dict[str, RunHandle] = {}

app = FastAPI(title="SalluLLM", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Last-Event-ID"],
)


@app.post("/runs")
def start_run(request: StartRunRequest):
    run_id = uuid.uuid4().hex
    handle = RunHandle(run_id, request, RUNS_ROOT)
    RUNS[run_id] = handle
    threading.Thread(target=handle.execute, daemon=True, name=f"sl-run-{run_id[:8]}").start()
    return {"run_id": run_id}


@app.get("/runs/{run_id}/events")
def stream_events(run_id: str, last_event_id: str | None = Header(default=None)):
    handle = RUNS.get(run_id)
    if handle is None:
        raise HTTPException(status_code=404, detail="run not found")
    try:
        initial_seq = int(last_event_id or 0)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Last-Event-ID must be an integer") from exc

    def generate():
        seq = initial_seq
        while True:
            events = handle.bus.wait_after(seq, timeout=1.0)
            for event in events:
                seq = event.seq
                yield f"id: {event.seq}\nevent: {event.type}\ndata: {json.dumps(event.to_dict(), ensure_ascii=False)}\n\n"
            if handle.finished and not handle.bus.wait_after(seq, timeout=0):
                break

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/runs/{run_id}/commands")
def submit_command(run_id: str, request: CommandRequest):
    handle = RUNS.get(run_id)
    if handle is None:
        raise HTTPException(status_code=404, detail="run not found")
    if handle.finished:
        raise HTTPException(status_code=409, detail="run already finished")
    handle.commands.put(Command(request.type, request.payload))
    return {"accepted": True}
