"""Command-line entry point for the production SalluLLM engine."""

import argparse
from pathlib import Path
import sys
import uuid

from rich.console import Console

from sl.core.engine import ProductEngine
from sl.core.events import Event, EventBus, JsonlRunStore
from sl.models.ollama_client import OllamaBackend

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

console = Console()


def print_event(event: Event) -> None:
    colors = {
        "select": "cyan", "expand": "blue", "soc": "dim",
        "score": "magenta", "contradiction": "yellow",
        "adversarial": "yellow", "gate_status": "green",
        "commit": "bold green", "error": "bold red",
    }
    style = colors.get(event.type, "white")
    node = f" node_{event.node_id}" if event.node_id is not None else ""
    console.print(f"[{event.seq:04d}] {event.type}{node}: {event.payload}", style=style)


def main() -> None:
    parser = argparse.ArgumentParser(description="SalluLLM reasoning application")
    parser.add_argument("problem", nargs="?", default="Design a resilient distributed rate limiter.")
    parser.add_argument("-k", "--branches", type=int, default=2)
    parser.add_argument("-d", "--depth", type=int, default=2)
    parser.add_argument("-i", "--iterations", type=int, default=20)
    parser.add_argument("-m", "--model", default="sl")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    run_id = uuid.uuid4().hex
    bus = EventBus(run_id)
    store = JsonlRunStore(args.runs_dir, run_id)
    bus.subscribe(store.append_event)
    bus.subscribe(print_event)
    config = {
        "K": args.branches, "max_depth": args.depth,
        "max_iterations": args.iterations, "model": args.model, "seed": args.seed,
    }
    store.write_config({"run_id": run_id, "problem": args.problem, "config": config})
    engine = ProductEngine(
        run_id=run_id,
        problem=args.problem,
        backend=OllamaBackend(args.model),
        event_bus=bus,
        K=args.branches,
        max_depth=args.depth,
        max_iterations=args.iterations,
        seed=args.seed,
    )
    try:
        result = engine.run()
    except Exception as exc:
        bus.emit("error", {"where": "cli", "message": str(exc)})
        result = {"status": "error", "committed_answer": None, "error": str(exc)}
    result["log_path"] = str(store.events_path)
    store.write_result(result)

    console.rule("SalluLLM result")
    if result["status"] == "committed":
        console.print(result["committed_answer"])
    elif result["status"] == "incomplete":
        console.print("No committed answer. Gate remained locked.", style="yellow")
        console.print(f"Missing: {result['missing_conditions']}")
        console.print(f"Best uncommitted trajectory:\n{result['best_trajectory']}")
    else:
        console.print(f"Run failed: {result.get('error')}", style="red")
    console.print(f"run_id={run_id} log={result['log_path']}")


if __name__ == "__main__":
    main()
