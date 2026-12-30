# sl/core/soc.py
import time
import sys
from rich.console import Console

# Handle Windows console encoding safely
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

console = Console()

SOC_STYLES = {
    "select":        "bold #818cf8",
    "expand":        "dim #334155",
    "soc":           "italic #7dd3fc",
    "backprop":      "#1e3a4a",
    "contradiction": "bold #fbbf24",
    "gate":          "bold #34d399",
    "commit":        "bold #00d4ff",
    "prm":           "dim #475569",
}

class SoCEmitter:
    """
    Streams raw, mid-thought tokens [SoC] to stdout at each MCTS phase.
    Emits in real-time with Rich color formatting and maintains an audit log.
    """
    def __init__(self, pacing_ms: int = 20):
        self.pacing_ms = pacing_ms   # Delay between emissions (ms)
        self.log: list[dict] = []    # Full audit trail

    def _emit(self, event_type: str, text: str):
        style = SOC_STYLES.get(event_type, "white")
        prefix_map = {
            "select":        "⟶  ",
            "expand":        "   ",
            "soc":           "   [SoC] ",
            "backprop":      "↺  ",
            "contradiction": "⚡ ",
            "gate":          "⚡ ",
            "commit":        "✓  ",
            "prm":           "   ",
        }
        prefix = prefix_map.get(event_type, "   ")
        try:
            console.print(f"{prefix}{text}", style=style, end="\n")
        except Exception:
            print(f"{prefix}{text}")
        if self.pacing_ms > 0:
            time.sleep(self.pacing_ms / 1000)
        self.log.append({"type": event_type, "text": text, "ts": time.time()})

    def on_select(self, node_id: str, reason: str):
        self._emit("select", f"[SELECT] node_{node_id} · {reason}")

    def on_expand(self, parent_id: str, n_children: int):
        self._emit("expand", f"[EXPAND] {n_children} branches from node_{parent_id}—")

    def on_soc(self, fragment: str):
        """Emit a raw mid-thought fragment."""
        fragment = fragment.strip()
        if not fragment.endswith("—"):
            fragment = fragment[:80] + "—"
        self._emit("soc", fragment)

    def on_backprop(self, node_id: str, old_value: float, new_value: float):
        direction = "↑" if new_value > old_value else "↓"
        self._emit("backprop", f"[BACKPROP] node_{node_id} {old_value:.2f} → {new_value:.2f} {direction}")

    def on_prm(self, node_id: str, score: float, rationale: str):
        self._emit("prm", f"[PRM] node_{node_id} score={score:.2f} · {rationale}")

    def on_contradiction(self, text: str):
        self._emit("contradiction", f"[CONTRADICTION] {text}")

    def on_gate_locked(self, missing: list[str]):
        self._emit("gate", f"[GATE LOCKED] missing: {', '.join(missing)}")

    def on_gate_open(self):
        self._emit("gate", "[GATE OPEN] CommitmentGate satisfied — committing—")

    def on_commit(self, node_id: str, value: float):
        self._emit("commit", f"[COMMIT] best branch: node_{node_id} (V={value:.2f})")

    def on_incomplete(self, missing: list[str]):
        self._emit("gate", f"[INCOMPLETE] no committed answer; missing: {', '.join(missing)}")
