# sl/core/node.py
import math
from typing import Callable, Optional


class Node:
    """
    Holds the reasoning state at each position in the MCTS tree.

    Bookkeeping guarantees maintained by this class:
      - Every node has a globally unique, sequential `node_id` (int).
      - `parent` is None only for the root.
      - `depth` equals the number of edges from root to this node.
      - `visits` is the total number of times a score was propagated through
        this node via backprop().
      - `value` is the running arithmetic mean of all scores propagated through
        this node.
      - UCT is computed from the canonical formula using the parent's visit count.
      - backprop() is the single source of truth for updating visits and value.
    """

    # ── Class-level sequential ID counter ─────────────────────────────────
    _id_counter: int = 0

    @classmethod
    def _reset_id_counter(cls) -> None:
        """Reset the ID counter to 0.  Intended for use in tests only."""
        cls._id_counter = 0

    # ── Constructor ───────────────────────────────────────────────────────

    def __init__(
        self,
        state: str,
        parent: Optional["Node"] = None,
        depth: int = 0,
        *,
        step_text: str = "",
        origin: str = "model",
    ):
        Node._id_counter += 1
        self.node_id:  int           = Node._id_counter  # stable, unique per process
        self.state:    str           = state      # Reasoning context at this point
        self.parent:   Optional[Node] = parent   # None only for root
        self.children: list[Node]   = []         # Direct children in the tree
        self.visits:   int           = 0          # Total scores propagated through
        self.value:    float         = 0.0        # Running-average score [0.0, 1.0]
        self.depth:    int           = depth      # Edges from root
        self.step_text: str          = step_text
        self.confidence: Optional[float] = None
        self.rubric: Optional[dict]  = None
        self.novelty: Optional[float] = None
        self.pruned: bool            = False
        self.boosted: float          = 0.0
        self.origin: str             = origin
        self.flags: list[str]        = []

    # ── UCT ───────────────────────────────────────────────────────────────

    def uct(self, C: float = 1.41) -> float:
        """
        UCT score used for branch selection.

        Formula:
            UCT = V(i) + C * sqrt( ln(N) / n(i) )

        where:
            V(i) = self.value           — exploitation term
            n(i) = self.visits          — this node's visit count
            N    = parent.visits        — parent's visit count
            C                           — exploration coefficient

        Unvisited nodes (visits == 0) always return +inf so they are
        expanded before any visited sibling.

        Edge case: root has no parent, so N = self.visits.  Root is never
        selected via UCT in practice, so this value is never used for selection.
        """
        if self.visits == 0:
            return float("inf")
        N = self.parent.visits if self.parent else self.visits
        exploitation = self.value
        exploration  = C * math.sqrt(math.log(N) / self.visits)
        return exploitation + exploration

    # ── Backpropagation — single source of truth ──────────────────────────

    def backprop(
        self,
        score: float,
        on_update: Optional[Callable[["Node", float, float], None]] = None,
    ) -> None:
        """
        Propagate `score` upward through this node and all ancestors using a
        running arithmetic mean.

        This is the CANONICAL implementation of backpropagation for the SL
        engine.  MCTSEngine.backpropagate() delegates to this method; it does
        NOT reimplement the arithmetic independently.

        Update rule (applied at every node along the path to root):
            visits += 1
            value   = (value * (visits - 1) + score) / visits

        Args:
            score:     The simulation score to propagate (float in [0.0, 1.0]).
            on_update: Optional callback invoked AFTER each node is updated.
                       Signature: on_update(node, old_value, new_value) -> None.
                       Used by MCTSEngine to emit SoC log events without
                       duplicating the update arithmetic.
        """
        node = self
        while node is not None:
            old_value   = node.value
            node.visits += 1
            node.value   = (node.value * (node.visits - 1) + score) / node.visits
            if on_update is not None:
                on_update(node, old_value, node.value)
            node = node.parent

    # ── Representation ────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"Node(id={self.node_id}, depth={self.depth}, "
            f"V={self.value:.2f}, n={self.visits})"
        )
