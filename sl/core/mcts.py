# sl/core/mcts.py
from sl.core.node import Node
from sl.core.prm import score_step
from sl.core.soc import SoCEmitter
from sl.core.gate import CommitmentGate, GateStatus
from sl.models.ollama_client import generate_branches, generate_committed_answer


class MCTSEngine:
    """
    SL MCTS Search Engine.
    Executes Select → Expand → Simulate (PRM) → Backpropagate iterations,
    emitting streaming [SoC] tokens and evaluating Commitment Gate status.

    Termination reasons (stored in self.termination_reason after run()):
      "gate_open"       — Commitment Gate conditions all satisfied.
      "tree_exhausted"  — No nodes remain that can be expanded.
      "budget_exhausted"— max_iterations reached without gate opening.
    """

    def __init__(
        self,
        problem:        str,
        K:              int   = 2,      # Branches per expansion
        max_depth:      int   = 2,      # Max tree depth
        max_iterations: int   = 20,     # Explicit iteration budget (not derived from K/depth)
        C:              float = 1.41,   # UCT exploration constant
        model:          str   = "sl",
        soc:            SoCEmitter = None,
        gate:           CommitmentGate = None,
    ):
        self.problem        = problem
        self.K              = K
        self.max_depth      = max_depth
        self.max_iterations = max_iterations
        self.C              = C
        self.model          = model
        self.soc            = soc or SoCEmitter()
        self.gate           = gate or CommitmentGate(min_branches=K, min_depth=max_depth - 1)
        self.root           = Node(state="", depth=0)
        self.all_nodes:     list[Node] = [self.root]
        self.branches_explored  = 0
        self.adversarial_done   = False
        self.iterations_run     = 0              # How many loop bodies actually executed
        self.termination_reason = "not_started"  # Set by run() on exit

    # ── HELPERS ───────────────────────────────────────────────────────────

    def _has_expandable_nodes(self) -> bool:
        """
        Return True if at least one node in the tree can still be expanded.

        A node is expandable when:
          - its depth is strictly less than max_depth  (room to grow), AND
          - it has no children yet                     (not already expanded).
        """
        return any(
            n.depth < self.max_depth and len(n.children) == 0
            for n in self.all_nodes
        )

    # ── SELECT ────────────────────────────────────────────────────────────

    def select(self) -> Node:
        """Traverse tree from root choosing highest-UCT child until a leaf or max depth."""
        node = self.root
        while node.children and node.depth < self.max_depth:
            node = max(node.children, key=lambda n: n.uct(self.C))
        self.soc.on_select(
            node_id=str(node.node_id),
            reason=f"UCT={node.uct(self.C):.3f}" if node.visits > 0 else "unvisited",
        )
        return node

    # ── EXPAND ────────────────────────────────────────────────────────────

    def expand(self, node: Node) -> list[Node]:
        """Generate K children from the selected node using Ollama."""
        if node.depth >= self.max_depth:
            return []

        self.soc.on_expand(parent_id=str(node.node_id), n_children=self.K)

        branches = generate_branches(
            problem=self.problem,
            current_state=node.state,
            K=self.K,
            model=self.model,
        )

        children = []
        for branch_text in branches:
            child_state = node.state + "\n" + branch_text if node.state else branch_text
            child = Node(
                state=child_state,
                parent=node,
                depth=node.depth + 1,
            )
            node.children.append(child)
            self.all_nodes.append(child)
            children.append(child)

            # Emit mid-thought token fragment as SoC
            self.soc.on_soc(branch_text[:80])

        self.branches_explored += len(children)
        return children

    # ── SIMULATE ──────────────────────────────────────────────────────────

    def simulate(self, node: Node) -> float:
        """Score reasoning step with HeuristicPRM."""
        if node.parent and node.parent.state:
            last_step = node.state.replace(node.parent.state, "").strip()
        else:
            last_step = node.state

        prm_result = score_step(last_step, parent_state=node.parent.state if node.parent else "")

        self.soc.on_prm(
            node_id=str(node.node_id),
            score=prm_result.total,
            rationale=prm_result.rationale,
        )

        return prm_result.total

    # ── BACKPROPAGATE ─────────────────────────────────────────────────────

    def backpropagate(self, node: Node, score: float) -> None:
        """
        Delegate to Node.backprop() — the single canonical implementation of
        the running-average update — and emit SoC log events via the on_update
        callback.  The arithmetic is NOT duplicated here.
        """
        def _emit(n: Node, old_val: float, new_val: float) -> None:
            self.soc.on_backprop(
                node_id=str(n.node_id),
                old_value=old_val,
                new_value=new_val,
            )

        node.backprop(score, on_update=_emit)

    # ── ADVERSARIAL CHECK ─────────────────────────────────────────────────

    def adversarial_check(self, best_node: Node) -> bool:
        """Find non-root node with lowest value and evaluate contrast against best node."""
        if len(self.all_nodes) < 2:
            self.adversarial_done = True
            return True

        worst = min(self.all_nodes[1:], key=lambda n: n.value)
        gap = best_node.value - worst.value

        if gap > 0.2:
            self.soc.on_soc(
                f"adversarial check: best({best_node.value:.2f}) vs worst({worst.value:.2f}) — gap={gap:.2f}—"
            )
            self.adversarial_done = True
            return True

        self.soc.on_contradiction(
            f"low confidence — best/worst gap={gap:.2f}, adversarial contrast logged"
        )
        self.adversarial_done = True
        return gap > 0.1

    # ── MAIN SEARCH LOOP ──────────────────────────────────────────────────

    def run(self) -> dict:
        """
        Run the MCTS search loop.

        Each iteration executes: tree-exhaustion check → SELECT → EXPAND →
        SIMULATE → BACKPROPAGATE → gate evaluation.

        The loop exits with one of three clearly separated termination reasons:

          "gate_open"       — Commitment Gate opened; search committed.
          "tree_exhausted"  — _has_expandable_nodes() returned False;
                              every reachable node has been expanded.
          "budget_exhausted"— max_iterations completed without gate opening.

        Critically:
          - Reaching max_depth on a selected node does NOT terminate the loop.
            The iteration simply continues so UCT can select a different branch.
          - A failed/empty expansion does NOT terminate the loop.
            Other nodes may still be expandable.
        """
        print(f"\n{'─'*60}")
        print(f"  SL MCTS Reasoning Engine | Problem: {self.problem[:50]}...")
        print(f"  K={self.K} | max_depth={self.max_depth} | "
              f"max_iter={self.max_iterations} | model={self.model}")
        print(f"{'─'*60}\n")

        # Default termination: budget exhausted (overwritten on early exit).
        self.termination_reason = "budget_exhausted"

        for _ in range(self.max_iterations):
            self.iterations_run += 1
            print(f"\n[ITERATION {self.iterations_run}]")

            # ── 0. Tree-exhaustion check ───────────────────────────────────
            # Must be evaluated at the TOP of each iteration, before select,
            # so we detect exhaustion even after the last expansion completes.
            if not self._has_expandable_nodes():
                self.termination_reason = "tree_exhausted"
                break

            # ── 1. Select ─────────────────────────────────────────────────
            leaf = self.select()

            # If UCT traversal landed on a node at max depth, it cannot be
            # expanded. Do NOT break — other branches may still be expandable.
            # Continue so the next iteration can select a different leaf.
            if leaf.depth >= self.max_depth:
                continue

            # ── 2. Expand ─────────────────────────────────────────────────
            children = self.expand(leaf)

            # If generation returned no children (model failure, empty output),
            # do NOT break — other nodes may still expand successfully.
            if not children:
                continue

            # ── 3. Simulate & 4. Backpropagate ────────────────────────────
            for child in children:
                score = self.simulate(child)
                self.backpropagate(child, score)

            # ── Gate evaluation ────────────────────────────────────────────
            depth_reached = max(n.depth for n in self.all_nodes)
            status = self.gate.evaluate(
                branches_explored=self.branches_explored,
                depth_reached=depth_reached,
                adversarial_done=self.adversarial_done,
            )

            # Trigger adversarial check once initial branch/depth conditions met
            if (status.branches_explored >= self.gate.min_branches
                    and status.depth_reached >= self.gate.min_depth
                    and not self.adversarial_done):
                best = max(self.all_nodes[1:], key=lambda n: n.value)
                self.adversarial_check(best)

            # Re-evaluate gate after adversarial check
            status = self.gate.evaluate(
                branches_explored=self.branches_explored,
                depth_reached=depth_reached,
                adversarial_done=self.adversarial_done,
            )

            if status.open:
                self.soc.on_gate_open()
                self.termination_reason = "gate_open"
                break
            else:
                self.soc.on_gate_locked(status.missing)

        # ── Commit best branch ─────────────────────────────────────────────
        best_node = (
            max(self.all_nodes[1:], key=lambda n: n.value)
            if len(self.all_nodes) > 1
            else self.root
        )

        self.soc.on_commit(
            node_id=str(best_node.node_id),
            value=best_node.value,
        )

        committed_answer = generate_committed_answer(
            problem=self.problem,
            best_reasoning=best_node.state,
            model=self.model,
        )

        return {
            "committed_answer":   committed_answer,
            "best_value":         best_node.value,
            "branches_explored":  self.branches_explored,
            "total_nodes":        len(self.all_nodes),
            "iterations_run":     self.iterations_run,
            "termination_reason": self.termination_reason,
            "soc_log":            self.soc.log,
        }
