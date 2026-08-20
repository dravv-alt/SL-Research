import pytest
import math
from sl.core.node import Node


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_tree():
    """
    Build the canonical 7-node test tree and return all nodes.

        root
         ├─ A
         │  ├─ A1
         │  └─ A2
         └─ B
            ├─ B1
            └─ B2
    """
    Node._reset_id_counter()

    root = Node("root", depth=0)
    A    = Node("A",  parent=root, depth=1)
    B    = Node("B",  parent=root, depth=1)
    A1   = Node("A1", parent=A, depth=2)
    A2   = Node("A2", parent=A, depth=2)
    B1   = Node("B1", parent=B, depth=2)
    B2   = Node("B2", parent=B, depth=2)

    root.children = [A, B]
    A.children    = [A1, A2]
    B.children    = [B1, B2]

    return root, A, B, A1, A2, B1, B2


# ── Existing tests (preserved exactly) ───────────────────────────────────────

def test_unvisited_node_gets_infinite_uct():
    root  = Node("root")
    child = Node("child", parent=root)
    assert child.uct() == float("inf")


def test_uct_formula_is_correct():
    root = Node("root")
    root.visits = 10
    child = Node("child", parent=root)
    child.visits = 4
    child.value  = 0.7
    C = 1.41
    expected = 0.7 + C * math.sqrt(math.log(10) / 4)
    assert abs(child.uct() - expected) < 1e-9


def test_backprop_updates_ancestors():
    root        = Node("root")
    root.visits = 1
    root.value  = 0.5
    child       = Node("child", parent=root)
    child.backprop(0.8)
    assert child.visits == 1
    assert child.value  == 0.8
    assert root.visits  == 2


def test_higher_visits_reduces_exploration_bonus():
    root = Node("root")
    root.visits = 10
    a = Node("a", parent=root)
    a.visits = 1
    a.value  = 0.5
    b = Node("b", parent=root)
    b.visits = 5
    b.value  = 0.5
    assert a.uct() > b.uct()


# ── Task 2: New bookkeeping tests ─────────────────────────────────────────────

class TestNodeId:
    """Stable, unique sequential node IDs."""

    def test_node_ids_are_unique(self):
        Node._reset_id_counter()
        a = Node("A")
        b = Node("B")
        c = Node("C")
        assert a.node_id != b.node_id
        assert b.node_id != c.node_id
        assert a.node_id != c.node_id

    def test_node_ids_are_sequential(self):
        Node._reset_id_counter()
        a = Node("A")
        b = Node("B")
        c = Node("C")
        assert b.node_id == a.node_id + 1
        assert c.node_id == a.node_id + 2

    def test_node_id_is_stable(self):
        """node_id must not change after construction."""
        node = Node("X")
        original_id = node.node_id
        node.visits += 1
        node.value = 0.5
        assert node.node_id == original_id


class TestPointers:
    """parent, children, and depth bookkeeping."""

    def test_root_has_no_parent(self):
        root = Node("root", depth=0)
        assert root.parent is None

    def test_child_parent_pointer_is_set(self):
        root  = Node("root", depth=0)
        child = Node("child", parent=root, depth=1)
        assert child.parent is root

    def test_depth_matches_tree_level(self):
        root, A, B, A1, A2, B1, B2 = _make_tree()
        assert root.depth == 0
        assert A.depth == 1 and B.depth == 1
        assert A1.depth == 2 and A2.depth == 2
        assert B1.depth == 2 and B2.depth == 2

    def test_parent_children_are_symmetric(self):
        root, A, B, A1, A2, B1, B2 = _make_tree()
        assert A in root.children
        assert B in root.children
        assert A1 in A.children
        assert A2 in A.children
        assert B1 in B.children
        assert B2 in B.children

    def test_leaves_have_no_children(self):
        root, A, B, A1, A2, B1, B2 = _make_tree()
        for leaf in (A1, A2, B1, B2):
            assert leaf.children == []


class TestBackpropArithmetic:
    """Exact running-average propagation through the 7-node tree."""

    def test_single_leaf_backprop(self):
        """One leaf backprop: correct values at leaf and root."""
        root, A, B, A1, A2, B1, B2 = _make_tree()

        A1.backprop(0.8)

        assert A1.visits == 1
        assert A1.value  == pytest.approx(0.8)
        assert A.visits  == 1
        assert A.value   == pytest.approx(0.8)
        assert root.visits == 1
        assert root.value  == pytest.approx(0.8)

    def test_two_leaves_running_average(self):
        """Two leaves under same parent produce correct running average."""
        root, A, B, A1, A2, B1, B2 = _make_tree()

        A1.backprop(0.8)
        A2.backprop(0.4)

        assert A.visits == 2
        assert A.value  == pytest.approx(0.6)     # (0.8 + 0.4) / 2
        assert root.visits == 2
        assert root.value  == pytest.approx(0.6)

    def test_full_seven_node_tree_exact_propagation(self):
        """
        Backprop all four leaves and assert exact visit/value at every node.

        Scores: A1=0.8, A2=0.4, B1=0.9, B2=0.7

        Expected after all four backprops:
          A1: visits=1, value=0.8
          A2: visits=1, value=0.4
          A : visits=2, value=0.6          (avg of 0.8, 0.4)
          B1: visits=1, value=0.9
          B2: visits=1, value=0.7
          B : visits=2, value=0.8          (avg of 0.9, 0.7)
          root: visits=4, value=0.7        (avg of 0.8, 0.4, 0.9, 0.7)
        """
        root, A, B, A1, A2, B1, B2 = _make_tree()

        A1.backprop(0.8)
        A2.backprop(0.4)
        B1.backprop(0.9)
        B2.backprop(0.7)

        assert A1.visits == 1
        assert A1.value  == pytest.approx(0.8)
        assert A2.visits == 1
        assert A2.value  == pytest.approx(0.4)
        assert A.visits  == 2
        assert A.value   == pytest.approx(0.6)

        assert B1.visits == 1
        assert B1.value  == pytest.approx(0.9)
        assert B2.visits == 1
        assert B2.value  == pytest.approx(0.7)
        assert B.visits  == 2
        assert B.value   == pytest.approx(0.8)

        assert root.visits == 4
        assert root.value  == pytest.approx(0.7)  # (0.8+0.4+0.9+0.7)/4

    def test_root_starts_with_zero_visits_and_value(self):
        root = Node("root")
        assert root.visits == 0
        assert root.value  == 0.0

    def test_backprop_does_not_affect_siblings(self):
        """Backprop through A1 must not update B, B1, or B2."""
        root, A, B, A1, A2, B1, B2 = _make_tree()

        A1.backprop(0.9)

        assert B.visits   == 0
        assert B1.visits  == 0
        assert B2.visits  == 0
        assert A2.visits  == 0   # sibling of A1, not on the path


class TestBackpropCallback:
    """The on_update callback must fire for every node on the backprop path."""

    def test_callback_fires_for_each_ancestor(self):
        root  = Node("root")
        child = Node("child", parent=root, depth=1)

        log: list[tuple] = []
        child.backprop(0.8, on_update=lambda n, old, new: log.append((n, old, new)))

        assert len(log) == 2              # child + root
        assert log[0][0] is child
        assert log[0][1] == pytest.approx(0.0)   # old_value before update
        assert log[0][2] == pytest.approx(0.8)   # new_value after update
        assert log[1][0] is root
        assert log[1][1] == pytest.approx(0.0)
        assert log[1][2] == pytest.approx(0.8)

    def test_callback_sees_correct_old_and_new_values(self):
        """On the second backprop, old_value should reflect prior state."""
        root  = Node("root")
        child = Node("child", parent=root)

        child.backprop(0.8)   # first backprop, no callback needed

        log: list[tuple] = []
        child.backprop(0.4, on_update=lambda n, old, new: log.append((n, old, new)))

        # child: was 0.8 after first backprop, now avg(0.8, 0.4) = 0.6
        assert log[0][1] == pytest.approx(0.8)   # old_value of child
        assert log[0][2] == pytest.approx(0.6)   # new_value of child

    def test_callback_is_optional(self):
        """backprop() without a callback must behave identically to before."""
        root  = Node("root")
        child = Node("child", parent=root)
        child.backprop(0.7)   # no callback — must not raise
        assert child.value == pytest.approx(0.7)
        assert root.value  == pytest.approx(0.7)

    def test_callback_fires_in_leaf_to_root_order(self):
        """Callback order must be leaf → intermediate → root (bottom-up)."""
        root, A, _, A1, *_ = _make_tree()

        order: list[Node] = []
        A1.backprop(0.5, on_update=lambda n, *_: order.append(n))

        assert order[0] is A1
        assert order[1] is A
        assert order[2] is root


class TestUCTEdgeCases:
    """UCT edge cases for robustness."""

    def test_uct_root_without_parent_uses_self_visits(self):
        """
        Root has no parent; UCT falls back to self.visits for N.
        The value returned must not raise regardless of visit count.
        """
        root = Node("root")
        root.visits = 5
        root.value  = 0.5
        score = root.uct()
        assert isinstance(score, float)
        assert not math.isnan(score)
        assert not math.isinf(score)

    def test_uct_unvisited_returns_inf(self):
        root  = Node("root")
        root.visits = 4
        child = Node("child", parent=root)
        assert child.uct() == float("inf")

    def test_uct_prefers_unvisited_over_visited(self):
        root = Node("root")
        root.visits = 10
        visited   = Node("v", parent=root)
        visited.visits = 3
        visited.value  = 0.9
        unvisited = Node("u", parent=root)
        assert unvisited.uct() > visited.uct()
