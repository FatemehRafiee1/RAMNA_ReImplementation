from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np


@dataclass
class Topology:
    num_nodes: int
    positions: np.ndarray          # shape (N, 2), Cartesian coords
    users: np.ndarray              # shape (N,), users directly at each vertex
    parent: np.ndarray             # shape (N,), parent[i] = parent vertex index; parent[0] = 0
    initial_energies: np.ndarray   # shape (N,), starting energy reserve per vertex (Joules)

    # Derived / cached structures, built in __post_init__
    children_of: list = field(default_factory=list)     # children_of[i] = list of direct children of i
    subtree_of: list = field(default_factory=list)       # subtree_of[i]  = list of all descendants of i (incl. i)
    ancestors_of: list = field(default_factory=list)      # ancestors_of[i] = list of vertices from i up to root (excl. i)
    height_of: np.ndarray = None                          # height_of[i]: 0 = leaf, root = max height
    transitions_consumptions: np.ndarray = None            # shape (N, N), flight energy cost i->j

    def __post_init__(self):
        n = self.num_nodes
        self.children_of = [[] for _ in range(n)]
        for v in range(1, n):  # root (0) has no parent by convention parent[0] = 0
            p = int(self.parent[v])
            if p != v:
                self.children_of[p].append(v)

        # subtree_of[i]: all descendants of i including i (DFS)
        self.subtree_of = [None] * n
        def dfs(v):
            nodes = [v]
            for c in self.children_of[v]:
                nodes.extend(dfs(c))
            self.subtree_of[v] = nodes
            return nodes
        dfs(0)

        # ancestors_of[i]: path from i up to (excluding) root's parent, i.e. V_a in the paper
        self.ancestors_of = [None] * n
        for v in range(n):
            path = []
            cur = v
            while cur != 0:
                cur = int(self.parent[cur])
                path.append(cur)
            self.ancestors_of[v] = path

        # height: leaves = 0, root = max depth
        self.height_of = np.zeros(n, dtype=int)
        def height(v):
            if not self.children_of[v]:
                self.height_of[v] = 0
                return 0
            h = 1 + max(height(c) for c in self.children_of[v])
            self.height_of[v] = h
            return h
        height(0)

        if self.transitions_consumptions is None:
            self.transitions_consumptions = self._compute_transitions()

    # ------------------------------------------------------------------
    # Flight / travel cost between every pair of locations, Eq. (6)
    # ------------------------------------------------------------------
    def _compute_transitions(self, k_takeoff_land=3916.08, k_h_flight=39.16):
        n = self.num_nodes
        T = np.zeros((n, n), dtype=np.int64)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                d = math.dist(self.positions[i], self.positions[j])
                T[i, j] = int(round(k_takeoff_land + d * k_h_flight))
        return T

    # ------------------------------------------------------------------
    # Convenience accessors mirroring the paper's notation
    # ------------------------------------------------------------------
    def is_leaf(self, v: int) -> bool:
        return len(self.children_of[v]) == 0

    def num_descendant_users(self, v: int, alive: np.ndarray, gateway_ok: np.ndarray) -> int:
        """
        a(v_i) from Eq. (4): total users served directly + indirectly by
        the UAV currently AT location v, given which locations are alive
        (`alive[loc] == True`) and which have gateway connectivity
        (`gateway_ok[loc] == True`).
        """
        total = 0
        for u in self.subtree_of[v]:
            if alive[u] and gateway_ok[u]:
                total += self.users[u]
        return int(total)

    def has_gateway_access(self, v: int, alive: np.ndarray) -> bool:
        """g(v_i) from Eq. (2): True iff every ancestor of v is alive."""
        return all(alive[a] for a in self.ancestors_of[v])

    def __repr__(self):
        lines = [f"Topology(N={self.num_nodes})"]
        for v in range(self.num_nodes):
            lines.append(
                f"  v{v}: pos={tuple(self.positions[v])}, users={self.users[v]}, "
                f"parent={self.parent[v]}, height={self.height_of[v]}, "
                f"children={self.children_of[v]}"
            )
        return "\n".join(lines)



def build_fig2_topology() -> Topology:
    positions = np.array([
        [0, 40],    # v0 = paper v1 (root)
        [-20, 20],  # v1 = paper v2
        [20, 20],   # v2 = paper v3
        [-20, 0],   # v3 = paper v4 (leaf, child of v1/paper-v2)
        [10, 0],    # v4 = paper v5 (leaf, child of v2/paper-v3)
        [30, 0],    # v5 = paper v6 (leaf, child of v2/paper-v3)
    ])
    users = np.array([2, 11, 5, 10, 20, 30])
    parent = np.array([0, 0, 0, 1, 2, 2])  # v3's parent is v1; v4,v5's parent is v2
    initial_energies = np.full(6, 1_000_000, dtype=np.int64)  # arbitrary large starting energy

    return Topology(
        num_nodes=6,
        positions=positions,
        users=users,
        parent=parent,
        initial_energies=initial_energies,
    )


if __name__ == "__main__":
    tp = build_fig2_topology()
    print(tp)
    print()
    print("Importance I(v) = a(v) with everyone alive & connected:")
    alive = np.ones(tp.num_nodes, dtype=bool)
    gw = np.ones(tp.num_nodes, dtype=bool)
    for v in range(tp.num_nodes):
        print(f"  I(v{v}) = {tp.num_descendant_users(v, alive, gw)}")
    print()
    print("Expected from paper: I(root)=78, I(paper-v3, our v2)=55, I(paper-v4 leaf, our v3)=10")