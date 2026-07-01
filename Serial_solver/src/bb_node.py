

import numpy as np
from typing import Optional, Dict, Tuple
from dataclasses import dataclass, field


@dataclass
class BBNode:
    """
    Attributes:
        depth
        lower_bound
        variable_bounds
        branching_variable
        branching_value
        parent_bound 
    """
    depth: int
    lower_bound: float
    col_lower: np.ndarray          # Variable lower bounds at this node
    col_upper: np.ndarray          # Variable upper bounds at this node
    branching_variable: Optional[int] = None
    branching_value: Optional[float] = None
    solution: Optional[np.ndarray] = None  # LP solution at this node
    
    def __lt__(self, other):

        if self.lower_bound != other.lower_bound:
            return self.lower_bound < other.lower_bound
        # Tie-breaker: deeper nodes first (depth-first on ties)
        return self.depth > other.depth
    
    def __eq__(self, other):
        return self.lower_bound == other.lower_bound and self.depth == other.depth
    
    def __hash__(self):
        return hash((self.lower_bound, self.depth))
    
    def copy(self) -> 'BBNode':

        return BBNode(
            depth=self.depth,
            lower_bound=self.lower_bound,
            col_lower=self.col_lower.copy(),
            col_upper=self.col_upper.copy(),
            branching_variable=self.branching_variable,
            branching_value=self.branching_value,
            solution=self.solution.copy() if self.solution is not None else None
        )


class NodeQueue:

    def __init__(self, use_dfs: bool = False):
        self.nodes = []
        self.counter = 0  # For tie-breaking in heap comparisons
        self.use_dfs = use_dfs  # If True, use depth-first; if False, use best-first

    def push(self, node: BBNode):

        import heapq

        if self.use_dfs:
            # For DFS, just append to list (LIFO)
            self.nodes.append(node)
        else:
            # For best-first, use heap
            heapq.heappush(self.nodes, (node.lower_bound, self.counter, node))
        self.counter += 1

    def pop(self) -> BBNode:

        import heapq
        if self.use_dfs:
            # Depth-first: pop from end
            return self.nodes.pop()
        # Best-first: pop from heap
        _, _, node = heapq.heappop(self.nodes)
        return node

    def is_empty(self) -> bool:

        return len(self.nodes) == 0

    def size(self) -> int:

        return len(self.nodes)

    def get_min_bound(self) -> float:

        if self.is_empty():
            return float('inf')
        if self.use_dfs:
            # For DFS, scan all nodes to find best bound
            return min(node.lower_bound for node in self.nodes)
        # For best-first, heap[0] has best bound
        return self.nodes[0][0]

    def switch_to_best_first(self) -> None:

        import heapq

        if not self.use_dfs:
            return

        heap = []
        for node in self.nodes:
            heap.append((node.lower_bound, self.counter, node))
            self.counter += 1
        heapq.heapify(heap)
        self.nodes = heap
        self.use_dfs = False

    def switch_to_dfs(self) -> None:

        # Convert heap (best-first) back to a list for LIFO (depth-first) popping.
        if self.use_dfs:
            return

        # nodes may be a heap of tuples (bound, counter, node)
        nodes = [t[2] for t in self.nodes]
        # prefer deeper nodes first to emulate DFS behavior
        nodes.sort(key=lambda n: n.depth, reverse=True)
        self.nodes = nodes
        self.use_dfs = True
