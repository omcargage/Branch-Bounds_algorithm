"""
Branch-and-Bound node representation.
Each node represents a subproblem in the B&B tree.
"""

import numpy as np
from typing import Optional, Dict, Tuple
from dataclasses import dataclass, field


@dataclass
class BBNode:
    """
    Represents a node in the Branch-and-Bound tree.
    
    Attributes:
        depth: Depth in the B&B tree
        lower_bound: LP relaxation objective value (lower bound)
        variable_bounds: Updated variable bounds for this node (col_lower, col_upper)
        branching_variable: Which variable was used to branch to reach this node
        branching_value: The value that variable took when branching
        parent_bound: Lower bound from parent node
    """
    depth: int
    lower_bound: float
    col_lower: np.ndarray          # Variable lower bounds at this node
    col_upper: np.ndarray          # Variable upper bounds at this node
    branching_variable: Optional[int] = None
    branching_value: Optional[float] = None
    solution: Optional[np.ndarray] = None  # LP solution at this node
    
    def __lt__(self, other):
        """
        Comparison for heapq (best-first: lower bound priority).
        Smaller lower bound comes first.
        """
        if self.lower_bound != other.lower_bound:
            return self.lower_bound < other.lower_bound
        # Tie-breaker: deeper nodes first (depth-first on ties)
        return self.depth > other.depth
    
    def __eq__(self, other):
        return self.lower_bound == other.lower_bound and self.depth == other.depth
    
    def __hash__(self):
        return hash((self.lower_bound, self.depth))
    
    def copy(self) -> 'BBNode':
        """Create a copy of this node."""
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
    """
    Priority queue for B&B nodes using best-first search strategy.
    Maintains heap ordered by lower bound.
    """
    
    def __init__(self):
        self.heap = []
        self.counter = 0  # For tie-breaking in heap comparisons
    
    def push(self, node: BBNode):
        """Add node to queue."""
        import heapq
        # Use counter for stable sorting (ensures FIFO on equal priorities)
        heapq.heappush(self.heap, (node.lower_bound, self.counter, node))
        self.counter += 1
    
    def pop(self) -> BBNode:
        """Remove and return best node (lowest lower bound)."""
        import heapq
        _, _, node = heapq.heappop(self.heap)
        return node
    
    def is_empty(self) -> bool:
        """Check if queue is empty."""
        return len(self.heap) == 0
    
    def size(self) -> int:
        """Return number of nodes in queue."""
        return len(self.heap)
    
    def get_best_bound(self) -> float:
        """Get best lower bound in queue without removing."""
        if self.is_empty():
            return float('inf')
        return self.heap[0][0]
