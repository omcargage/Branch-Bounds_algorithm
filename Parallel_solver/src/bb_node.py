

import numpy as np
from typing import Optional, Dict, Tuple, List
from dataclasses import dataclass, field


@dataclass
class StrongBranchResult:
    """Cache result from strong branching evaluation."""
    variable: int
    down_objective: float
    down_solution: Optional[np.ndarray]
    down_status: str
    down_bounds: Tuple[np.ndarray, np.ndarray]
    
    up_objective: float
    up_solution: Optional[np.ndarray]
    up_status: str
    up_bounds: Tuple[np.ndarray, np.ndarray]


@dataclass
class BoundChange:
    """Represents a single variable bound change for compact node representation."""
    variable_index: int
    is_upper: bool  # True if upper bound change, False if lower bound change
    new_value: float


@dataclass
class BBNode:
    """
    Enhanced branch-and-bound node with compact representation support.
    
    Attributes:
        depth: Node depth in search tree
        lower_bound: LP relaxation bound at this node
        col_lower, col_upper: Variable bounds (full representation for easy access)
        branching_variable: Index of variable used to create this node
        branching_value: LP value of branching variable
        solution: LP solution at this node
        
        parent_id: ID of parent node (for compact reconstruction)
        bound_change: Single bound change from parent (for compact representation)
        basis_reference: Reference to parent basis for warm-start reoptimization
        strong_branch_result: Cached strong branching evaluation
    """
    depth: int
    lower_bound: float
    col_lower: np.ndarray          # Variable lower bounds at this node
    col_upper: np.ndarray          # Variable upper bounds at this node
    branching_variable: Optional[int] = None
    branching_value: Optional[float] = None
    solution: Optional[np.ndarray] = None  # LP solution at this node
    
    # Compact node representation fields
    parent_id: Optional[int] = None                                    # For traversing parent chain
    bound_change: Optional[BoundChange] = None                         # Single bound change from parent
    basis_reference: Optional[Tuple[object, int]] = None               # (basis_data, iteration_count)
    strong_branch_result: Optional[StrongBranchResult] = None          # Cached strong branching result
    
    node_id: Optional[int] = field(default=None, init=False)          # Assigned by solver
    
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
            solution=self.solution.copy() if self.solution is not None else None,
            parent_id=self.parent_id,
            bound_change=self.bound_change,
            basis_reference=self.basis_reference,
            strong_branch_result=self.strong_branch_result
        )
    
    def get_bound_changes_chain(self, parent_map: Dict[int, 'BBNode']) -> List[BoundChange]:
        """Reconstruct bound changes from root to this node."""
        changes = []
        current_id = self.node_id
        while current_id is not None and current_id in parent_map:
            node = parent_map[current_id]
            if node.bound_change is not None:
                changes.append(node.bound_change)
            current_id = node.parent_id
        return list(reversed(changes))  # Root to this node order


class NodeQueue:

    def __init__(self, use_dfs: bool = False):
        self.nodes = []
        self.counter = 0  # For tie-breaking in heap comparisons
        self.use_dfs = use_dfs  # If True, use depth-first; if False, use best-first
        
        # Strong branching result cache: key = (node_id, variable), value = StrongBranchResult
        self.sb_cache: Dict[Tuple[int, int], StrongBranchResult] = {}
        
        # Node parent map for compact representation
        self.parent_map: Dict[int, BBNode] = {}
        self.next_node_id = 0

    def push(self, node: BBNode):

        import heapq

        # Assign node ID if not already assigned
        if node.node_id is None:
            node.node_id = self.next_node_id
            self.next_node_id += 1
            
        # Track parent relationship for compact representation
        if node.parent_id is not None:
            self.parent_map[node.node_id] = node

        if self.use_dfs:
            # For DFS, just append to list (LIFO)
            self.nodes.append(node)
        else:
            # For best-first, use heap
            heapq.heappush(self.nodes, (node.lower_bound, self.counter, node))
        self.counter += 1
    
    def get_strong_branch_result(self, node_id: int, variable: int) -> Optional[StrongBranchResult]:
        """Retrieve cached strong branching result."""
        return self.sb_cache.get((node_id, variable), None)
    
    def cache_strong_branch_result(self, node_id: int, result: StrongBranchResult):
        """Cache strong branching result for reuse."""
        self.sb_cache[(node_id, result.variable)] = result
    
    def clear_sb_cache(self):
        """Clear strong branching cache (at end of solve)."""
        self.sb_cache.clear()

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
