# Branch-and-Bound Solver: Project Architectural & Code Review

This document provides a comprehensive analysis of the custom **Branch-and-Bound (B&B)** solver implemented in this repository. It covers the overall directory structure, problem representation, search tree data structures, computational algorithms, advanced optimizations, and utility scripts.

---

## 1. Directory Structure & Layout

The project is structured logically into a core package folder (`src/`) and root-level execution and testing scripts:

```
Branch_Bound_algo/
├── src/                         # Core solver package
│   ├── __init__.py              # Package entry point and clean API imports
│   ├── mps_loader.py            # Highspy-based MPS format loader
│   ├── mps_parser.py            # Manual regex/string-based parser for .mps.gz files
│   ├── json_parser.py           # Parser for JSON-defined optimization problems
│   ├── bb_node.py               # Node representation and Priority Queue logic
│   └── bb_algorithm.py          # Main solver engine (BranchAndBoundSolver)
├── benchmark/                   # MPS benchmarks (.mps.gz compressed files)
├── json/                        # JSON problem formulations
├── results/                     # CSV output storage for solver runs
├── solutions/                   # Saved solutions (NumPy binary (.npy) and human-readable text)
├── main.py                      # Main interactive runner for MPS instances
├── main_json.py                 # Main runner for JSON instances
├── test_bb.py                   # Lightweight verification script for a single run
├── display_problem.py           # Problem diagnostic tool (formulation printer)
└── verify_solution.py           # Solution validity checker (verifies bounds and constraints)
```

---

## 2. Problem Representation & Input Parsing

Mixed-Integer Programming (MIP) problems are loaded and converted into a unified in-memory representation. The project handles both standard **MPS** files (industry standard, usually compressed via gzip) and a simplified **JSON** layout.

### A. The `MIProblem` Dataclass
Defined across the parsers (`src/mps_parser.py`, `src/mps_loader.py`, `src/json_parser.py`), this container stores the mathematical model:
*   `c`: Objective coefficients array ($c \in \mathbb{R}^n$). Since SciPy's underlying LP solvers assume minimization, maximization problems are converted to minimization by negating $c$, tracked via `is_objective_negated`.
*   `A`: The constraint matrix stored as a Compressed Sparse Row (`scipy.sparse.csr_matrix`) for efficient matrix-vector multiplications.
*   `b_lower` / `b_upper`: Unified constraint bounds vectors representing $b_{lower} \le A x \le b_{upper}$.
*   `col_lower` / `col_upper`: Column (variable) bound bounds representing $l \le x \le u$.
*   `integrality`: List/Array of variable types (`'C'` for Continuous, `'I'` for Integer, `'B'` for Binary).
*   `highs_instance`: Holds a reference to a persistent Highs solver instance when `highspy` is available, facilitating warm-starts.

### B. Parser Implementations
1.  **`src/mps_parser.py`**: A custom, line-by-line manual parser for `.mps.gz` files. It parses sections (`ROWS`, `COLUMNS`, `RHS`, `BOUNDS`) and maps markers like `INTORG`/`INTEND` to classify integer variables, avoiding heavy external dependencies.
2.  **`src/mps_loader.py`**: Uses the official `highspy` library's `readModel` utility to load files. It accesses the internal C++ Highs LP representation (`h.getLp()`) to construct the sparse matrix and variable metadata.
3.  **`src/json_parser.py`**: Parses a straightforward JSON format. It maps inequality types (`<=`, `>=`, `=`) to appropriate finite and infinite bounds in `b_lower`/`b_upper` (e.g., mapping $Ax \le b$ to $-\infty \le Ax \le b$).

---

## 3. Node & Tree Management (`src/bb_node.py`)

Branch-and-bound requires managing thousands of sub-problems (nodes in a tree). This project implements representations to maximize performance and save memory.

### A. `BBNode` Structure
Each `BBNode` represents a restricted version of the original MIP problem:
*   `depth`: Depth of the node in the branch-and-bound tree.
*   `lower_bound`: The objective value of the LP relaxation at this node.
*   `col_lower` / `col_upper`: Current bounds on variables at this node (inherited from parent plus the branch constraint).
*   `solution`: The continuous optimal solution vector $x^*$ at this node.
*   **Compact chain tracking**: To avoid deep copies of full bounds array if needed:
    *   `parent_id`: Links back to the parent node.
    *   `bound_change`: Represents the single `BoundChange` (variable index, upper/lower flag, new value) relative to the parent.
    *   `basis_reference`: Reuses basis structures for LP warm starts.
    *   `strong_branch_result`: Cached evaluation of strong branching to avoid redundant evaluations.

The node implements comparative methods (`__lt__`, `__eq__`) to support sorting:
```python
def __lt__(self, other):
    if self.lower_bound != other.lower_bound:
        return self.lower_bound < other.lower_bound
    return self.depth > other.depth  # Tie-breaker: Deeper nodes first
```

### B. `NodeQueue` Mechanisms
`NodeQueue` wraps a list of active leaf nodes, providing:
*   **Best-First Search (BFS)**: Uses Python's `heapq` module to prioritize nodes with the lowest lower bound (for minimization), targeting proof of optimality.
*   **Depth-First Search (DFS)**: Switches storage to a LIFO stack behavior to quickly dive to leaf nodes and establish a tight upper bound (incumbent).
*   **Cache Store**: Houses the strong branching result cache (`sb_cache`) and parent mapping (`parent_map`).
*   **Strategy Switching**: Allows dynamic conversion of the search state from DFS to BFS on the fly using `switch_to_best_first` and `switch_to_dfs`.

---

## 4. Main Computational Solver (`src/bb_algorithm.py`)

The `BranchAndBoundSolver` contains the algorithmic heart of the package. It incorporates advanced serial optimizations to boost performance.

### A. Core Branch-and-Bound Solve Loop
At high-level, the `solve()` method runs the following loop:
1.  **Initialize**: Solve root LP relaxation. Verify bounds and construct the root `BBNode`. Push it to `NodeQueue`.
2.  **Pop Node**: Dequeue a node. If its LP lower bound $\ge$ current incumbent (upper bound $z_{upper}$), prune by bound.
3.  **Heuristic Repair**: Attempt to run the rounding heuristic (`try_repair_heuristic`) on the continuous solution. If successful, update the incumbent.
4.  **Feasibility Check**: If the popped node's solution is integer-feasible, update the incumbent and prune by integrality.
5.  **Branching**: Select a fractional variable $x_j$ using the branching selector.
6.  **Create Children**: Create two child nodes:
    *   Left Child: $x_j \le \lfloor x^*_j \rfloor$
    *   Right Child: $x_j \ge \lceil x^*_j \rceil$
    Calculate bounds propagation and solve child LP relaxations.
7.  **Order & Push**: Determine the search order of children (`_order_children_smartly`) and push them into the queue.
8.  **Gap Evaluation**: Re-evaluate the global lower bound (best bound in queue) and calculate the gap:
    $$\text{Gap} = \frac{\text{Incumbent} - \text{Global Bound}}{|\text{Global Bound}|} \times 100\%$$

### B. Key Optimizations & Features

#### 1. Persistent LP Solver & Basis Warm Starts
Instead of creating a new LP solver instance at every node, the solver updates bounds directly inside the persistent `highspy.Highs` model (`changeColBounds`). It restores the basis of the parent node (`setBasis`), allowing HiGHS to resolve the child LP using the dual-simplex algorithm in just a few iterations (warm-start) rather than solving from scratch (cold-start).

#### 2. Event-Driven Incremental Bound Propagation (`_propagate_bounds`)
Uses constraint formulas to tighten bounds on variables prior to calling the LP solver:
*   Precomputes variable-to-constraint adjacency list.
*   Implements an event queue. When a variable's bounds tighten, only the constraints containing that variable are re-evaluated.
*   Applies ceiling/flooring rounding for integer variables during propagation.
*   Detects early infeasibility without invoking the LP solver.

#### 3. Reliability & Strong Branching
Deciding which variable to branch on is critical to tree size. The solver uses a hybrid strategy:
*   **Strong Branching**: At shallow tree depths (`depth < strong_branching_depth`), the solver temporarily solves child LPs for candidate variables to measure actual dual bound degradation.
*   **Reliability pseudo-costs**: Tracks how branching on variable $i$ degrades the objective per fractional step (`pc_down_sum`/`pc_up_sum`). Once a variable has been branched on enough times (`reliability_threshold = 8`), its pseudo-cost estimation is deemed reliable, avoiding expensive strong branching probes.
*   **One-Sided Infeasibility Fixing**: If strong branching probes a variable in one direction and finds it infeasible, it tightens the opposite bound directly on the parent node rather than branching.

#### 4. Reduced-Cost Fixing (`apply_reduced_cost_fixing`)
Uses LP dual information (reduced costs) to permanently fix integer variables:
*   If the objective cost of moving a fractional variable to its nearest integer value exceeds the remaining gap to the incumbent, that variable's bound is permanently fixed to its current value.

#### 5. Repair Heuristic (`try_repair_heuristic`)
A greedy feasibility pump style heuristic:
*   Rounds fractional values to the nearest integer.
*   Checks if the integer solution violates constraints.
*   Greedily adjusts variables along constraint gradients (`_repair_constraint`) to repair violations.
*   Allows finding high-quality incumbents early in the search tree.

---

## 5. Execution & Verification Layer

The project contains several scripts facilitating bench runs, inspection, and verification:

1.  **`main.py` / `main_json.py`**: Command-line interactive dashboards. They search folders, present menus to select instances (supporting ranges like `1-5` or selections like `1,3`), set runtime limits, and write outputs.
    *   Saves solutions to a numpy binary format (`.npy`) and a text-based format (`.txt`) documenting variables, gap, nodes, and runtime.
    *   Saves overall run stats to `results/bb_results.csv`.
2.  **`verify_solution.py`**: Loads a generated solution file alongside the original problem file. It manually verifies:
    *   All variable bounds (are values within lower/upper limits?)
    *   All constraints (does $b_{lower} \le Ax \le b_{upper}$ hold?)
    *   Integrality constraints (are integer variables actually integers?)
    This provides an independent correctness proof.
3.  **`display_problem.py`**: Reads an MPS or JSON file and pretty-prints the entire problem formulation, matrix dimensions, sparsity, constraint formulas, and variable bounds. Useful for debugging specific instances.
