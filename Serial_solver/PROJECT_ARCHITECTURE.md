# Branch-and-Bound Algorithm - Project Architecture



┌─────────────────────────────────────────────────────────────────────────────────┐
│                         USER INTERACTION LAYER                                  │
│                                                                                 │
│  ┌──────────────────────────────────────────────────────────────────────────┐   │
│  │  main.py  (Dashboard/Central Hub)                                        │   │
│  │  ─────────────────────────────────────────────────────────────────────   │   │
│  │  • Interactive Menu Selection                                            │   │
│  │    └─ Choose the specific instance                                       │   │
│  │                                                                          │   │
│  │  • Benchmark loading                                                     │   │
│  │    └─ Load instances from benchmark/ folder                              │   │
│  │    └─ Run solver on each instance (batch processing)                     │   │
│  │    └─ gives us Live progress tracking                                    │   │
│  │                                                                          │   │
│  │  • Results Management                                                    │   │
│  │    └─ Saves to results/bb_results.csv                                    │   │
│  │    └─ Saves solutions to solutions/ folder                               │   │
│  │    └─ Generate summary statistics                                        │   │
│  └──────────────────────────────────────────────────────────────────────────┘   │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
                                        │
                    ┌───────────────────┼───────────────────┐
                    │                   │                   │
                    ▼                   ▼                   ▼
┌──────────────────────────────┐  ┌──────────────────┐  ┌──────────────────┐
│  INPUT PROCESSING LAYER      │  │ COMPUTATION      │  │  STORAGE LAYER   │
│  (src/ folder)               │  │ LAYER            │  │  (Output folders)│
└──────────────────────────────┘  └──────────────────┘  └──────────────────┘


                           ▼
        ┌────────────────────────────────────┐
        │  INPUT: benchmark/*.mps.gz         │
        │  (240 Mixed-Integer Programs)      │
        └────────────────────────────────────┘
                        │
                        ▼
        ┌────────────────────────────────────┐
        │  src/mps_loader.py & mps_parser.py  │
        │  (MPS Format Parser)                │
        │                                     │
        │  • Decompress .mps.gz files         │
        │  • Extract problem structure:       │
        │    - Objective function (c)         │
        │    - Constraint matrix (A)          │
        │    - RHS bounds (b_lower, b_upper)  │
        │    - Variables & types              │
        │    -   Integer/Binary/Continuous    │
        │                                     │
        │  Returns: MIProblem dataclass       │
        └────────────────────────────────────┘
                        │
                        ▼
        ┌────────────────────────────────────────────────────┐
        │  src/bb_algorithm.py (Main B&B Solver)             │
        │  ────────────────────────────────────────────────  │
        │                                                     │
        │  ┌──────────────────────────────────────────────┐  │
        │  │ PHASE 1: INITIALIZATION                      │  │
        │  │ ─────────────────────────────────────────── │  │
        │  │ • Solve root LP relaxation                   │  │
        │  │   z₀ = min{ c^T x : Ax ≤ b, x ∈ ℝⁿ }      │  │
        │  │ • Get initial lower bound (LB)               │  │
        │  │ • Create root node                           │  │
        │  │ • Initialize incumbent = ∞ (no solution yet) │  │
        │  └──────────────────────────────────────────────┘  │
        │                        │                            │
        │                        ▼                            │
        │  ┌──────────────────────────────────────────────┐  │
        │  │ PHASE 2: MAIN B&B LOOP                       │  │
        │  │ ─────────────────────────────────────────── │  │
        │  │                                              │  │
        │  │  WHILE queue not empty:                      │  │
        │  │                                              │  │
        │  │  ┌─ NODE SELECTION                          │  │
        │  │  │  • Pop node with minimum lower bound     │  │
        │  │  │  • Best-first search (using heapq)       │  │
        │  │  └─ (src/bb_node.py: NodeQueue)             │  │
        │  │                                              │  │
        │  │  ┌─ BOUNDING                                │  │
        │  │  │  • Solve LP at this node                 │  │
        │  │  │  z_k = min{ c^T x : Ax ≤ b, l_k ≤ x ≤ u_k } │
        │  │  │  • Via scipy.optimize.milp               │  │
        │  │  │  • Returns: obj_value, solution, status   │  │
        │  │  └─                                          │  │
        │  │                                              │  │
        │  │  ┌─ PRUNING                                 │  │
        │  │  │  • IF lower_bound ≥ incumbent:           │  │
        │  │  │     Skip this branch (can't improve)     │  │
        │  │  │  • Efficiency: Massive tree reduction    │  │
        │  │  └─                                          │  │
        │  │                                              │  │
        │  │  ┌─ INTEGER CHECKING                        │  │
        │  │  │  • IF solution is integer feasible:      │  │
        │  │  │  • Update incumbent ← min(incumbent, obj) │  │
        │  │  │  • Prune this branch                     │  │
        │  │  └─                                          │  │
        │  │                                              │  │
        │  │  ┌─ BRANCHING (if fractional)               │  │
        │  │  │  • Find fractional integer variable x_j  │  │
        │  │  │  • Create TWO child nodes:               │  │
        │  │  │                                          │  │
        │  │  │    Left:  { x : constraints ∧ x_j ≤ ⌊x_j⌋ } │
        │  │  │    Right: { x : constraints ∧ x_j ≥ ⌈x_j⌉ } │
        │  │  │                                          │  │
        │  │  │  • Add both to priority queue            │  │
        │  │  │  • Lower bound inherited from parent     │  │
        │  │  └─                                          │  │
        │  │                                              │  │
        │  │  ┌─ CONVERGENCE TRACKING                    │  │
        │  │  │  • Update best_bound = min(LB from queue) │  │
        │  │  │  • Calculate gap = (UB - LB) / |LB| × 100% │  │
        │  │  │  • Live progress bar updates             │  │
        │  │  └─                                          │  │
        │  │                                              │  │
        │  │  ┌─ TERMINATION CONDITIONS                  │  │
        │  │  │  • Queue empty → Optimal solution found  │  │
        │  │  │  • Time limit exceeded → Return best-so-far │  │
        │  │  │  • Max nodes limit → Return best-so-far  │  │
        │  │  └─                                          │  │
        │  │                                              │  │
        │  └──────────────────────────────────────────────┘  │
        │                        │                            │
        │                        ▼                            │
        │  ┌──────────────────────────────────────────────┐  │
        │  │ PHASE 3: TERMINATION & REPORTING             │  │
        │  │ ─────────────────────────────────────────── │  │
        │  │ • Calculate final optimality gap             │  │
        │  │ • Return:                                    │  │
        │  │   - Best incumbent (UB)                      │  │
        │  │   - Best solution (x*)                       │  │
        │  │   - Optimality gap (%)                       │  │
        │  │   - Nodes explored                           │  │
        │  │   - Runtime (seconds)                        │  │
        │  └──────────────────────────────────────────────┘  │
        │                                                     │
        └─────────────────────────────────────────────────────┘
                        │
                        ▼
        ┌────────────────────────────────────┐
        │  RESULTS AGGREGATION (main.py)      │
        │  ────────────────────────────────  │
        │  • Compile all instance results     │
        │  • Calculate statistics:            │
        │    - Average gap                    │
        │    - Average runtime                │
        │    - Total nodes explored           │
        │    - Success rate                   │
        └────────────────────────────────────┘
                        │
         ┌──────────────┴──────────────┐
         │                             │
         ▼                             ▼
┌──────────────────────────────┐  ┌──────────────────────────┐
│  OUTPUT: results/             │  │  OUTPUT: solutions/      │
│  bb_results.csv               │  │                          │
│                               │  │  For each solved         │
│  Columns:                     │  │  instance:               │
│  • instance (name)            │  │                          │
│  • status (solved/error)      │  │  • {name}_solution.npy   │
│  • incumbent (obj value)      │  │    (NumPy binary)        │
│  • gap (optimality %)         │  │                          │
│  • nodes (explored)           │  │  • {name}_solution.txt   │
│  • time (seconds)             │  │    (Human-readable)      │
│  • error (if any)             │  │                          │
│                               │  │  Contains:               │
│  Rows: One per instance       │  │  • Objective value       │
│                               │  │  • Gap percentage        │
│  Example:                     │  │  • Nodes explored        │
│  ┌─────────────────────────┐  │  │  • Runtime               │
│  │ instance │ status │ gap  │  │  │  • All variable values   │
│  ├─────────────────────────┤  │  └──────────────────────────┘
│  │ 30n20b8  │ solved │ 8.2% │  │
│  │ 30n20b9  │ solved │ 5.1% │  │
│  │ 30n20b10 │ solved │ 12.3%│  │
│  └─────────────────────────┘  │
└──────────────────────────────┘


## Data Flow Diagram


USER INPUT (Interactive Menu)
    │
    │
    ▼
main.py (Dashboard)
    │
    ├─ Loads instance file: *.mps.gz files
    │
    ├─► FOR EACH instance:
    │   │
    │   ├─ Parse via mps_parser.py → MIProblem dataclass
    │   │
    │   ├─ Run solver via bb_algorithm.py:
    │   │   │
    │   │   ├─ Initialize: solve_lp_relaxation() → root_bound
    │   │   │
    │   │   └─ Main loop:
    │   │       ├─ Select: best node from queue (bb_node.py)
    │   │       ├─ Bound: solve LP at node
    │   │       ├─ Prune: check lower_bound vs incumbent
    │   │       ├─ Check: integer feasible?
    │   │       └─ Branch: create children if fractional
    │   │
    │   ├─ Get: (incumbent, solution, gap, nodes, runtime)
    │   │
    │   ├─ Save solution:
    │   │   ├─ solutions/{name}_solution.npy (binary)
    │   │   └─ solutions/{name}_solution.txt (text)
    │   │
    │   └─ Write results:
    │       └─ results/bb_results.csv (append row)
    │

