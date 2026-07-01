# Branch-and-Bound Mixed-Integer Programming (MIP) Solver

Welcome to the **Branch-and-Bound MIP Solver** project documentation. This repository contains a high-performance, modular, and customized Branch-and-Bound solver developed in Python. It is designed to solve Mixed-Integer Linear Programming (MILP) and Pure Integer Programming (IP) problems loaded from standard MPS formats or structured JSON formulations.

This documentation serves as a comprehensive guide to understanding the solver's architecture, algorithmic implementation, file layout, and operation guidelines on local systems and High-Performance Computing (HPC) clusters.

---

## Table of Contents
1. [Repository Inventory](#1-repository-inventory)
2. [System Architecture](#2-system-architecture)
3. [Algorithmic Implementation & Core Mechanics](#3-algorithmic-implementation--core-mechanics)
4. [File Guide & Script Reference](#4-file-guide--script-reference)
5. [HPC Running & Scaling Guide](#5-hpc-running--scaling-guide)
6. [Verification & Validation Utilities](#6-verification--validation-utilities)

---

## 1. Repository Inventory

The repository is structured as a modular Python package with user-facing entry points, benchmark sets, and output managers.

```
d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/
├── .agents/                        # Workspace-scoped agent customization directory
├── .vscode/                        # IDE settings
│   └── settings.json               # VS Code workspace options
├── JSON/                           # JSON-defined optimization problems and guide
│   ├── README.md                   # Detailed guide for the JSON problem specification
│   ├── example_problem.json        # Reference continuous/integer/binary formulation
│   ├── resource_allocation.json    # Practical resource allocation MIP instance
│   └── gpt*.json                   # Various generated testing problems
├── benchmark/                      # Folder containing 243 compressed benchmark problems (.mps.gz)
├── results/                        # Solver run logs and statistics
│   └── bb_results.csv              # CSV database recording execution statistics
├── solutions/                      # Solver outputs (NumPy binaries and text logs)
│   ├── *_solution.npy              # Optimal decision variable vectors (binary)
│   └── *_solution.txt              # Human-readable solution breakdown
├── src/                            # Solver Core Source Package
│   ├── __init__.py                 # Package initializer and symbol exposure
│   ├── bb_algorithm.py             # Main Branch-and-Bound solver execution loop
│   ├── bb_node.py                  # Node representation and Search queue structures
│   ├── json_parser.py              # Parser converting JSON files into MIProblem dataclasses
│   ├── mps_loader.py               # Alternative problem loader using HiGHS C++ wrapper
│   └── mps_parser.py               # Custom decompressed MPS syntax parser (pure Python)
├── display_problem.py              # Mathematical formulation extractor utility
├── main.py                         # Interactive dashboard & benchmark runner for MPS files
├── main_json.py                    # Interactive solver runner for JSON files
├── PROJECT_ARCHITECTURE.md         # Internal architectural scratchpad diagram
├── test_bb.py                      # Quick-check solver test harness
├── verify_solution.py              # Post-computation constraint satisfaction checker
└── The_Benchmark_Set.xlsx          # Detailed meta-information about benchmark problems
```

---

## 2. System Architecture

The solver is built around a layered architecture to decouple file parsing, node scheduling, bounding mathematics, and storage functions.

```mermaid
graph TD
    User([User Interactive Console]) --> main[main.py / main_json.py]
    
    subgraph UI_Layer [User Interaction Layer]
        main
        display[display_problem.py]
        verify[verify_solution.py]
        test[test_bb.py]
    end

    subgraph Input_Processing [Input Processing Layer]
        mps_p[src/mps_parser.py]
        json_p[src/json_parser.py]
        highs_l[src/mps_loader.py]
    end

    subgraph Computation_Layer [Computation & Solver Layer]
        solver[src/bb_algorithm.py]
        node[src/bb_node.py]
    end

    subgraph Storage_Layer [Storage & Output Layer]
        csv_out[results/bb_results.csv]
        sol_out[solutions/]
    end

    benchmark[(benchmark/ *.mps.gz)] --> mps_p
    json_dir[(json/ *.json)] --> json_p
    
    mps_p -->|MIProblem Dataclass| solver
    json_p -->|MIProblem Dataclass| solver
    highs_l -->|MIProblem Dataclass| solver
    
    main -->|Triggers Run| solver
    solver <-->|Node queue pushes/pops| node
    
    solver -->|Saves Results| csv_out
    solver -->|Dumps solution.npy & solution.txt| sol_out
```

### Architectural Layers

1. **User Interaction Layer**: Consists of execution dashboards (`main.py`, `main_json.py`), verification utilities (`verify_solution.py`), visualizers (`display_problem.py`), and test harnesses (`test_bb.py`). It manages inputs, sets timeouts, monitors progress, and presents summary metrics.
2. **Input Processing Layer**: Responsible for parsing problems.
   - [mps_parser.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/src/mps_parser.py) decompresses `.mps.gz` archives in memory, parses row/column bounds, extracts the constraint matrices, and infers variable types.
   - [json_parser.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/src/json_parser.py) decodes lightweight problems formatted as JSON.
   - Both return an uniform [MIProblem](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/src/mps_parser.py#L13) container.
3. **Computation Layer**: The core solver mechanism.
   - [BranchAndBoundSolver](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/src/bb_algorithm.py#L15) manages the branch-and-bound loop, node pruning, branching selection, and search statistics.
   - [BBNode](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/src/bb_node.py#L9) encapsulates subproblems (bounds matrices and fractional solutions).
   - [NodeQueue](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/src/bb_node.py#L53) operates the search agenda. It supports Best-First Search (BFS) and Depth-First Search (DFS) switching dynamically.
4. **Storage Layer**: Writes final statistics to [bb_results.csv](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/results/bb_results.csv) and saves decision variables vectors inside the [solutions/](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/solutions/) directory as NumPy binary files (`.npy`) and text summaries (`.txt`).

---

## 3. Algorithmic Implementation & Core Mechanics

The solver implements a classical Branch-and-Bound algorithm enhanced with advanced selection heuristics, bounds propagation, and primal heuristics.

```mermaid
flowchart TD
    start([Start Solve]) --> root_lp[Solve Root LP Relaxation]
    root_lp --> check_root{Feasible?}
    check_root -- No --> inf([Problem Infeasible])
    check_root -- Yes --> init_q[Initialize Queue and Incumbent = ∞]
    init_q --> check_q{Queue Empty?}
    
    check_q -- Yes --> optimal([Return Best Incumbent])
    check_q -- No --> pop_node[Pop Best Node from Priority Queue]
    
    pop_node --> bound_prune{LB >= Incumbent - Tol?}
    bound_prune -- Yes --> prune_bound[Prune by Bound] --> check_q
    
    bound_prune -- No --> heuristic[Run Repair Heuristic]
    heuristic --> check_int{Node Solution Integer Feasible?}
    
    check_int -- Yes --> update_inc[Update Incumbent & Prune Node] --> check_q
    check_int -- No --> find_var[Find Branching Variable]
    
    find_var --> branch_exist{Variable Found?}
    branch_exist -- No --> update_inc
    branch_exist -- Yes --> create_children[Create Down & Up Child Nodes]
    
    create_children --> prop_bounds[Propagate Constraints & Bounds]
    prop_bounds --> solve_child_lp[Solve Child LP Relaxations]
    
    solve_child_lp --> filter_children{Filter & Prune Infeasible/Bound-Exceeded}
    filter_children --> push_q[Push Surviving Children to Queue] --> check_q
```

### Key Mathematical & Algorithmic Components

#### A. LP Relaxations
At each node, the solver solves a continuous Linear Programming (LP) relaxation of the subproblem:
$$\min \{ c^T x \mid A x \le b, A_{eq} x = b_{eq}, l_k \le x \le u_k, x \in \mathbb{R}^n \}$$
This is calculated via `scipy.optimize.milp` by passing the integer variables array as all continuous (zeros vector), effectively isolating the bounding problem.

#### B. Variable Optimization Senses
- **Minimization**: Supported natively.
- **Maximization**: Automatically supported by negating the objective vector $c$ (i.e., $c_{\text{solver}} = -c$). After solver termination, the objective values are negated back to restore original problem alignment.

#### C. Bounds Propagation (Preprocessing/Domain Reduction)
Prior to solving a node's LP, [_propagate_bounds](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/src/bb_algorithm.py#L178) is invoked to filter the search space using constraint rows:
For a constraint $\sum a_j x_j \le b$, the maximum and minimum activity of the row is calculated using current bounds $[l_j, u_j]$. If bounds are inconsistent, or a variable can be tightened to keep the constraint feasible, the bounds are pruned immediately:
$$x_k \le \frac{b - \sum_{j \neq k} \min(a_j x_j)}{a_k} \quad (\text{for } a_k > 0)$$
This domain reduction speeds up convergence by eliminating nodes before invoking the LP solver.

#### D. Branching Variable Selection Strategies
When a solution contains fractional values for integer/binary variables, the solver decides which variable $x_j$ to branch on. The solver uses a hybrid strategy:

1. **Strong Branching** (for depth < `strong_branching_depth`):
   - Selects a small subset of candidate fractional variables (up to `strong_branching_max_candidates`).
   - Solves temporary LP relaxations for both "down" ($x_j \le \lfloor x_j^* \rfloor$) and "up" ($x_j \ge \lceil x_j^* \rceil$) directions.
   - Calculates a branching score:
     $$\text{Score}(x_j) = \min(\Delta_j^-, \Delta_j^+) + 10^{-6} \max(\Delta_j^-, \Delta_j^+)$$
     where $\Delta_j^-$ and $\Delta_j^+$ are the objective degradations in each branch.
   - The variable with the highest score is chosen. The computational cost is offset by the selection of high-quality branching choices at the top of the tree.
2. **Pseudo-cost Branching** (for depth $\ge$ `strong_branching_depth`):
   - Keeps track of historical average objective degradation per unit of fractional change for each variable in the up and down directions ($P_j^-$ and $P_j^+$).
   - Estimates objective degradation at the current node:
     $$\tilde{D}_j^- = P_j^- \cdot (x_j^* - \lfloor x_j^* \rfloor), \quad \tilde{D}_j^+ = P_j^+ \cdot (\lceil x_j^* \rceil - x_j^*)$$
   - Branches on the variable that maximizes the estimated branching score.
3. **Fallback Strategy**:
   - If history is missing, the solver defaults to branching on the **most fractional** variable (closest to $0.5$).

#### E. Search Agenda: Priority Queueing
Nodes are queued in [NodeQueue](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/src/bb_node.py#L53).
- **Best-First Search (BFS)**: Uses a priority queue (`heapq`) sorted by lower bound. BFS selects the node with the lowest lower bound in the entire tree. This strategy minimizes the total number of LP relaxation runs needed to prove optimality.
- **Depth-First Search (DFS)**: Prefers deeper nodes first, which helps quickly locate integer-feasible solutions.

#### F. Primal Heuristics: Repair Heuristic
To improve the upper bound (incumbent) early, the solver implements a **Repair Heuristic** ([try_repair_heuristic](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/src/bb_algorithm.py#L394)):
1. Rounds all fractional variables in the current node solution to their nearest integers.
2. If this rounded solution is constraint-infeasible, the heuristic computes the constraint violations.
3. It runs a greedy loop: identifying variables that have positive coefficients in violated constraints and systematically shifting them (within their bounds) to reduce total constraint violations.
4. If a valid integer-feasible point is found, the global incumbent is updated.

---

## 4. File Guide & Script Reference

Below is a detailed guide to all executable scripts and code modules in this project.

### Executable Command-Line Tools

#### 1. [main.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/main.py)
The central runner for benchmark problems.
- **Usage**: `python main.py`
- **Behavior**:
  - Displays a terminal menu listing all `.mps.gz` files in the `benchmark/` folder.
  - Allows selecting a single instance or multiple instances using ranges (e.g., `1-5`) or commas (e.g., `1,3,10`).
  - Prompts for a time limit (none, 60s, or custom).
  - Initiates solving, updates a live progress bar (`tqdm`), logs progress, and saves solutions.

#### 2. [main_json.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/main_json.py)
Similar to `main.py`, but tailored for lightweight JSON problem definitions.
- **Usage**: `python main_json.py`
- **Behavior**:
  - Looks for `.json` files in the `json/` directory.
  - Runs the solver on selected JSON instances.

#### 3. [display_problem.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/display_problem.py)
Formulation extractor and mathematical formatter.
- **Usage**: `python display_problem.py`
- **Behavior**:
  - Prompts the user to select an MPS file.
  - Parses the file and prints the full objective function, constraint coefficients, bounds, and variable types to the terminal.
  - Ideal for reviewing small to medium instances.

#### 4. [verify_solution.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/verify_solution.py)
Independent validation script.
- **Usage**: `python verify_solution.py`
- **Behavior**:
  - Prompts the user to select a text solution file from the `solutions/` directory.
  - Finds the corresponding `.mps.gz` in `benchmark/`.
  - Reconstructs the solution vector and verifies that every constraint and variable bound is satisfied within a numerical tolerance ($10^{-5}$).

#### 5. [test_bb.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/test_bb.py)
A lightweight testing script.
- **Usage**: `python test_bb.py`
- **Behavior**:
  - Automatically loads the first benchmark instance from the `benchmark/` folder.
  - Performs a test run with a 60-second time limit to verify that dependencies are correctly configured.

---

### Core Source Code Package (`src/`)

- **[__init__.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/src/__init__.py)**: Exposes core classes like `BranchAndBoundSolver`, `BBNode`, and `NodeQueue` to simplify imports.
- **[bb_algorithm.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/src/bb_algorithm.py)**: Contains the main solver loop. Manages tree search statistics, pseudocost updates, strong branching evaluations, heuristics, and bounds propagation.
- **[bb_node.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/src/bb_node.py)**: Defines `BBNode` (storing upper/lower bounds, current variable bounds, and relaxation solutions) and `NodeQueue` (supporting BFS/DFS).
- **[mps_parser.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/src/mps_parser.py)**: A pure Python parser for `.mps.gz` files. It parses ROWS, COLUMNS, RHS, and BOUNDS blocks, recognizes integer markers (`INTORG`/`INTEND`), and handles sparsity by constructing SciPy compressed sparse row (`csr_matrix`) matrices.
- **[json_parser.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/src/json_parser.py)**: Parses custom JSON structures and handles sense conversions (negating maximizations).
- **[mps_loader.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo_preadvanced/src/mps_loader.py)**: An alternative loader that interfaces with `highspy`. It is useful if you have the HiGHS C++ libraries installed.

---

## 5. HPC Running & Scaling Guide

Because MIP problems are NP-hard, solving large instances requires significant computing power. The modular design of this solver makes it suitable for deployment on High-Performance Computing (HPC) clusters.

### Environment Setup

Create and configure a virtual environment on the cluster login node:

```bash
# Load a python module (varies by cluster)
module load python/3.10

# Create virtual environment
python -m venv venv_bb
source venv_bb/bin/activate

# Install required dependencies
pip install --upgrade pip
pip install numpy scipy tqdm openpyxl
```

### Running on SLURM Clusters

SLURM is a common job scheduler on modern HPC installations. Below are template files for job submissions.

#### Job Template for a Single Instance (`run_single.sbatch`)
Create this script to run a single target instance:

```bash
#!/bin/bash
#SBATCH --job-name=bb_single
#SBATCH --output=logs/bb_solve_%j.out
#SBATCH --error=logs/bb_solve_%j.err
#SBATCH --time=02:00:00               # Walltime limit (2 hours)
#SBATCH --nodes=1                     # Request 1 node
#SBATCH --ntasks-per-node=1           # 1 Task
#SBATCH --cpus-per-task=4             # 4 CPUs for SciPy multi-threaded BLAS/LAPACK operations
#SBATCH --mem=8G                      # Memory allocation

# Activate environment
source venv_bb/bin/activate

# Run the python script in non-interactive batch mode
# (Redirect input to automate selection or modify main.py to accept arguments)
# Here we run a command using python directly on a specific file:
python -c "
from pathlib import Path
import sys
sys.path.insert(0, 'src')
from src.mps_parser import parse_mps_gz
from src.bb_algorithm import BranchAndBoundSolver

problem = parse_mps_gz('benchmark/gen-ip002.mps.gz')
solver = BranchAndBoundSolver(problem, verbose=True)
incumbent, solution, gap, nodes, runtime = solver.solve(time_limit=7200)
"
```

Submit this job using:
```bash
sbatch run_single.sbatch
```

#### Parallel Scaling via SLURM Job Arrays (`run_batch_array.sbatch`)
The repository contains 243 benchmark files. We can use a **SLURM Job Array** to run these benchmarks in parallel. This runs each benchmark instance on a separate cluster core concurrently.

```bash
#!/bin/bash
#SBATCH --job-name=bb_benchmark_array
#SBATCH --output=logs/array_job_%A_%a.out
#SBATCH --error=logs/array_job_%A_%a.err
#SBATCH --array=0-242                  # Array indices matching the 243 benchmark files
#SBATCH --time=01:00:00               # 1 hour limit per file
#SBATCH --cpus-per-task=2             # 2 CPUs per solver task
#SBATCH --mem=4G                      # 4GB RAM per solver task

# Activate environment
source venv_bb/bin/activate

# Gather all benchmark files into a bash array
FILES=(benchmark/*.mps.gz)

# Select the file corresponding to this array index
CURRENT_FILE=${FILES[$SLURM_ARRAY_TASK_ID]}

echo "Running Branch-and-Bound Solver on index $SLURM_ARRAY_TASK_ID: $CURRENT_FILE"

# Solve the instance using python
python -c "
import sys
from pathlib import Path
sys.path.insert(0, 'src')
from src.mps_parser import parse_mps_gz
from src.bb_algorithm import BranchAndBoundSolver
import numpy as np

instance_path = Path('$CURRENT_FILE')
solutions_dir = Path('solutions')
solutions_dir.mkdir(exist_ok=True)

try:
    print(f'Loading {instance_path.name}')
    problem = parse_mps_gz(str(instance_path))
    solver = BranchAndBoundSolver(problem, verbose=True)
    incumbent, solution, gap, nodes, runtime = solver.solve(time_limit=3600)
    
    # Save text solution
    txt_file = solutions_dir / f'{instance_path.stem}_solution.txt'
    with open(txt_file, 'w') as f:
        f.write(f'Instance: {instance_path.stem}\n')
        f.write(f'Optimal Solution: {incumbent:.6f}\n')
        f.write(f'Gap: {gap:.2f}%\n')
        f.write(f'Total Nodes Explored: {nodes}\n')
        f.write(f'Total Time: {runtime:.2f}s\n')
    print('Completed successfully.')
except Exception as e:
    print(f'Error during solve: {e}')
"
```

Submit this parallel array job using:
```bash
sbatch run_batch_array.sbatch
```

---

### Running on PBS/Torque Clusters

If your cluster uses PBS/Torque instead of SLURM, use the script below:

#### PBS Job Script (`run_bb.pbs`)
```bash
#PBS -N bb_pbs_job
#PBS -o logs/bb_job.out
#PBS -e logs/bb_job.err
#PBS -l nodes=1:ppn=4
#PBS -l mem=8gb
#PBS -l walltime=02:00:00

# Navigate to working directory
cd $PBS_O_WORKDIR

# Activate environment
source venv_bb/bin/activate

# Execute solve task
python -c "
import sys
sys.path.insert(0, 'src')
from src.mps_parser import parse_mps_gz
from src.bb_algorithm import BranchAndBoundSolver
problem = parse_mps_gz('benchmark/gen-ip002.mps.gz')
solver = BranchAndBoundSolver(problem, verbose=True)
solver.solve(time_limit=7200)
"
```

Submit this PBS job using:
```bash
qsub run_bb.pbs
```

---

## 6. Verification & Validation Utilities

The repository includes verification tools to ensure that computed optimal vectors are mathematically correct.

### Verification Workflow

```
Solve Phase (main.py)  ──► Saves solution file (*_solution.txt)
                                       │
                                       ▼
Verification Phase ────────► Run verify_solution.py
                                       │
                                       ├─ Checks col_bounds (lower_bound <= value <= upper_bound)
                                       ├─ Computes Ax matrix product
                                       └─ Validates b_lower <= Ax <= b_upper
```

To run a verification:
1. Complete a solve run. For example, select `small_integer_milp_min.mps.gz` from the benchmark list.
2. Run the verification script:
   ```bash
   python verify_solution.py
   ```
3. Enter the number corresponding to `small_integer_milp_min_solution.txt`.
4. The utility will print out the row-by-row matrix product calculation ($A \times x$), checking if variable boundaries and constraint limits are satisfied within tolerance:
   ```
   ================================================================================
   VARIABLE BOUNDS VERIFICATION
   ================================================================================
   x[0]: 0.0000000000 <= 1.0000000000 <= 1.0000000000  ✓ OK
   x[1]: 0.0000000000 <= 2.0000000000 <= 4.0000000000  ✓ OK
   
   ================================================================================
   CONSTRAINT VERIFICATION
   ================================================================================
   C0: -∞ <= 5.0000000000 <= 6.0000000000  ✓ OK
   C1: 3.0000000000 <= 3.0000000000 <= 3.0000000000  ✓ OK
   
   ================================================================================
   VERIFICATION RESULT
   ================================================================================
   ✓ SOLUTION IS VALID
     All variable bounds are satisfied
     All constraints are satisfied
   ```

---

*This concludes the documentation of the Branch-and-Bound algorithm program directory.*
