# Parallel Branch-and-Bound Solver

A high-performance, distributed-memory Parallel Branch-and-Bound (B&B) solver written in Python using MPI (`mpi4py`) and SciPy to solve Mixed-Integer Linear Programming (MILP) problems.

The solver runs asynchronously on compute clusters (HPC) or multi-core local machines, utilizing a custom dynamic work-stealing mechanism for load balancing and Dijkstra's token ring algorithm for termination detection.

---

## Core Features

* **Exploratory Decomposition**: Processes explore separate subtrees of the branch-and-bound tree concurrently.
* **Dynamic Load Balancing**: Starving processes dynamically steal subtrees from busy processes using a random polling policy.
* **Dijkstra's Token Ring Termination**: Robust distributed termination protocol that detects when all processes are idle and no messages are in transit.
* **Asynchronous incumbent broadcasts**: Prunes search trees globally when a rank finds a better integer solution.
* **Progress Logging**: Clean, aggregated progress logs reporting total nodes processed, global lower bounds, incumbents, and solve speeds in real time.
* **Multiple Branching Rules**: Supports pseudo-cost branching and reliability branching for efficient search.

---

## Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone <https://github.com/omcargage/Branch-Bounds_algorithm>
   cd Branch_Bound_algo
   ```

2. **Install Python Dependencies**:
   It is recommended to use a virtual environment:
   ```bash
   python3 -m venv viren
   source viren/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   *Note: If running in parallel, ensure you have loaded your cluster's MPI module (e.g., `openmpi`) before installing `mpi4py` so it compiles correctly.*

---

## Running the Solver

### 1. Serial (Single-core) Execution
Run the interactive script to select an instance and time limit:
```bash
python main.py
```

### 2. Parallel (MPI) Execution
Run the parallel solver using `mpirun` or `mpiexec`:
```bash
mpirun -n <num_processes> python main_mpi.py --instance benchmark/gen-ip054.mps.gz
```

### 3. Running on HPC Cluster (Slurm)
Submit the job script to the Slurm queue manager:
```bash
sbatch submit_job.sh
```

---

## Project Structure

```
├── benchmark/                    # Directory containing MILP problem instances (.mps.gz)
├── results/                      # Saved stats CSV files
├── solutions/                    # Optimal solution txt and numpy vector files
├── src/                          # Core source code
│   ├── bb_algorithm.py           # Serial Branch-and-Bound engine
│   ├── bb_node.py                # Search node and priority queue structures
│   ├── mpi_solver.py             # Parallel MPI solver execution and communication
│   ├── mps_loader.py             # MILP problem structures (MIProblem)
│   └── mps_parser.py             # Parser for compressed .mps.gz files
├── main.py                       # Serial interactive runner
├── main_mpi.py                   # Parallel non-interactive runner
├── requirements.txt              # Project package list
├── submit_job.sh                 # Slurm submit job script
└── Parallel_BnB_Documentation.md # Detailed technical documentation
```

---

## Documentation

For an in-depth breakdown of the architecture, work-stealing heuristics, termination detection mathematics, and specific cluster deployment settings, please refer to:
* **[Parallel_BnB_Documentation.md](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/Parallel_BnB_Documentation.md)**
