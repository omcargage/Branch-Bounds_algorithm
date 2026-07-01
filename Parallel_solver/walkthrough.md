# Parallel B&B Walkthrough & Execution Guide

We have successfully implemented the distributed-memory parallelized version of your Branch-and-Bound algorithm. This document provides a summary of the changes made and instructs you on how to verify and execute the solver on your local workstation and on your university HPC cluster.

---

## 1. Summary of Changes

### A. Modifying Core Solver (`src/`)
*   **[src/bb_algorithm.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/src/bb_algorithm.py)**: Added the `solve_step` method. This decomposes the solver's monolithic search loop into single-step execution chunks. It pops a node, performs propagation, solves the LP relaxation, updates incumbent status, rounding heuristics, and branches, returning execution control to the calling class after each node. This allows ranks to check for MPI messages between search iterations.
*   **[src/__init__.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/src/__init__.py)**: Exposed the new `MPIBranchAndBoundSolver` on the package level.
*   **[src/mpi_solver.py (New)](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/src/mpi_solver.py)**: Created the parallel solver coordinating class. Features:
    *   **Bootstrap Tree Partitioning**: At start, Rank 0 solves the root relaxation and performs initial search BFS steps locally until the queue contains $2P$ nodes (where $P$ is the number of MPI ranks). It distributes these subproblems round-robin to all other ranks to avoid startup bottlenecks.
    *   **P2P Work Stealing**: Idle ranks choose a random target process and send an asynchronous steal request. The target splits its queue, sending its worst-bound nodes (in best-first mode) or its shallowest nodes (in DFS mode) to the thief, keeping its best nodes locally.
    *   **Incumbent Broadcasts**: Ranks use non-blocking `isend` transfers to immediately notify all other ranks of a newly discovered incumbent objective and solution vector.
    *   **Termination Ring Token**: Implements Dijkstra's token-ring termination detection. An idle rank initiates token passing. If the token completes a full loop returning white and all processes are idle, termination is confirmed, and Rank 0 broadcasts a final termination message.

### B. Runner & Shell Templates
*   **[main_mpi.py (New)](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/main_mpi.py)**: A dedicated command-line runner script for running parallel MPI jobs. Ranks independently load the optimization file locally, launch the parallel solver, and sync via MPI barriers. Rank 0 gathers final timings, node counts, and solution vectors to store them in `solutions/` and `results/`.
*   **[submit_job.sh (New)](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/submit_job.sh)**: A SLURM submission script template equipped to reserve cluster nodes, request processes, load OpenMPI and compiler toolchains, activate your virtual environment, and coordinate parallel execution.

---

## 2. Verification and Execution Guide

### A. Local Workstation Testing
You can test the MPI solver locally (assuming `mpi4py` is installed in your python environment) with 2 or 4 processes using a lightweight benchmark:

```bash
# Run locally with 4 parallel ranks using a fast instance
mpiexec -n 4 python main_mpi.py --instance benchmark/gen-ip002.mps.gz --time-limit 60
```

*Expected Rank 0 Output*:
```
======================================================================
MPI Parallel Branch-and-Bound Solver running...
======================================================================
Problem: gen-ip002
Total MPI Processes (Ranks): 4
Instance File: gen-ip002.mps.gz
Time Limit: 60.00s
======================================================================

Rank 0 initiating Bootstrap tree partitioning across 4 processes...
...
======================================================================
SOLVE COMPLETE
======================================================================
Problem: gen-ip002
Status: Solved
Optimal Solution: -7.000000
Total Nodes Explored (across all ranks): 15
Total Runtime: 0.12s
======================================================================
```

### B. Submitting to the HPC Cluster
To submit the parallel job to the university cluster queue:

1.  Make sure the submit script has execution permissions:
    ```bash
    chmod +x submit_job.sh
    ```
2.  Submit to SLURM:
    ```bash
    sbatch submit_job.sh
    ```
3.  Monitor the status:
    ```bash
    squeue -u $USER
    ```
4.  Inspect the output log after completion:
    ```bash
    cat bnb_parallel_*.out
    ```

---

## 3. Parallel Speedup Evaluation
Once runs are complete, you can compute speedup performance using the saved files:
*   Serial results: `solutions/gen-ip002_solution.txt`
*   Parallel MPI results: `solutions/gen-ip002_mpi_solution.txt`

Compare both files to confirm the objective values are identical, and divide runtime to evaluate efficiency:
$$S(p) = \frac{T_{serial}}{T_{parallel}}$$
