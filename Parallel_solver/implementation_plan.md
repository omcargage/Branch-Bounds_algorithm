# Implementation Plan: Distributed-Memory Parallel Branch-and-Bound Solver (MPI)

This plan outlines the architecture, stages, and proposed file changes for parallelizing your serial Branch-and-Bound (B&B) solver using the Message Passing Interface (MPI) via `mpi4py`. It is tailored for your university HPC cluster (InfiniBand network, SLURM scheduler, Intel Xeon CPU nodes).

---

## Goal Description
Convert the sequential Branch-and-Bound solver into a distributed-memory parallel solver using **exploratory decomposition** and **message passing** (MPI). This will allow the solver to utilize multiple HPC nodes (up to 480 physical CPU cores) simultaneously, reducing runtime for hard optimization instances.

---

## User Review Required

> [!IMPORTANT]
> **Architecture Selection: Master-Worker vs. Peer-to-Peer (P2P) Work Stealing**
> We must choose between two distributed programming models:
> 
> *   **Option A: Master-Worker Model (Centralized Queue)**
>     *   *How it works*: Rank 0 maintains the global `NodeQueue` and manages the incumbent. Other ranks (1 to $P-1$) request a node from Rank 0, run LP solving, branch, and send child nodes or new incumbents back to Rank 0.
>     *   *Pros*: Simple termination detection, easy load balancing.
>     *   *Cons*: Rank 0 becomes a communication bottleneck at large scale (e.g., >48 processes).
> 
> *   **Option B: Peer-to-Peer Work Stealing Model (Decentralized Queues) - (Recommended)**
>     *   *How it works*: Every rank starts with a subset of nodes in its own local `NodeQueue`. Each rank executes the standard B&B loop. When a rank's queue is empty, it sends an asynchronous "steal request" to another random rank. New incumbents are broadcast immediately.
>     *   *Pros*: Highly scalable across hundreds of CPU cores; no single bottleneck.
>     *   *Cons*: Complex load balancing and termination detection (requires Dijkstra's token-based or weight-sharing algorithm).
>
> *Please review and confirm which model you prefer to pursue. Option B (P2P Work Stealing) matches the exploratory decomposition and weight-sharing details listed in your `ParallelBnBPlan.md`.*

> [!WARNING]
> **`mpi4py` Installation on the Cluster**
> The cluster environment runs OpenMPI. We will need to verify if `mpi4py` is installed in your python environment (`viren`). If not, we will need to install it via `pip install mpi4py` or load it from a cluster module.

---

## Open Questions

> [!NOTE]
> 1. **Initial Split Depth**: How should the root node search tree be initially decomposed?
>    * *Suggestion*: Let Rank 0 solve the LP relaxation and run a serial B&B up to a certain depth (e.g., until there are at least $P$ or $2P$ active leaf nodes in the queue), then distribute these leaf nodes round-robin to all ranks to bootstrap the parallel search.
> 2. **Sharing Frequencies**: How frequently should workers check for incoming MPI messages (e.g., check for a new global incumbent or steal request)?
>    * *Suggestion*: Checking every single node iteration might add communication latency. We should check every $N$ nodes (e.g., $N = 10$ or $50$).

---

## Proposed Changes

### Core Package (`src/`)

#### [NEW] [mpi_solver.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/src/mpi_solver.py)
Create a new solver class `MPIBranchAndBoundSolver` that coordinates MPI communications.
*   Uses `mpi4py.MPI` communicator (`COMM_WORLD`).
*   **Rank 0 Bootstrapping**: Performs initial search tree partition.
*   **Message Loop Handler**: Listens for non-blocking (`Iprobe`/`Irecv`) messages:
    *   `INCUMBENT_BROADCAST`: Update local incumbent constraint value.
    *   `STEAL_REQUEST`: Send local nodes to a starving rank.
    *   `STEAL_RESPONSE`: Receive nodes and add them to the local `NodeQueue`.
    *   `TERMINATION`: Signal to stop search.
*   **Termination Detection**: Implements Dijkstra's dual-pass ring token algorithm or weight-based termination tracking.

#### [MODIFY] [bb_node.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/src/bb_node.py)
*   Ensure `BBNode` and `BoundChange` are fully serializable via Python's `pickle` (since `mpi4py` uses pickle to transmit custom objects during `send` and `recv`).
*   Add a serialization validation helper.

#### [MODIFY] [bb_algorithm.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/src/bb_algorithm.py)
*   Refactor the main `solve` loop to expose a single-step or multi-step execution hook (e.g., `solve_step()`), allowing the `MPIBranchAndBoundSolver` to interleave search steps with MPI message checking.

---

### Execution & Scripts

#### [NEW] [main_mpi.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/main_mpi.py)
Create the entry point script for MPI executions:
*   Initializes MPI environment.
*   Parses command-line arguments (problem files, time limits, node parameters).
*   Logs rank-specific progress and compiles final timing/scaling metrics on Rank 0.

#### [NEW] [submit_job.sh](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/submit_job.sh)
Create a SLURM job submission script template:
```bash
#!/bin/bash
#SBATCH --job-name=bb_mpi
#SBATCH --partition=short
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=48
#SBATCH --time=00:30:00
#SBATCH --output=bb_mpi_%j.log

module load openmpi
source ./viren/bin/activate
mpirun python main_mpi.py --instance benchmark/30n20b8.mps.gz --time-limit 1800
```

---

## Verification Plan

### Automated Tests
*   **Local MPI Verification**:
    Run a local multi-process execution with 2 or 4 ranks to test logic correctness:
    ```bash
    mpiexec -n 4 python main_mpi.py --instance benchmark/gen-ip002.mps.gz --time-limit 60
    ```
*   **Comparison Verification**:
    Ensure the objective value found by the MPI solver matches the serial solver's objective for small test instances (e.g., `gen-ip002.mps.gz` or `small_integer_milp_min.mps.gz`).

### Manual Verification
*   Deploy to HPC cluster, run under SLURM, and analyze scaling efficiency:
    *   Compare runtime on 1, 2, 4 nodes (48, 96, 192 tasks).
    *   Compute parallel speedup $S(p) = T(1) / T(p)$ and efficiency $E(p) = S(p)/p$.
