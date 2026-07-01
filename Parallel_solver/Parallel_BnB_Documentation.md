# Parallel Branch-and-Bound Solver: Technical Documentation

This document provides a comprehensive overview of the architecture, communication model, load-balancing techniques, termination detection algorithm, and HPC execution steps for the Parallel Branch-and-Bound (B&B) Solver.

---

## Project Directory & File Guide

Below is an overview of all key source files and scripts in this project, explaining their purpose and responsibilities:

### Root Directory Scripts
* **[main.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/main.py)**: The interactive runner script for the serial (single-core) solver. It lists available `.mps.gz` benchmarks, prompts the user to select an instance and time limit, prints search statistics, and writes solutions to disk.
* **[main_mpi.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/main_mpi.py)**: The non-interactive runner script for parallel MPI execution. It accepts command-line arguments, instantiates the MPI solver on all ranks, and handles aggregated solution saving on Rank 0.
* **[submit_job.sh](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/submit_job.sh)**: A SLURM bash batch submission script. It handles module loading, virtual environment activation, CPU/node allocation directives, and launches the MPI parallel run on the cluster compute nodes.
* **[ParallelBnBPlan.md](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/ParallelBnBPlan.md)**: Conceptual outlines and research strategies for the parallel decomposition algorithm.

### Core Source Directory (`src/`)
* **[src/mpi_solver.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/src/mpi_solver.py)**: The parallel coordinator and worker logic. It implements the root bootstrapping phase, the cooperative search loop, Dijkstra's token passing, random-polling work stealing, and asynchronous progress reporting.
* **[src/bb_algorithm.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/src/bb_algorithm.py)**: The core serial Branch-and-Bound algorithm engine. It implements the `BranchAndBoundSolver` class, handles LP relaxations via SciPy or HiGHS, prunes nodes by bounds/infeasibility, and manages pseudo-cost and reliability branching variable selection.
* **[src/bb_node.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/src/bb_node.py)**: Contains the data structures. It defines the search node (`BBNode`), cached branching results (`StrongBranchResult`), and the priority queue (`NodeQueue`) that supports depth-first (LIFO) and best-first (heap-based) search.
* **[src/mps_loader.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/src/mps_loader.py)**: Defines the `MIProblem` class, which holds problem instance coefficients, constraint matrices, variable types (integer vs. continuous), bounds, and objective sense.
* **[src/mps_parser.py](file:///d:/FLAME_UG/UG3/AU_SIP/Branch_Bound_algo/src/mps_parser.py)**: A helper parser that reads compressed `.mps.gz` files and constructs the sparse matrices needed by the loaders and LP solvers.

---

## 1. Architectural Plan & Overview

The solver is designed for **distributed-memory architectures** using a **Message Passing Interface (MPI)** model via `mpi4py`. It distributes the exploration of a Mixed-Integer Linear Programming (MILP) branch-and-bound search tree across multiple independent compute nodes and CPU cores.

### Core Design Philosophy:
* **Decomposition**: Exploratory decomposition where different processors explore different subtrees of the global branch-and-bound search tree simultaneously.
* **Asynchronous Execution**: Ranks run asynchronously. There are no global synchronization barriers during the search, maximizing CPU utilization.
* **Distributed State**: Each worker rank maintains its own local priority queue of active subtrees (`NodeQueue`), its own local count of explored nodes, and its own local lower bound.
* **Cooperative Bound Sharing**: The global upper bound (incumbent) is shared asynchronously using non-blocking broadcasts to prune subtrees globally.

```mermaid
graph TD
    subgraph Cluster Nodes
        R0[Rank 0: Coordinator] <-->|MPI P2P Messages| R1[Rank 1: Worker]
        R0 <-->|MPI P2P Messages| R2[Rank 2: Worker]
        R1 <-->|Work Stealing| R2
    end
    
    subgraph Rank 0 Flow
        R0 -->|1. Bootstrap| BS[Sequential BFS to 2P Nodes]
        BS -->|2. Split| Dist[Round-Robin Distribute]
        Dist -->|3. Search Loop| SL0[Cooperative Search Loop]
    end
    
    subgraph Rank 1 Flow
        R1 -->|1. Receive Initial Work| SL1[Cooperative Search Loop]
        SL1 -->|2. Queue Empty?| WS[Random Work Stealing]
    end
```

---

## 2. Core Algorithmic Components

### A. Root Bootstrapping & Tree Partitioning
At startup, the tree consists of only one node (the root relaxation). We cannot distribute a single node directly to $P$ processors. To solve this, **Rank 0 runs a sequential Bootstrap Phase**:
1. Rank 0 solves the root LP relaxation.
2. It performs sequential Best-First search steps, branching nodes until the local queue size reaches a target of $2P$ nodes (where $P$ is the number of MPI processes), or a maximum step limit is reached (500 steps).
   * *Capping the steps prevents Rank 0 from running the entire search sequentially if the tree is very narrow.*
3. If the queue is empty after bootstrap, the problem was solved completely at the root. Rank 0 terminates the job immediately.
4. Otherwise, Rank 0 distributes the accumulated subtrees **round-robin** to all processes via a `TAG_STEAL_RESPONSE` message. Ranks that receive no nodes start in an idle state.
5. All processes synchronise at an `MPI Barrier` and enter the primary cooperative search loop.

### B. Dynamic Load Balancing (Random Polling Work Stealing)
Because some subtrees are solved much faster than others, processors will experience load imbalance. To resolve this, the solver implements **Asynchronous Work Stealing**:
* When a process's local queue becomes empty, it transitions to a **starving** state.
* It randomly selects another rank (the target) and sends a non-blocking `TAG_STEAL_REQUEST`.
* When a rank receives a steal request:
  * If its queue size is $\le 1$, it rejects the request by sending back `None`.
  * If its queue has multiple nodes, it extracts up to 5 nodes.
    * **DFS Queue**: It extracts nodes from the *bottom* of the stack (shallowest nodes). These represent larger subtrees, providing the thief with substantial work.
    * **Best-First Queue**: It extracts the *least promising* nodes (largest lower bounds), keeping the best bounds local to preserve search quality.
  * It sends the extracted nodes to the requester via a `TAG_STEAL_RESPONSE`.
* If a request is rejected, the thief increments its `steal_attempts` and polls another random target. If it fails to steal after $2P$ attempts, it transitions to an **idle** state.

### C. Dijkstra's Token Ring Termination Detection
In a distributed-memory system, we must reliably detect when:
1. All local queues are empty (all processes are idle).
2. No work packages (steal responses) are currently in transit in the network.

We use **Dijkstra's Token Ring Algorithm** (weight/color-sharing token pass):
* Ranks are organized in a logical ring ($0 \rightarrow 1 \rightarrow \dots \rightarrow P-1 \rightarrow 0$).
* Ranks and the token have a color: `white` or `black`. Ranks start as `white`.
* **Rules**:
  1. If Rank $i$ sends a work node to Rank $j$ where $i > j$ (sending work backward against the token flow), Rank $i$ must paint itself `black`.
  2. Rank 0 initiates a `white` token.
  3. When an idle rank has the token:
     * Ranks 1 to $P-1$ pass the token to the next rank. The token is painted `black` if the rank itself is `black` or if the incoming token was `black`. The rank then resets its own color to `white`.
     * Rank 0 receives the token. If Rank 0 is `white` and the token is `white`, **global termination is confirmed**. Rank 0 sends a `TAG_TERMINATE` message to all ranks.
     * If the token is `black`, Rank 0 resets it to `white` and starts a new token loop.

### D. Asynchronous Progress Tracking
To display search progress without slowing down workers:
* Every 2 seconds or 200 explored nodes, each worker rank sends its local search statistics `(local_nodes_count, local_queue_size, local_lower_bound)` to Rank 0 via a non-blocking send (`TAG_PROGRESS`).
* Rank 0 reads these messages asynchronously, updates its internal stats table, and prints a formatted log line every 5 seconds:
  ```
  Nodes:  3187325 | LB:    6802.43 | UB:    6840.97 | Gap:   0.57% | Q: 638795 | Time: 00:13:08 | Speed:  4043.4 nodes/s
  ```
  * **Nodes**: Sum of all nodes processed by all ranks.
  * **LB**: Global lower bound (minimum lower bound of all active nodes across all queues).
  * **UB**: Best incumbent objective value found globally.
  * **Gap**: Relative gap between global LB and UB.
  * **Q**: Sum of active nodes remaining in all queues.
  * **Speed**: Consolidated node throughput per second.

---

## 4. Communication Model (MPI Message Tags)

Ranks communicate using point-to-point non-blocking MPI calls (`Iprobe`, `isend`, `recv`). The following tags define message semantics:

| Tag Name | ID | Purpose | Payload |
| :--- | :---: | :--- | :--- |
| `TAG_INCUMBENT` | 1 | Broadcasts a newly found integer-feasible solution. | `(objective_value, solution_vector)` |
| `TAG_STEAL_REQUEST` | 2 | Sent by starving ranks to request subtrees. | `None` |
| `TAG_STEAL_RESPONSE` | 3 | Sent in response to a steal request or bootstrap split. | `List[BBNode]` or `None` |
| `TAG_TOKEN` | 4 | Dijkstra token passed along the ring. | `(token_color, weight)` |
| `TAG_TERMINATE` | 5 | Sent by Rank 0 to trigger solver shutdown. | `None` |
| `TAG_PROGRESS` | 6 | Sent by workers to Rank 0 for aggregated logging. | `(nodes_explored, queue_size, min_bound)` |

---

## 5. HPC Execution Guide

Follow these steps to configure and run the parallel solver on your university's HPC cluster using Slurm and MobaXterm.

### Step 1: Transfer Code to the HPC
1. Connect to the HPC in **MobaXterm**.
2. Locate the left-hand **SFTP file browser** panel.
3. Drag your local `Branch_Bound_algo` folder and drop it into your HPC home directory (`~/`).
4. **Important**: Inside the directory on the HPC, make sure to delete the Windows-compiled virtual environment if it was copied:
   ```bash
   rm -rf ~/Branch_Bound_algo/viren
   ```

### Step 2: Set up the Python Environment on the HPC
Run these commands in your MobaXterm SSH terminal to load the cluster compilers and build a Linux-compatible virtual environment:
```bash
cd ~/Branch_Bound_algo

# 1. Load correct compiler, MPI, and Python modules
module purge
module load gnu12                    # Load GCC 12 toolchain
module load openmpi4                 # Load OpenMPI library
module load Python/3.10.15           # Load Python 3.10.15 module

# 2. Create the virtual environment
python3 -m venv viren

# 3. Activate the environment
source viren/bin/activate

# 4. Install dependencies (compiled against the cluster OpenMPI library)
pip install --upgrade pip
pip install numpy scipy tqdm mpi4py
```

### Step 3: Configure `submit_job.sh`
Open `submit_job.sh` in the MobaXterm editor. Make sure your directives match your cluster resources:
```bash
#SBATCH --partition=short             # Make sure this queue exists on your cluster (run 'sinfo' to check)
#SBATCH --nodes=1                      # Number of compute nodes (1)
#SBATCH --ntasks-per-node=48           # Number of MPI ranks (e.g. 48 for 48 physical CPU cores)
#SBATCH --cpus-per-task=1              # Keep at 1 (MPI processes are single-threaded)
#SBATCH --time=06:00:00                # Job walltime (6 hours)
```

Verify that the problem instance you want to solve is set correctly (e.g., Line 59):
```bash
INSTANCE="benchmark/markshare_4_0.mps.gz"
```

### Step 4: Submit and Monitor the Job
1. **Submit to Slurm**:
   ```bash
   sbatch submit_job.sh
   ```
2. **Check Queue Status**:
   ```bash
   squeue -u $USER
   ```
3. **Monitor Live Console Prints**:
   ```bash
   tail -f bnb_parallel_*.out
   ```
4. **Check for Errors**:
   ```bash
   cat bnb_parallel_*.err
   ```
5. **Cancel a Job**:
   ```bash
   scancel <job_id>
   ```
