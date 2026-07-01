# Branch-Bounds_algorithm

A high-performance repository containing both **Serial** and **Parallel (MPI-distributed)** implementations of a Mixed-Integer Linear Programming (MILP) solver utilizing the Branch-and-Bound (B&B) algorithm in Python.

---

## 📂 Repository Structure

The repository is organized into two main folders, each containing its own `requirements.txt` file, directory guide, and architectural specifications:

```text
Branch-Bounds_algorithm/
├── Serial_solver/
│   ├── benchmark/           # Contains pre-packaged MILP test instances
│   ├── src/                 # Serial solver engine, queues, and loaders
│   ├── main.py              # Interactive runner script
│   ├── requirements.txt     # Serial solver package dependencies
│   └── README.md            # Detailed serial architecture & guide
│
└── Parallel_solver/
    ├── src/                 # Parallel MPI communication, work stealing, & logging
    ├── main_mpi.py          # Parallel non-interactive runner
    ├── submit_job.sh        # Slurm job scheduler script for HPC clusters
    ├── requirements.txt     # Parallel solver package dependencies
    └── README.md            # Detailed parallel/HPC architecture & guide
```

Benchmark Instances
MIPLIB Test Set: Pre-packaged .mps.gz benchmark problems are located in the Serial_solver/benchmark/ directory.
Running on the Parallel Solver: To run these benchmarks on the parallel solver, simply copy the files from Serial_solver/benchmark/ and paste them into a folder named benchmark/ in the Parallel_solver/ directory.
Alternatively, you can download any official benchmark instance directly from the MIPLIB Official Website and paste it into the parallel solver's benchmark/ folder.
🚀 Getting Started
1. Running the Serial Solver (Local Single-Core)
The serial solver features an interactive menu allowing you to choose instances and time limits dynamically.

bash
cd Serial_solver
pip install -r requirements.txt
python main.py
2. Running the Parallel Solver (Distributed MPI)
The parallel solver utilizes mpi4py to run asynchronously across multiple cores or servers. It features dynamic work stealing and Dijkstra's token ring termination.

Local Parallel Execution:

bash
cd Parallel_solver
pip install -r requirements.txt
mpirun -n <num_cores> python main_mpi.py --instance benchmark/<instance_name>.mps.gz
HPC Cluster (Slurm) Execution:

bash
cd Parallel_solver
# Make sure to install requirements in your virtualenv (see Parallel_solver/README.md)
sbatch submit_job.sh
🛠️ Package Dependencies
Each folder has its own isolated package requirements:

Serial Solver: Needs numpy, scipy, and tqdm.
Parallel Solver: Needs the serial dependencies plus mpi4py compiled against your system/cluster MPI environment (e.g., OpenMPI/MPICH).
📖 Architectural Details
For specific implementations, file guide walkthroughs, load balancing mechanics (random work stealing), and token ring termination logic, refer to the README.md documents inside the respective Serial_solver/ and Parallel_solver/ folders.
