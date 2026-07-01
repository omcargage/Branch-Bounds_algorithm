#!/bin/bash
# ==============================================================================
# SLURM Submission Script for Parallel Branch-and-Bound Solver
# ==============================================================================
#
# Submit using: sbatch submit_job.sh
# Check status using: squeue -u $USER
# Cancel job using: scancel <job_id>
#
# ==============================================================================

# SBATCH Directives
# ------------------------------------------------------------------------------
#SBATCH --job-name=bnb_parallel        # Name of job
#SBATCH --partition=short             # Partition: short (6h), medium (48h), long (168h), smp
#SBATCH --nodes=1                      # Number of compute nodes requested
#SBATCH --ntasks-per-node=48           # Tasks (processes) per node (standard node has 48 physical cores)
#SBATCH --cpus-per-task=1              # Number of CPU cores per process (MPI processes are single-threaded)
#SBATCH --time=06:00:00                # Runtime limit (HH:MM:SS)
#SBATCH --output=bnb_parallel_%j.out   # Redirect stdout to this file (%j replaces with Job ID)
#SBATCH --error=bnb_parallel_%j.err    # Redirect stderr to this file

# Print environment diagnostic info
# ------------------------------------------------------------------------------
echo "========================================================================"
echo "Starting job: $SLURM_JOB_NAME (ID: $SLURM_JOB_ID)"
echo "Ranks (processes) requested: $SLURM_NTASKS"
echo "Nodes allocated: $SLURM_JOB_NODELIST"
echo "Start time: $(date)"
echo "========================================================================"
echo ""

# Load Cluster Software Modules
# ------------------------------------------------------------------------------
# Adjust module names based on OpenHPC / toolchain configuration:
echo "Loading OpenMPI and Python compiler suite..."
module purge
module load gnu12                    # Load GCC 12 toolchain
module load openmpi4                 # Load OpenMPI library
module load Python/3.10.15           # Load Python 3.10.15
module list                          # Print active modules
echo ""

# Activate Virtual Environment
# ------------------------------------------------------------------------------
echo "Activating virtual environment 'viren'..."
PROJECT_DIR="$SLURM_SUBMIT_DIR"
source "$PROJECT_DIR/viren/bin/activate"
echo "Python location: $(which python)"
echo "Python version: $(python --version)"
echo "Pip list inside job:"
pip list
echo "MPI4Py package verification:"
"$PROJECT_DIR/viren/bin/python" -c "from mpi4py import MPI; print('mpi4py initialized successfully. Rank:', MPI.COMM_WORLD.Get_rank(), 'Size:', MPI.COMM_WORLD.Get_size())"
echo ""

# Define Solving Instance
# ------------------------------------------------------------------------------
# Define the input problem path. Example uses a quick test instance:
INSTANCE="benchmark/gen-ip054.mps.gz"

# Run the Solver via MPI
# ------------------------------------------------------------------------------
echo "Executing parallel solve..."
echo "Command: mpirun python main_mpi.py --instance $INSTANCE"
echo "------------------------------------------------------------------------"

mpirun -x PATH -x LD_LIBRARY_PATH "$PROJECT_DIR/viren/bin/python" "$PROJECT_DIR/main_mpi.py" \
    --instance "$PROJECT_DIR/$INSTANCE"

# Completion
# ------------------------------------------------------------------------------
echo "------------------------------------------------------------------------"
echo "Job finished at: $(date)"
echo "========================================================================"
