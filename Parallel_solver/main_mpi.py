"""
Main runner script for MPI Parallel Branch-and-Bound solver.
"""

import sys
import os
import argparse
from pathlib import Path
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    from mpi4py import MPI
except ImportError:
    print("Error: mpi4py is required to run this parallel execution script.")
    sys.exit(1)

from src.mps_parser import parse_mps_gz
from src.json_parser import parse_json_problem
from src.mpi_solver import MPIBranchAndBoundSolver


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Parse arguments on all ranks (so they have the same arguments)
    parser = argparse.ArgumentParser(description="MPI Parallel Branch-and-Bound Solver")
    parser.add_argument("--instance", type=str, required=True, help="Path to problem file (.mps.gz or .json)")
    parser.add_argument("--time-limit", type=float, default=None, help="Time limit in seconds")
    args = parser.parse_args()

    instance_path = Path(args.instance)
    if not instance_path.exists():
        if rank == 0:
            print(f"Error: Problem file not found: {args.instance}")
        sys.exit(1)

    # Load problem
    try:
        if instance_path.suffix == '.json':
            problem = parse_json_problem(str(instance_path))
        else:
            problem = parse_mps_gz(str(instance_path))
    except Exception as e:
        if rank == 0:
            print(f"Error parsing file: {e}")
        sys.exit(1)

    if rank == 0:
        print("\n" + "="*70)
        print("MPI Parallel Branch-and-Bound Solver running...")
        print("="*70)
        print(f"Problem: {problem.name}")
        print(f"Total MPI Processes (Ranks): {size}")
        print(f"Instance File: {instance_path.name}")
        if args.time_limit:
            print(f"Time Limit: {args.time_limit:.2f}s")
        else:
            print("Time Limit: NONE")
        print("="*70 + "\n")

    # Sync ranks
    comm.Barrier()

    # Instantiate MPI Solver
    mpi_solver = MPIBranchAndBoundSolver(problem, verbose=True)

    # Run Solver
    incumbent, solution, total_nodes, runtime = mpi_solver.solve(time_limit=args.time_limit)

    # Compile and Output Results on Rank 0
    if rank == 0:
        solutions_dir = Path(__file__).parent / "solutions"
        solutions_dir.mkdir(exist_ok=True)
        results_file = Path(__file__).parent / "results" / "bb_results.csv"
        results_file.parent.mkdir(exist_ok=True)

        print("\n" + "="*70)
        print("SOLVE COMPLETE")
        print("="*70)
        print(f"Problem: {problem.name}")
        if incumbent == float('inf'):
            print("Status: Infeasible / No Feasible Solution Found")
        else:
            print(f"Status: Solved")
            print(f"Optimal Solution: {incumbent:.6f}")
        print(f"Total Nodes Explored (across all ranks): {total_nodes}")
        print(f"Total Runtime: {runtime:.2f}s")
        print("="*70 + "\n")

        # Save solution files
        if incumbent != float('inf'):
            # Save solution array as .npy
            if solution is not None:
                npy_file = solutions_dir / f"{problem.name}_mpi_solution.npy"
                np.save(npy_file, solution)
                print(f"Saved NumPy solution to: {npy_file}")

            # Save human-readable summary text file
            txt_file = solutions_dir / f"{problem.name}_mpi_solution.txt"
            with open(txt_file, 'w') as f:
                f.write(f"Instance: {problem.name}\n")
                f.write(f"Optimal Solution: {incumbent:.6f}\n")
                f.write(f"Total Nodes Explored: {total_nodes}\n")
                f.write(f"Total Time: {runtime:.2f}s\n")
                f.write(f"MPI Processes: {size}\n")
                
                if solution is not None:
                    f.write(f"\n{'='*70}\n")
                    f.write(f"OPTIMAL DECISION VARIABLES\n")
                    f.write(f"{'='*70}\n")
                    for i, value in enumerate(solution):
                        f.write(f"x[{i}] = {value:.10f}\n")
            print(f"Saved text solution summary to: {txt_file}\n")

            # Write stats to results CSV
            write_header = not results_file.exists()
            with open(results_file, 'a', newline='') as csvfile:
                fieldnames = ['instance', 'status', 'incumbent', 'nodes', 'time', 'ranks']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                if write_header:
                    writer.writeheader()
                writer.writerow({
                    'instance': problem.name,
                    'status': 'solved',
                    'incumbent': incumbent,
                    'nodes': total_nodes,
                    'time': runtime,
                    'ranks': size
                })


if __name__ == "__main__":
    main()
