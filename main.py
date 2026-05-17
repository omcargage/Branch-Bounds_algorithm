"""
Main runner script for Branch-and-Bound solver.
Processes benchmark instances and logs results.
"""

import sys
import os
from pathlib import Path
import csv
import time
from tqdm import tqdm
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.mps_parser import parse_mps_gz
from src.bb_algorithm import BranchAndBoundSolver


def run_benchmark(instance_file: Path, results_file: Path, verbose: bool = False, time_limit: float = None) -> dict:
    """
    Run B&B solver on a single instance.
    
    Args:
        instance_file: Path to .mps.gz file
        results_file: Path to output CSV file
        verbose: Print detailed progress
        time_limit: Time limit in seconds per instance
        
    Returns:
        Dictionary with result metrics
    """
    result = {
        'instance': instance_file.stem,
        'status': 'pending',
        'incumbent': None,
        'gap': None,
        'nodes': None,
        'time': None,
        'error': None,
        'solution': None  # Store the solution vector
    }
    
    try:
        # Load problem
        if verbose:
            print(f"\n📖 Loading: {instance_file.name}")
        problem = parse_mps_gz(str(instance_file))
        
        # Solve
        if verbose:
            print(f"🔧 Solving...")
        solver = BranchAndBoundSolver(problem, verbose=verbose)
        incumbent, solution, gap, nodes, runtime = solver.solve(time_limit=time_limit)
        
        result['status'] = 'solved'
        result['incumbent'] = incumbent
        result['gap'] = gap
        result['nodes'] = nodes
        result['time'] = runtime
        result['solution'] = solution  # Store solution vector
        
        if verbose:
            print(f"✅ Success! Incumbent: {incumbent:.2f}, Gap: {gap:.2f}%, "
                  f"Nodes: {nodes}, Time: {runtime:.2f}s")
        
    except Exception as e:
        result['status'] = 'error'
        result['error'] = str(e)
        if verbose:
            print(f"❌ Error: {e}")
    
    return result


def get_instance_count():
    """Interactively ask user for number of instances to solve."""
    print("\n" + "="*70)
    print("📊 SELECT NUMBER OF INSTANCES")
    print("="*70)
    print("1. Solve 5 instances")
    print("2. Solve all instances")
    print("3. Specify custom number")
    print("="*70)
    
    while True:
        choice = input("Enter your choice (1-3): ").strip()
        if choice == "1":
            return 5
        elif choice == "2":
            return None
        elif choice == "3":
            while True:
                try:
                    num = int(input("Enter number of instances to solve: ").strip())
                    if num > 0:
                        return num
                    else:
                        print("❌ Please enter a positive number")
                except ValueError:
                    print("❌ Invalid input. Please enter a number")
        else:
            print("❌ Invalid choice. Please enter 1, 2, or 3")


def get_time_limit():
    """Interactively ask user for time limit per instance."""
    print("\n" + "="*70)
    print("⏱️  SELECT TIME LIMIT PER INSTANCE")
    print("="*70)
    print("1. No time limit (run until complete)")
    print("2. 60 seconds limit")
    print("3. Specify custom time limit")
    print("="*70)
    
    while True:
        choice = input("Enter your choice (1-3): ").strip()
        if choice == "1":
            return None
        elif choice == "2":
            return 60.0
        elif choice == "3":
            while True:
                try:
                    limit = float(input("Enter time limit in seconds: ").strip())
                    if limit > 0:
                        return limit
                    else:
                        print("❌ Please enter a positive number")
                except ValueError:
                    print("❌ Invalid input. Please enter a number")
        else:
            print("❌ Invalid choice. Please enter 1, 2, or 3")


def main():
    """Main entry point."""
    
    # Get user preferences interactively
    num_instances = get_instance_count()
    time_limit = get_time_limit()
    
    # Setup paths
    project_root = Path(__file__).parent
    benchmark_dir = project_root / "benchmark"
    results_dir = project_root / "results"
    solutions_dir = project_root / "solutions"
    results_dir.mkdir(exist_ok=True)
    solutions_dir.mkdir(exist_ok=True)
    
    results_file = results_dir / "bb_results.csv"
    
    # Get all MPS instances
    mps_files = sorted(list(benchmark_dir.glob("*.mps.gz")))
    
    if not mps_files:
        print("❌ No .mps.gz files found in benchmark/")
        return
    
    # Limit number of instances if requested
    if num_instances:
        mps_files = mps_files[:num_instances]
    
    print(f"\n{'='*70}")
    print(f"Branch-and-Bound Benchmark Runner")
    print(f"{'='*70}")
    print(f"🎯 Instances to solve: {len(mps_files)}")
    if time_limit:
        print(f"⏱️  Time limit per instance: {time_limit:.2f}s")
    else:
        print(f"⏱️  Time limit per instance: NONE (full solve)")
    print(f"📁 Results will be saved to: {results_file}")
    print(f"💾 Solutions will be saved to: {solutions_dir}/")
    print(f"{'='*70}\n")
    
    # Initialize results CSV
    fieldnames = ['instance', 'status', 'incumbent', 'gap', 'nodes', 'time', 'error']
    with open(results_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
    
    # Run solver on each instance
    results = []
    
    with tqdm(total=len(mps_files), desc="Benchmark Progress", unit="instance") as pbar:
        for instance_file in mps_files:
            result = run_benchmark(instance_file, results_file, verbose=False, time_limit=time_limit)
            results.append(result)
            
            # Save solution to file if solved successfully
            if result['status'] == 'solved' and result['solution'] is not None:
                solution_vector = result['solution']
                instance_name = result['instance']
                
                # Save as NumPy binary (.npy) for efficiency
                npy_file = solutions_dir / f"{instance_name}_solution.npy"
                np.save(npy_file, solution_vector)
                
                # Save as text file (.txt) for inspection
                txt_file = solutions_dir / f"{instance_name}_solution.txt"
                with open(txt_file, 'w') as f:
                    f.write(f"Solution for: {instance_name}\n")
                    f.write(f"Objective Value: {result['incumbent']}\n")
                    f.write(f"Gap: {result['gap']:.2f}%\n")
                    f.write(f"Nodes Explored: {result['nodes']}\n")
                    f.write(f"Runtime: {result['time']:.2f}s\n")
                    f.write(f"\nVariable Values:\n")
                    f.write("="*70 + "\n")
                    for i, val in enumerate(solution_vector):
                        if val > 1e-6:  # Only show non-zero values
                            f.write(f"x[{i}] = {val:.6f}\n")
            
            # Append to CSV (exclude 'solution' field)
            csv_result = {k: v for k, v in result.items() if k != 'solution'}
            with open(results_file, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writerow(csv_result)
            
            # Update progress bar
            pbar.update(1)
            pbar.set_postfix({
                'status': result['status'],
                'incumbent': f"{result['incumbent']:.1f}" if result['incumbent'] else "N/A",
                'gap': f"{result['gap']:.1f}%" if result['gap'] else "N/A",
                'time': f"{result['time']:.1f}s" if result['time'] else "N/A"
            })
    
    # Print summary
    print(f"\n{'='*70}")
    print(f"📊 Summary")
    print(f"{'='*70}")
    
    solved = sum(1 for r in results if r['status'] == 'solved')
    errors = sum(1 for r in results if r['status'] == 'error')
    solutions_saved = sum(1 for r in results if r['status'] == 'solved' and r['solution'] is not None)
    
    print(f"Total instances: {len(results)}")
    print(f"Solved: {solved}")
    print(f"Errors: {errors}")
    print(f"Solutions saved: {solutions_saved}")
    
    if solved > 0:
        avg_gap = np.mean([r['gap'] for r in results if r['gap'] is not None])
        avg_time = np.mean([r['time'] for r in results if r['time'] is not None])
        total_nodes = sum([r['nodes'] for r in results if r['nodes'] is not None])
        
        print(f"\nAverage Gap: {avg_gap:.2f}%")
        print(f"Average Time: {avg_time:.2f}s")
        print(f"Total Nodes Explored: {total_nodes:,}")
    
    print(f"\n📁 Results saved to: {results_file}")
    print(f"💾 Solutions saved to: {solutions_dir}/")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
