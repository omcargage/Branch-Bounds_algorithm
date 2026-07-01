"""
Main runner script for Branch-and-Bound solver using JSON problem files.
Processes JSON problem files and logs results.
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

from src.json_parser import parse_json_problem
from src.bb_algorithm import BranchAndBoundSolver


def run_benchmark(instance_file: Path, results_file: Path, verbose: bool = False, time_limit: float = None) -> dict:
    """
    B&B solver on a single JSON problem instance.
    """
    result = {
        'instance': instance_file.stem,
        'status': 'pending',
        'incumbent': None,
        'gap': None,
        'nodes': None,
        'time': None,
        'error': None,
        'solution': None 
    }
    
    try:
        # Loading the problem
        if verbose:
            print(f"\n Loading: {instance_file.name}")
        problem = parse_json_problem(str(instance_file))
        
        # Solve
        if verbose:
            print(f" Solving...")
        solver = BranchAndBoundSolver(problem, verbose=True)
        incumbent, solution, gap, nodes, runtime = solver.solve(time_limit=time_limit)
        
        result['status'] = 'solved'
        result['incumbent'] = incumbent
        result['gap'] = gap
        result['nodes'] = nodes
        result['time'] = runtime
        result['solution'] = solution  # Store solution vector
        
        if verbose:
            print(f" Success! Incumbent: {incumbent:.2f}, Gap: {gap:.2f}%, "
                  f"Nodes: {nodes}, Time: {runtime:.2f}s")
        
    except Exception as e:
        result['status'] = 'error'
        result['error'] = str(e)
        if verbose:
            print(f" Error: {e}")
    
    return result


def get_specific_instances(json_dir: Path):
    """Let user select specific JSON problem files from the available list."""
    json_files = sorted(list(json_dir.glob("*.json")))
    
    if not json_files:
        print(" No .json files found in json/")
        return None
    
    print("\n" + "="*70)
    print("AVAILABLE PROBLEMS")
    print("="*70)
    
    # Display all instances with numbers
    for idx, file in enumerate(json_files, 1):
        print(f"{idx:3d}. {file.stem}")
    
    print("="*70)
    print("Enter problem number to select :")
    print("="*70)
    
    while True:
        selection = input("Your selection: ").strip()
        selected_indices = set()
        
        try:
            # Parse the input (handle both comma and range syntax)
            parts = selection.split(',')
            for part in parts:
                part = part.strip()
                if '-' in part:
                    # Range like "1-5"
                    start, end = part.split('-')
                    start, end = int(start.strip()), int(end.strip())
                    selected_indices.update(range(start, end + 1))
                else:
                    # Single number
                    selected_indices.add(int(part))
            
            # Validate indices
            if not selected_indices:
                print(" No problems selected. Please try again.")
                continue
            
            if min(selected_indices) < 1 or max(selected_indices) > len(json_files):
                print(f" Invalid index. Please enter numbers between 1 and {len(json_files)}")
                continue
            
            # Return selected files
            selected_files = [json_files[i-1] for i in sorted(selected_indices)]
            return selected_files
            
        except (ValueError, IndexError):
            print(" Invalid input format. Use '1,3,5' or '1-5' or '1,3-5'")


def get_time_limit():
    """Interactively ask user for time limit per instance."""
    print("\n" + "="*70)
    print("SELECT TIME LIMIT")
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
                        print(" Please enter a positive number")
                except ValueError:
                    print(" Invalid input. Please enter a number")
        else:
            print(" Invalid choice. Please enter 1, 2, or 3")


def main():
    project_root = Path(__file__).parent
    json_dir = project_root / "json"
    solutions_dir = project_root / "solutions"
    solutions_dir.mkdir(exist_ok=True)
    
    # Check if json directory exists
    if not json_dir.exists():
        print(f"ERROR: Directory 'json' not found at {json_dir}")
        print("Please create a 'json' folder and add .json problem files there.")
        return
    
    # Get time limit
    time_limit = get_time_limit()
    
    # Select problem instances from list
    json_files = get_specific_instances(json_dir)
    if json_files is None:
        return
    
    # Solve the selected instance(s)
    print(f"\n{'='*70}")
    print(f"Branch-and-Bound Solver (JSON Problems)")
    print(f"{'='*70}")
    print(f"Problems to solve: {len(json_files)}")
    if time_limit:
        print(f"Time limit per problem: {time_limit:.2f}s")
    else:
        print(f"Time limit per problem: NONE (full solve)")
    print(f"Solutions will be saved to: {solutions_dir}/")
    print(f"{'='*70}\n")
    
    # Run solver on selected instance(s)
    for instance_file in json_files:
        print(f"\n{'='*70}")
        print(f"Solving: {instance_file.stem}")
        print(f"{'='*70}")
        
        result = run_benchmark(instance_file, None, verbose=True, time_limit=time_limit)
        
        # Save solution summary to file
        if result['status'] == 'solved':
            instance_name = result['instance']
            
            # Save as NumPy binary (.npy) if solution exists
            if result['solution'] is not None:
                solution_vector = result['solution']
                npy_file = solutions_dir / f"{instance_name}_solution.npy"
                np.save(npy_file, solution_vector)
            
            # Always save text summary with overall total time and total nodes
            txt_file = solutions_dir / f"{instance_name}_solution.txt"
            with open(txt_file, 'w') as f:
                f.write(f"Instance: {instance_name}\n")
                f.write(f"Optimal Solution: {result['incumbent']:.6f}\n")
                f.write(f"Gap: {result['gap']:.2f}%\n")
                f.write(f"Total Nodes Explored: {result['nodes']}\n")
                f.write(f"Total Time: {result['time']:.2f}s\n")
                
                # Add decision variables section
                if result['solution'] is not None:
                    f.write(f"\n{'='*70}\n")
                    f.write(f"OPTIMAL DECISION VARIABLES\n")
                    f.write(f"{'='*70}\n")
                    solution_vector = result['solution']
                    for i, value in enumerate(solution_vector):
                        f.write(f"x[{i}] = {value:.10f}\n")
            
            # Print final result
            print(f"\n{'='*70}")
            print(f"RESULT")
            print(f"{'='*70}")
            print(f"Problem: {instance_name}")
            print(f"Status: {result['status']}")
            print(f"Optimal Solution: {result['incumbent']:.6f}")
            print(f"Gap: {result['gap']:.2f}%")
            print(f"Total Nodes Explored: {result['nodes']}")
            print(f"Total Time: {result['time']:.2f}s")
            print(f"Solution saved to: {txt_file}")
            print(f"{'='*70}\n")
        else:
            print(f"\n{'='*70}")
            print(f"ERROR/FAILED")
            print(f"{'='*70}")
            print(f"Problem: {result['instance']}")
            print(f"Status: {result['status']}")
            if result['error']:
                print(f"Error: {result['error']}")
            print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
