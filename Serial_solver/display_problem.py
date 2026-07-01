"""
Display problem formulation from MPS file
Extracts and prints problem in mathematical notation
"""

import sys
from pathlib import Path
import gzip
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))
from src.mps_parser import parse_mps_gz


def print_problem_formulation(mps_file):
    """Extract and print problem in mathematical formulation."""
    
    print(f"\n{'='*80}")
    print(f"MATHEMATICAL FORMULATION")
    print(f"{'='*80}\n")
    
    # Parse the MPS file
    problem = parse_mps_gz(str(mps_file))
    
    # Objective function
    sense = "Minimize" if problem.sense == "minimize" else "Maximize"
    print(f"{sense}:")
    
    # Print entire objective function
    obj_terms = [f'{problem.c[i]:.4f}*x[{i}]' for i in range(len(problem.c))]
    obj_str = ' + '.join(obj_terms)
    print(f"  c^T * x = {obj_str}")
    
    print(f"\nwhere:")
    print(f"  Number of variables: {problem.num_variables}")
    print(f"  Number of constraints: {problem.num_constraints}\n")
    
    # Constraints
    print(f"Subject to:")
    print(f"  Constraint matrix A: {problem.A.shape[0]} × {problem.A.shape[1]}")
    print(f"  Matrix sparsity: {100 * (1 - problem.A.nnz / (problem.A.shape[0] * problem.A.shape[1])):.2f}%")
    print(f"  Non-zero elements: {problem.A.nnz}\n")
    
    # Show all constraints
    print(f"  All constraints:")
    for i in range(problem.num_constraints):
        row = problem.A.getrow(i)
        nz_indices = row.nonzero()[1]
        constraint_str = " + ".join([f"{row[0, j]:.4f}*x[{j}]" for j in nz_indices])
        
        lower = problem.b_lower[i] if problem.b_lower[i] != -np.inf else "-∞"
        upper = problem.b_upper[i] if problem.b_upper[i] != np.inf else "∞"
        
        print(f"    C{i}: {lower} ≤ {constraint_str} ≤ {upper}")
    
    print()
    
    # Variable bounds - Count properly
    print(f"Variable bounds:")
    # Count variable types using list comprehension (integrality is a Python list)
    int_only = sum(1 for t in problem.integrality if t == 'I')  # Pure integer
    bin_vars = sum(1 for t in problem.integrality if t == 'B')  # Binary variables
    cont_vars = sum(1 for t in problem.integrality if t == 'C') # Continuous variables
    
    print(f"  Integer variables: {int_only}")
    print(f"  Binary variables: {bin_vars}")
    print(f"  Continuous variables: {cont_vars}")
    print(f"  Total: {int_only + bin_vars + cont_vars} / {problem.num_variables}\n")
    
    # Show all variable bounds
    print(f"  All variable bounds:")
    for j in range(problem.num_variables):
        lower = problem.col_lower[j] if problem.col_lower[j] != -np.inf else "free"
        upper = problem.col_upper[j] if problem.col_upper[j] != np.inf else "free"
        var_type = problem.integrality[j]
        type_str = "Binary" if var_type == 'B' else "Integer" if var_type == 'I' else "Continuous"
        
        print(f"    x[{j}]: {lower} ≤ x[{j}] ≤ {upper}  [{type_str}]")
    
    print(f"\n{'='*80}\n")
    
    # Summary statistics
    print(f"PROBLEM STATISTICS")
    print(f"{'='*80}")
    print(f"Problem name: {problem.name}")
    print(f"Objective sense: {problem.sense}")
    print(f"Variables: {problem.num_variables}")
    print(f"Constraints: {problem.num_constraints}")
    print(f"Non-zero coefficients in A: {problem.A.nnz}")
    print(f"Non-zero coefficients in c: {np.count_nonzero(problem.c)}")
    print(f"\nVariable type distribution:")
    print(f"  Continuous: {cont_vars} ({100*cont_vars/problem.num_variables:.1f}%)")
    print(f"  Integer: {int_only} ({100*int_only/problem.num_variables:.1f}%)")
    print(f"  Binary: {bin_vars} ({100*bin_vars/problem.num_variables:.1f}%)")
    print(f"{'='*80}\n")


def main():
    benchmark_dir = Path(__file__).parent / "benchmark"
    mps_files = sorted(list(benchmark_dir.glob("*.mps.gz")))
    
    if not mps_files:
        print("No .mps.gz files found in benchmark/")
        return
    
    print("\n" + "="*80)
    print("SELECT INSTANCE TO DISPLAY")
    print("="*80)
    
    for idx, file in enumerate(mps_files, 1):
        print(f"{idx:3d}. {file.stem}")
    
    print("="*80)
    
    while True:
        try:
            choice = int(input("Enter instance number: ").strip())
            if 1 <= choice <= len(mps_files):
                selected_file = mps_files[choice - 1]
                print_problem_formulation(selected_file)
                break
            else:
                print(f"Please enter a number between 1 and {len(mps_files)}")
        except ValueError:
            print("Invalid input. Please enter a number.")


if __name__ == "__main__":
    main()
