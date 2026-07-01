
import sys
from pathlib import Path
import re
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))
from src.mps_parser import parse_mps_gz


def extract_solution_from_file(solution_file: Path) -> dict:
    """Extract optimal variable values from solution file."""
    solution_dict = {
        'instance': None,
        'optimal_value': None,
        'gap': None,
        'nodes': None,
        'time': None,
        'variables': {}
    }
    
    with open(solution_file, 'r') as f:
        content = f.read()
    
    # Extract metadata
    match = re.search(r'Instance: (.+)', content)
    if match:
        solution_dict['instance'] = match.group(1).strip()
    
    match = re.search(r'Optimal Solution: (-?[\d.]+)', content)
    if match:
        solution_dict['optimal_value'] = float(match.group(1))
    
    match = re.search(r'Gap: (-?[\d.]+)%', content)
    if match:
        solution_dict['gap'] = float(match.group(1))
    
    match = re.search(r'Total Nodes Explored: (\d+)', content)
    if match:
        solution_dict['nodes'] = int(match.group(1))
    
    match = re.search(r'Total Time: (-?[\d.]+)s', content)
    if match:
        solution_dict['time'] = float(match.group(1))
    
    # Extract decision variables
    var_section = re.search(r'OPTIMAL DECISION VARIABLES\s*={5,}(.*?)$', content, re.DOTALL)
    if var_section:
        var_text = var_section.group(1)
        var_matches = re.findall(r'x\[(\d+)\] = ([-\d.]+)', var_text)
        for idx, value in var_matches:
            solution_dict['variables'][int(idx)] = float(value)
    
    return solution_dict


def verify_solution(solution_file: Path, mps_file: Path) -> bool:
    """Verify if solution satisfies all constraints."""
    
    print(f"\n{'='*80}")
    print(f"SOLUTION VERIFICATION")
    print(f"{'='*80}\n")
    
    # Extract solution
    print(f"Reading solution file: {solution_file.name}")
    solution = extract_solution_from_file(solution_file)
    
    if not solution['variables']:
        print("ERROR: No variables found in solution file!")
        return False
    
    print(f"  Instance: {solution['instance']}")
    opt_val = f"{solution['optimal_value']:.6f}" if solution['optimal_value'] is not None else 'N/A'
    print(f"  Optimal Value: {opt_val}")
    gap_val = f"{solution['gap']:.2f}%" if solution['gap'] is not None else 'N/A'
    print(f"  Gap: {gap_val}")
    print(f"  Nodes: {solution['nodes']}")
    time_val = f"{solution['time']:.2f}s" if solution['time'] is not None else 'N/A'
    print(f"  Time: {time_val}")
    print(f"  Variables read: {len(solution['variables'])}\n")
    
    # Load problem
    print(f"Loading problem file: {mps_file.name}")
    problem = parse_mps_gz(str(mps_file))
    print(f"  Variables: {problem.num_variables}")
    print(f"  Constraints: {problem.num_constraints}\n")
    
    # Build solution vector
    x = np.zeros(problem.num_variables)
    for idx, value in solution['variables'].items():
        if idx < problem.num_variables:
            x[idx] = value
    
    # Verify variable bounds
    print(f"{'='*80}")
    print(f"VARIABLE BOUNDS VERIFICATION")
    print(f"{'='*80}\n")
    
    var_bound_violated = False
    for j in range(problem.num_variables):
        lower = problem.col_lower[j]
        upper = problem.col_upper[j]
        value = x[j]
        
        lower_ok = (value >= lower - 1e-6) if lower != -np.inf else True
        upper_ok = (value <= upper + 1e-6) if upper != np.inf else True
        satisfied = lower_ok and upper_ok
        
        if not satisfied:
            var_bound_violated = True
            status = "✗ VIOLATED"
        else:
            status = "✓ OK"
        
        # Format bounds
        lower_str = f"{lower:.10f}" if lower != -np.inf else "-∞"
        upper_str = f"{upper:.10f}" if upper != np.inf else "+∞"
        
        print(f"x[{j}]: {lower_str} <= {value:.10f} <= {upper_str}  {status}")
        
        if not satisfied:
            if lower != -np.inf and value < lower - 1e-6:
                print(f"      → LOWER BOUND VIOLATED (value {value:.10f} < {lower:.10f})")
            if upper != np.inf and value > upper + 1e-6:
                print(f"      → UPPER BOUND VIOLATED (value {value:.10f} > {upper:.10f})")
    
    print()
    
    # Verify constraints
    print(f"{'='*80}")
    print(f"CONSTRAINT VERIFICATION")
    print(f"{'='*80}\n")
    
    constraint_violated = False
    
    for i in range(problem.num_constraints):
        row = problem.A.getrow(i)
        nz_indices = row.nonzero()[1]
        
        # Calculate constraint value
        constraint_value = sum(row[0, j] * x[j] for j in nz_indices)
        
        lower = problem.b_lower[i]
        upper = problem.b_upper[i]
        
        # Check bounds with tolerance
        tol = 1e-5
        lower_ok = (constraint_value >= lower - tol) if lower != -np.inf else True
        upper_ok = (constraint_value <= upper + tol) if upper != np.inf else True
        satisfied = lower_ok and upper_ok
        
        if not satisfied:
            constraint_violated = True
            status = "✗ VIOLATED"
        else:
            status = "✓ OK"
        
        # Format bounds
        lower_str = f"{lower:.6f}" if lower != -np.inf else "-∞"
        upper_str = f"{upper:.6f}" if upper != np.inf else "∞"
        
        print(f"C{i}: {lower_str} <= {constraint_value:.10f} <= {upper_str}  {status}")
        
        if not satisfied:
            if lower != -np.inf and constraint_value < lower - tol:
                print(f"      → LOWER BOUND VIOLATED (value {constraint_value:.10f} < {lower:.6f})")
            if upper != np.inf and constraint_value > upper + tol:
                print(f"      → UPPER BOUND VIOLATED (value {constraint_value:.10f} > {upper:.6f})")
    
    print()
    
    # Overall result
    print(f"{'='*80}")
    print(f"VERIFICATION RESULT")
    print(f"{'='*80}\n")
    
    if not var_bound_violated and not constraint_violated:
        print("✓ SOLUTION IS VALID")
        print("  All variable bounds are satisfied")
        print("  All constraints are satisfied\n")
        return True
    else:
        print("✗ SOLUTION IS INVALID")
        if var_bound_violated:
            print("  Some variable bounds are VIOLATED")
        if constraint_violated:
            print("  Some constraints are VIOLATED")
        print()
        return False


def main():
    solutions_dir = Path(__file__).parent / "solutions"
    benchmark_dir = Path(__file__).parent / "benchmark"
    
    # Find solution files
    solution_files = sorted(list(solutions_dir.glob("*_solution.txt")))
    
    if not solution_files:
        print("No solution files found in solutions/")
        return
    
    print("\n" + "="*80)
    print("SOLUTION VERIFICATION TOOL")
    print("="*80)
    print("\nAvailable solution files:")
    
    for idx, file in enumerate(solution_files, 1):
        print(f"{idx:3d}. {file.name}")
    
    print("="*80)
    
    while True:
        try:
            choice = int(input("Select solution file to verify (enter number): ").strip())
            if 1 <= choice <= len(solution_files):
                solution_file = solution_files[choice - 1]
                
                # Extract instance name and find corresponding MPS file
                instance_name = solution_file.stem.replace('_solution', '').replace('.mps', '')
                mps_file = benchmark_dir / f"{instance_name}.mps.gz"
                
                if not mps_file.exists():
                    print(f"ERROR: MPS file not found: {mps_file}")
                    return
                
                # Verify
                result = verify_solution(solution_file, mps_file)
                
                if result:
                    print("Verification completed successfully! ✓\n")
                else:
                    print("Verification failed! Check the violations above.\n")
                
                break
            else:
                print(f"Please enter a number between 1 and {len(solution_files)}")
        except ValueError:
            print("Invalid input. Please enter a number.")


if __name__ == "__main__":
    main()
