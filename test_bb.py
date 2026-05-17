"""
Quick test script to verify B&B solver works on a single instance.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.mps_parser import parse_mps_gz
from src.bb_algorithm import BranchAndBoundSolver


def test_single_instance():
    """Test B&B solver on first benchmark instance."""
    
    project_root = Path(__file__).parent
    benchmark_dir = project_root / "benchmark"
    
    mps_files = sorted(list(benchmark_dir.glob("*.mps.gz")))
    
    if not mps_files:
        print("❌ No .mps.gz files found!")
        return
    
    # Test on first instance
    test_file = mps_files[0]
    
    print(f"\n{'='*70}")
    print(f"Testing B&B Solver")
    print(f"{'='*70}\n")
    
    print(f"📖 Loading: {test_file.name}")
    problem = parse_mps_gz(str(test_file))
    
    print(f"\n✅ Problem loaded successfully!")
    print(f"   Name: {problem.name}")
    print(f"   Variables: {problem.num_variables}")
    print(f"   Constraints: {problem.num_constraints}")
    print(f"   Objective sense: {problem.sense}")
    
    # Count variable types
    binary_vars = sum(1 for t in problem.integrality if t == 'B')
    int_vars = sum(1 for t in problem.integrality if t == 'I')
    cont_vars = sum(1 for t in problem.integrality if t == 'C')
    
    print(f"   Binary variables: {binary_vars}")
    print(f"   Integer variables: {int_vars}")
    print(f"   Continuous variables: {cont_vars}")
    
    # Create solver
    print(f"\n🔧 Creating B&B solver...")
    solver = BranchAndBoundSolver(problem, verbose=True)
    
    # Solve with 60-second time limit as demo
    print(f"\n📊 Starting Branch-and-Bound solve (with 60s time limit)...")
    incumbent, solution, gap, nodes, runtime = solver.solve(time_limit=60)
    
    print(f"\n{'='*70}")
    print(f"✅ Test Complete!")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    test_single_instance()
