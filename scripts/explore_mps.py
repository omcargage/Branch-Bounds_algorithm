"""
Simple script to read and display MPS file structure.
"""

import gzip
from pathlib import Path

if __name__ == "__main__":
    benchmark_dir = Path(__file__).parent.parent / "benchmark"
    
    # Get all MPS files
    mps_files = sorted(list(benchmark_dir.glob("*.mps.gz")))
    
    print(f"Found {len(mps_files)} total .mps.gz files\n")
    
    # Read first file
    filepath = mps_files[0]
    print(f"Reading: {filepath.name}")
    print("="*70)
    
    with gzip.open(filepath, 'rb') as f:
        content = f.read().decode('utf-8')
        lines = content.split('\n')
    
    # Show structure: first 100 lines and last 100 lines
    print(f"\n--- FIRST 100 LINES (File Start) ---\n")
    for i, line in enumerate(lines[:100]):
        print(line)
    
    print(f"\n\n... ({len(lines)-200} lines in middle) ...\n")
    
    print(f"\n--- LAST 100 LINES (File End) ---\n")
    for line in lines[-100:]:
        print(line)
