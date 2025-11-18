#!/usr/bin/env python3
"""
Run evaluation/report generation on existing results.
"""
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.main import AttackTestFramework

def main():
    """Generate report from existing results"""
    results_dir = "results (run 1)"

    # Initialize framework
    framework = AttackTestFramework(output_dir=results_dir)

    # Generate report
    print("Generating evaluation report...")
    report = framework.generate_report(results_dir)

    print("\n" + "="*80)
    print("REPORT GENERATED SUCCESSFULLY")
    print("="*80)
    print(report)

if __name__ == "__main__":
    main()
