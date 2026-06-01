#!/usr/bin/env python
"""Production validation script for TurboQuant CPU.

This script validates that TurboQuant CPU is production-ready by running
comprehensive tests on a real LLM/SLM model.

Usage:
    python scripts/validate_production.py --model <model_name> --bits <bits>

Example:
    python scripts/validate_production.py --model Qwen/Qwen2.5-7B-Instruct --bits 2
"""

import argparse
import sys
from pathlib import Path

try:
    from turboquant.production_validator import ProductionValidator
except ImportError:
    print("Error: turboquant package not found")
    print("Install with: pip install -e .")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Production validation for TurboQuant CPU"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="HuggingFace model name",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=2,
        choices=[1, 2, 3],
        help="Bit-width for compression",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=3584,
        help="Hidden dimension (auto-detected if not specified)",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="Block size for block-wise rotation",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="validation_report.json",
        help="Output report path",
    )
    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Skip inference validation",
    )
    parser.add_argument(
        "--skip-stress",
        action="store_true",
        help="Skip stress testing",
    )

    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("TURBOQUANT CPU - PRODUCTION VALIDATION")
    print("=" * 80)
    print(f"Model: {args.model}")
    print(f"Bit-width: {args.bits}-bit")
    print(f"Hidden dimension: {args.dim}")
    if args.block_size:
        print(f"Block size: {args.block_size}")
    print("=" * 80 + "\n")

    # Create validator
    validator = ProductionValidator(
        model_name=args.model,
        bits=args.bits,
        dim=args.dim,
        block_size=args.block_size,
    )

    # Run validation
    report = validator.run_full_validation()

    if report is None:
        print("\n✗ Validation failed")
        sys.exit(1)

    # Print summary
    report.print_summary()

    # Save report
    output_path = Path(args.output)
    report.save(output_path)
    print(f"\n✓ Report saved to {output_path}")

    # Exit with appropriate code
    sys.exit(0 if report.status == "PASS" else 1)


if __name__ == "__main__":
    main()
