#!/usr/bin/env python
"""Production validation script for local models.

This script validates TurboQuant CPU on a locally stored model.

Usage:
    python scripts/validate_local_model.py --model-path <path_to_model> --bits <bits>

Example:
    python scripts/validate_local_model.py --model-path D:\models\Qwen2.5-7B-Instruct --bits 2
"""

import argparse
import sys
from pathlib import Path

try:
    from turboquant.production_validator import ProductionValidator
except ImportError:
    print("Error: turboquant package not found")
    print("Install with: pip install -e .[dev,torch,transformers]")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Production validation for local models"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to local model directory",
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
        default=None,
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

    args = parser.parse_args()

    # Verify model path exists
    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Error: Model path does not exist: {model_path}")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("TURBOQUANT CPU - PRODUCTION VALIDATION (LOCAL MODEL)")
    print("=" * 80)
    print(f"Model path: {model_path}")
    print(f"Bit-width: {args.bits}-bit")
    if args.dim:
        print(f"Hidden dimension: {args.dim}")
    if args.block_size:
        print(f"Block size: {args.block_size}")
    print("=" * 80 + "\n")

    # Create validator with local model path
    validator = ProductionValidator(
        model_name=str(model_path),
        bits=args.bits,
        dim=args.dim or 3584,  # Default for Qwen 2.5 7B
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
