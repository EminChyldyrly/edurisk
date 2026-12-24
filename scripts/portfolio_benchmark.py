"""Run from repository root: python scripts/portfolio_benchmark.py --output /tmp/edurisk-report.json."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from threadpoolctl import threadpool_limits

from edurisk.benchmark import BenchmarkConfig, run_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=1000)
    parser.add_argument("--calibration", type=int, default=400)
    parser.add_argument("--validation", type=int, default=500)
    parser.add_argument("--test", type=int, default=500)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--output", type=Path, help="write JSON here; default stdout")
    args = parser.parse_args()
    config = BenchmarkConfig(n_train=args.train, n_cal=args.calibration, n_val=args.validation, n_test=args.test, n_boot=args.bootstrap)
    with threadpool_limits(limits=1):
        report = run_benchmark(config)
    result = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        sys.stdout.write(result)


if __name__ == "__main__":
    main()
