"""Entry point: python -m src.fetch [--source fred|nyfed|all] [--only ID ...] [--update-sources]

FRED series are checked against config/sources.yaml. The NY Fed workbooks are saved
untouched and inspected before anything is cleaned.
"""

import argparse
import sys

from src.config import fred_api_key
from src.fetch import fred, nyfed, states


def main() -> int:
    parser = argparse.ArgumentParser(description="Download raw data and record the vintage.")
    parser.add_argument("--source", choices=["fred", "nyfed", "states", "all"], default="all")
    parser.add_argument("--only", nargs="+", metavar="ID", help="fetch only these FRED series (with --source states: only these kinds, e.g. house_prices)")
    parser.add_argument(
        "--update-sources",
        action="store_true",
        help="mark FRED series that pass every check as verified in config/sources.yaml",
    )
    args = parser.parse_args()

    problems = 0
    if args.source in ("fred", "all"):
        problems += fred.run(fred_api_key(), only=args.only, update_sources=args.update_sources)
    if args.source in ("nyfed", "all"):
        if args.source == "all":
            print()
        problems += nyfed.run()
    if args.source in ("states", "all"):
        if args.source == "all":
            print()
        problems += states.run(fred_api_key(), only=args.only)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
