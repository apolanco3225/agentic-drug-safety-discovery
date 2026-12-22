"""Command-line entry point.

    python -m evidencer                              # the demo set
    python -m evidencer "Parkinson's disease"        # one or more diseases
    python -m evidencer "Glioblastoma" --tau 0.6     # override the gate for this run

Each run writes outputs/brief_<Disease>.{json,md} and runs/trace_<timestamp>_<Disease>.jsonl.
"""
from __future__ import annotations

import argparse
import json
from typing import Sequence

from .agent import EvidenceAgent
from .config import load_settings

#: Three diseases the seed store covers, plus one it does not: Duchenne's internal
#: confidence sits just below tau, so it exercises the live-fetch fallback.
#: Avoid "/" in a name — it becomes part of the output filename.
DEMO_DISEASES = (
    "Parkinson's disease",
    "NASH",
    "Glioblastoma",
    "Duchenne muscular dystrophy",
)


def run_one(disease: str, verbose: bool = True) -> dict:
    print(f"\n{'=' * 70}\nRunning Evidencer for: {disease}\n{'=' * 70}")
    result = EvidenceAgent(disease=disease).run()

    if verbose:
        print("\n--- Structured JSON brief ---")
        print(result["brief"].model_dump_json(indent=2))
        print("\n--- Execution trace ---")
        for step in result["trace"]:
            print(json.dumps(step, default=str))

    print(f"\nDone. Outputs saved for {disease!r}.")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evidencer drug-repurposing research agent")
    parser.add_argument("diseases", nargs="*", default=list(DEMO_DISEASES),
                        help="One or more disease names (defaults to the demo set).")
    parser.add_argument("--tau", type=float, default=None,
                        help="Override the confidence threshold for this run.")
    parser.add_argument("--quiet", action="store_true",
                        help="Only print the pipeline's own progress lines.")
    args = parser.parse_args(argv)

    if args.tau is not None:
        load_settings().tau = args.tau          # settings are cached, so this run sees it
        print(f"[config] tau overridden for this run: {args.tau}")

    for disease in args.diseases:
        run_one(disease, verbose=not args.quiet)


if __name__ == "__main__":
    main()
