"""Dispatch benchmark and fixture commands from the source checkout."""

from __future__ import annotations

import argparse
import runpy
import sys

_COMMANDS = {
    "baseline": "baseline_asis",
    "generate-fixtures": "gen_synthetic",
    "hardware": "hardware",
    "history": "run_history",
    "latency": "run_e2e_latency",
    "prepare-datasets": "prepare_public",
    "qa": "run_llm_tts",
    "record-fixtures": "record_own",
    "stt": "run_stt",
    "trigger": "run_trigger_latency",
}


def main(argv: list[str] | None = None) -> None:
    """Parse the benchmark name and pass the remaining arguments to its module."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=_COMMANDS)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    module = f"whisper_transcriber.bench.{_COMMANDS[args.benchmark]}"
    original = sys.argv
    try:
        sys.argv = [module, *args.arguments]
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    finally:
        sys.argv = original


if __name__ == "__main__":
    main()
