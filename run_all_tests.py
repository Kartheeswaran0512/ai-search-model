"""
Run every phase's tests and print one line per phase.

Run:  python run_all_tests.py
      python run_all_tests.py --verbose    (also show each phase's full output)
"""

import os
import re
import subprocess
import sys


PHASES = [
    ("Phase 1 (tokenizer)", "test_tokenizer.py"),
    ("Phase 2 (vocabulary)", "test_vocabulary.py"),
    ("Phase 3 (embeddings)", "test_embeddings.py"),
    ("Phase 4 (attention)", "test_attention.py"),
    ("Phase 5 (transformer)", "test_transformer.py"),
    ("Phase 6 (intent + entity)", "test_heads.py"),
    ("Phase 7 (loss)", "test_loss.py"),
    ("Phase 8 (backpropagation)", "test_backward.py"),
    ("Phase 9 (training)", "test_training.py"),
    ("Decision Model", "test_decision.py"),
    ("Evaluation tooling", "test_tooling.py"),
]


def main():
    verbose = "--verbose" in sys.argv
    folder = os.path.dirname(os.path.abspath(__file__))
    environment = dict(os.environ, PYTHONIOENCODING="utf-8")

    failed_phases = 0
    total_passed = 0
    total_failed = 0

    for name, file_name in PHASES:
        result = subprocess.run(
            [sys.executable, file_name],
            cwd=folder,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=environment,
        )

        lines = result.stdout.strip().splitlines()
        summary = lines[-1] if lines else "no output"
        status = "PASS" if result.returncode == 0 else "FAIL"

        counts = re.match(r"(\d+) passed, (\d+) failed", summary)
        if counts:
            total_passed += int(counts.group(1))
            total_failed += int(counts.group(2))

        if result.returncode != 0:
            failed_phases += 1

        if verbose or result.returncode != 0:
            print(result.stdout)
            print(result.stderr)

        print(f"{name + ' tests:':<34} {status}   ({summary})")

    print()
    print("Total passed:", total_passed)
    print("Total failed:", total_failed)

    return failed_phases


if __name__ == "__main__":
    raise SystemExit(main())
