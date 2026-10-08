"""
FINAL evaluation on the untouched holdout set (data/recruitment/holdout_v1.jsonl).

Rules for this file
    - Run it only after the model, its temperature and its review rules
      are final. Nothing it prints may be used to change them; if anything
      is changed afterwards, holdout_v1 is no longer untouched and a new
      holdout is needed.
    - Every run is appended to reports/holdout_v1_runs.log (time, model
      version, weights hash), so repeated use of the holdout is visible.

Run from the project root:
    python -m decision.evaluate_holdout
"""

import datetime
import hashlib
import os
import sys

from decision.calibration import calibration_summary
from decision.dataset import describe, load_holdout
from decision.error_analysis import analyze, markdown, summary
from decision.model_io import DEFAULT_DIRECTORY, file_paths, load_model
from decision.train import evaluate, print_report, print_review_summary


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_DIRECTORY = os.path.join(PROJECT_ROOT, "reports")
RUN_LOG = os.path.join(REPORT_DIRECTORY, "holdout_v1_runs.log")
ERROR_REPORT = os.path.join(REPORT_DIRECTORY, "decision_v2_holdout_error_analysis.md")


def weights_hash(directory=DEFAULT_DIRECTORY):
    with open(file_paths(directory)["weights"], "rb") as file:
        return hashlib.md5(file.read()).hexdigest()


def main(argv=None):
    model = load_model(DEFAULT_DIRECTORY)
    holdout = load_holdout()

    os.makedirs(REPORT_DIRECTORY, exist_ok=True)

    with open(RUN_LOG, "a", encoding="utf-8", newline="\n") as log:
        log.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} {model.model_version} "
                  f"weights {weights_hash()} temperature {model.temperature:.4f} rules {model.review_rules}\n")

    print("=== FINAL evaluation: untouched holdout_v1 ===")
    print(f"Model {model.model_version}, temperature {model.temperature:.3f}, rules {model.review_rules}")
    print("Holdout:", describe(holdout))
    print()

    result = evaluate(model, holdout)
    print_report("HOLDOUT", result)

    print("--- HOLDOUT calibration (temperature fixed from the calibration split) ---")

    for name, temperature in [("raw (T=1)", 1.0), (f"calibrated (T={model.temperature:.2f})", model.temperature)]:
        s = calibration_summary(result["logits"], result["targets"], temperature)
        print(f"  {name:<22} NLL {s['nll']:.3f}  Brier {s['brier']:.3f}  ECE {s['ece']:.3f}  "
              f"mean confidence {s['mean_confidence']:.3f}  accuracy {s['accuracy']:.3f}")

    print()
    print("--- HOLDOUT review status ---")
    print_review_summary(holdout, result)
    print()

    rows = analyze(model, holdout)

    with open(ERROR_REPORT, "w", encoding="utf-8", newline="\n") as file:
        file.write(markdown(
            rows,
            f"Error analysis: {model.model_version} on holdout_v1 (final evaluation)",
            "Holdout_v1 was written before decision-v2 was trained and was not used for training, "
            "temperature, review rules or any setting. This report was generated once, after all of "
            "those were fixed. Every example is synthetic.",
        ))

    s = summary(rows)
    print(f"Errors: {s['errors']} of {s['count']}; wrong but auto: {s['auto_errors']}. "
          f"Report: {os.path.relpath(ERROR_REPORT, PROJECT_ROOT)}")

    return result, rows


if __name__ == "__main__":
    main(sys.argv[1:])
