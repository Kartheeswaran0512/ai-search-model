"""
Choosing the review rules on held-back data only (the CALIBRATION split).

Goal: safer routing, not maximum automation. "auto" should happen only
when the model has enough evidence; everything else goes to a person.

The policy below was fixed BEFORE looking at any v2 validation numbers:

    Candidates (every combination):
        min_confidence     0.50 0.60 0.70 0.80 0.90 0.95   (calibrated)
        min_margin         0.10 0.20 0.30 0.40 0.50 0.60
        max_unknown_ratio  0.20 0.30 0.40 0.50 1.00  (1.00 = rule off)

    For each candidate, on the calibration split:
        coverage       share of examples routed "auto"
        auto_accuracy  share of "auto" examples that are right
        auto_errors    wrong predictions that would be routed "auto"

    Pick:
        1. Keep candidates with auto_accuracy >= TARGET_AUTO_ACCURACY (0.95)
           and at least MIN_AUTO_EXAMPLES (20) auto examples, so the
           accuracy is measured on something.
        2. Among those, the highest coverage.
        3. Ties: the STRICTER rule (higher confidence, then higher margin,
           then lower unknown ratio), so equal results never loosen safety.
        4. If no candidate qualifies: the strictest rule of the grid, and
           the report says so.

Honest caveats
    - The calibration split also fitted the temperature, and the rules are
      chosen on it, so its numbers are optimistic. The holdout is the real check.
    - The first v2 run chose these rules on the SAME data that picked the
      early-stopping epoch; that data looked calibrated by construction and
      the rules came out loose (97% auto). That is why the calibration split
      is now separate. The policy itself (grid, 0.95, 20) is unchanged.
    - With ~55 calibration examples, "0.95" rests on very few errors.
"""

import itertools

from decision.model import review


CONFIDENCE_GRID = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
MARGIN_GRID = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
UNKNOWN_GRID = [0.20, 0.30, 0.40, 0.50, 1.00]

TARGET_AUTO_ACCURACY = 0.95
MIN_AUTO_EXAMPLES = 20


def candidate_rules():
    return [
        {"min_confidence": c, "min_margin": m, "max_unknown_ratio": u}
        for c, m, u in itertools.product(CONFIDENCE_GRID, MARGIN_GRID, UNKNOWN_GRID)
    ]


def strictness(rules):
    """Sort key: larger = stricter."""
    return (rules["min_confidence"], rules["min_margin"], -rules["max_unknown_ratio"])


def evaluate_rules(rules, probabilities, unknown_ratios, gold, labels):
    """Coverage and auto accuracy of one rule set over many examples."""
    auto = 0
    auto_right = 0
    review_right = 0

    for p, unknown, g in zip(probabilities, unknown_ratios, gold):
        decision = review(p, labels, unknown, rules)
        right = decision["label"] == g

        if decision["status"] == "auto":
            auto += 1
            auto_right += right
        else:
            review_right += right

    count = len(gold)

    return {
        "rules": rules,
        "count": count,
        "auto": auto,
        "coverage": auto / count if count else None,
        "auto_accuracy": auto_right / auto if auto else None,
        "auto_errors": auto - auto_right,
        "review": count - auto,
        "review_errors": (count - auto) - review_right,
    }


def select_rules(probabilities, unknown_ratios, gold, labels):
    """Apply the fixed policy. Returns (chosen result, every result, whether a candidate qualified)."""
    results = [evaluate_rules(r, probabilities, unknown_ratios, gold, labels) for r in candidate_rules()]

    qualified = [
        r for r in results
        if r["auto"] >= MIN_AUTO_EXAMPLES and r["auto_accuracy"] is not None
        and r["auto_accuracy"] >= TARGET_AUTO_ACCURACY
    ]

    if qualified:
        best = max(qualified, key=lambda r: (r["coverage"], strictness(r["rules"])))
        return best, results, True

    strictest = max(results, key=lambda r: strictness(r["rules"]))
    return strictest, results, False
