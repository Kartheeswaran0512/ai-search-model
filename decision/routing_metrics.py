"""
Routing metrics: how safe is it to act on the model's suggestions?

All functions take finished predictions (gold, predicted, confidence,
status) and never look at a model or a data split themselves.

Definitions (n = number of emails in the view)
    auto            emails the review rules let through as "auto"
    review rate     needs_review / n
    auto accuracy   right among auto / auto          (precision of auto-suggestion)
    false-auto rate wrong AND auto / n               ("wrong suggestions nobody was asked to check, per email")
    lost-applicant  gold is an applicant role (not "other") AND predicted "other" AND auto
                    / all applicant emails           (the costliest error: a candidate silently filed away)
    coverage curve  rank emails by confidence (highest first); for the top k:
                    coverage k/n and precision (right among those k)

Confidence intervals
    Wilson score intervals for every proportion (95% two-sided by default).
    "Precision >= 0.95" counts as DEMONSTRATED only when the one-sided 95%
    LOWER bound is >= 0.95, not when the point estimate is.

Threshold honesty
    max_coverage_at_precision() reports what one fixed set of predictions
    allows. If it is run on the same data that is then used to claim the
    precision, the claim is optimistic: pick the confidence cut on B2
    (calibration) and report it on C with fixed_threshold_metrics().
"""

import math

import numpy as np

from decision.labels import DECISION_LABELS


APPLICANT_LABELS = [label for label in DECISION_LABELS if label != "other"]

Z_TWO_SIDED_95 = 1.959964
Z_ONE_SIDED_95 = 1.644854


def wilson_interval(successes, total, z=Z_TWO_SIDED_95):
    """(low, high) Wilson score interval for successes/total. (None, None) when total is 0."""
    if total == 0:
        return None, None

    if not 0 <= successes <= total:
        raise ValueError("successes must be between 0 and total")

    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator

    return max(0.0, centre - spread), min(1.0, centre + spread)


def lower_bound(successes, total):
    """One-sided 95% lower bound (Wilson)."""
    return wilson_interval(successes, total, Z_ONE_SIDED_95)[0]


def proportion(successes, total):
    low, high = wilson_interval(successes, total)

    return {
        "value": successes / total if total else None,
        "successes": successes,
        "total": total,
        "ci_low": low,
        "ci_high": high,
    }


def routing_metrics(gold, predicted, status):
    """
    Review rate, auto accuracy, false-auto rate and lost-applicant rate, each
    with its count and 95% Wilson interval.
    """
    if not len(gold) == len(predicted) == len(status):
        raise ValueError("Need gold, predicted and status for every email")

    n = len(gold)
    auto = [s == "auto" for s in status]
    right = [g == p for g, p in zip(gold, predicted)]

    auto_count = sum(auto)
    auto_right = sum(1 for a, r in zip(auto, right) if a and r)
    applicants = sum(1 for g in gold if g in APPLICANT_LABELS)
    lost = sum(1 for g, p, a in zip(gold, predicted, auto) if a and g in APPLICANT_LABELS and p == "other")

    return {
        "count": n,
        "auto": auto_count,
        "coverage": proportion(auto_count, n),
        "review_rate": proportion(n - auto_count, n),
        "auto_accuracy": proportion(auto_right, auto_count),
        "auto_accuracy_lower_bound_one_sided": lower_bound(auto_right, auto_count),
        "false_auto_rate": proportion(auto_count - auto_right, n),
        "lost_applicant_rate": proportion(lost, applicants),
        "overall_accuracy": proportion(sum(right), n),
    }


def coverage_curve(confidence, correct):
    """
    One row per k = 1..n, emails ranked by confidence (highest first; ties
    keep input order): threshold (the k-th confidence), coverage,
    precision, Wilson interval and one-sided lower bound.
    """
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=bool)

    if confidence.shape != correct.shape:
        raise ValueError("Need one confidence per correctness flag")

    order = np.argsort(-confidence, kind="stable")
    n = len(order)
    rows = []
    right = 0

    for k, index in enumerate(order, start=1):
        right += bool(correct[index])
        low, high = wilson_interval(right, k)

        rows.append({
            "k": k,
            "threshold": float(confidence[index]),
            "coverage": k / n,
            "precision": right / k,
            "ci_low": low,
            "ci_high": high,
            "lower_bound_one_sided": lower_bound(right, k),
        })

    return rows


def max_coverage_at_precision(curve, target=0.95):
    """
    Largest coverage whose precision reaches target, two ways:
        point:        point estimate >= target   (optimistic)
        demonstrated: one-sided 95% lower bound >= target
    Each is the curve row, or None ("not reached" / "not demonstrated").
    Only cuts between different confidence values count: emails with the
    same confidence cannot be separated by a threshold.
    """
    usable = [row for i, row in enumerate(curve)
              if i == len(curve) - 1 or curve[i + 1]["threshold"] < row["threshold"]]

    point = [row for row in usable if row["precision"] >= target]
    shown = [row for row in usable if row["lower_bound_one_sided"] >= target]

    return {
        "target": target,
        "point": max(point, key=lambda r: r["coverage"]) if point else None,
        "demonstrated": max(shown, key=lambda r: r["coverage"]) if shown else None,
    }


def fixed_threshold_metrics(confidence, correct, threshold):
    """
    Coverage and precision of 'auto-suggest when confidence >= threshold',
    with a threshold chosen ELSEWHERE (on B2), measured on this data.
    """
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    kept = confidence >= threshold
    right = int((correct & kept).sum())
    count = int(kept.sum())

    return {
        "threshold": float(threshold),
        "coverage": proportion(count, len(confidence)),
        "precision": proportion(right, count),
        "precision_lower_bound_one_sided": lower_bound(right, count),
        "demonstrated_95": count > 0 and lower_bound(right, count) >= 0.95,
    }


def format_proportion(p, digits=2):
    if p["value"] is None:
        return "n/a (0 emails)"

    return (f"{p['value']:.{digits}f} [{p['ci_low']:.{digits}f}-{p['ci_high']:.{digits}f}] "
            f"({p['successes']}/{p['total']})")


def curve_table(curve, points=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)):
    """Rows of the curve closest to the given coverages, for printing."""
    rows = []

    for target in points:
        k = max(1, int(round(target * len(curve))))
        rows.append(curve[k - 1])

    return rows
