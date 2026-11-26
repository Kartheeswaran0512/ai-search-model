"""
Balanced and natural evaluation views.

    natural   the emails in the proportions the inbox really receives them.
              Use it for review rate, coverage, false-auto rate, lost
              applicants: "what would HR experience per 100 emails?".
              Only emails sampled at random from the inbox belong here:
              records with "sample": "natural" (or no "sample" field).
    balanced  the same number of emails per label (stratified random
              subsample down to the smallest label, fixed seed). Use it for
              per-class precision/recall/F1 and macro-F1: "how good is the
              model at each role?". Can include extra hand-picked examples
              of rare labels ("sample": "balanced_extra").

Neither view replaces the other: the balanced view hides how often "other"
arrives; the natural view can have too few HR emails to say anything about HR.
"""

import numpy as np

from decision.labels import DECISION_LABELS


def natural_view(examples):
    return [e for e in examples if e.get("sample", "natural") == "natural"]


def balanced_view(examples, seed=0, labels=DECISION_LABELS):
    """
    Equal count per label: the smallest label count among labels that are
    present. Labels with no example are reported by view_summary, not invented.
    """
    by_label = {label: [e for e in examples if e["label"] == label] for label in labels}
    present = {label: items for label, items in by_label.items() if items}

    if not present:
        return []

    size = min(len(items) for items in present.values())
    random = np.random.default_rng(seed)
    chosen_ids = set()

    for label, items in present.items():
        picked = random.choice(len(items), size=size, replace=False)
        chosen_ids.update(items[int(i)]["id"] for i in picked)

    # Keep the original order
    return [e for e in examples if e["id"] in chosen_ids]


def make_views(examples, seed=0):
    return {"natural": natural_view(examples), "balanced": balanced_view(examples, seed)}


def view_summary(view, labels=DECISION_LABELS):
    counts = {label: sum(1 for e in view if e["label"] == label) for label in labels}
    total = len(view)

    return {
        "count": total,
        "labels": counts,
        "shares": {label: (c / total if total else None) for label, c in counts.items()},
        "missing_labels": [label for label, c in counts.items() if c == 0],
    }
