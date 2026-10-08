"""
The evaluation protocol: which data may be used for what.

    A   training           training only
    B1  validation         early stopping, choosing among PRE-DEFINED candidates
    B2  calibration        temperature and review thresholds only
    C   real-world eval    final evaluation only, from a LATER time window,
                           frozen (SHA-256) before any model sees it,
                           every read logged

C is never used for training, temperature, thresholds, hyperparameters
or choosing a model. check_use() enforces this for every tool in this
package: asking for C (or a spent set) with any other purpose raises
ProtocolError.

Spent sets (synthetic, from earlier phases), usable only for reference reports:
    holdout_v1    evaluated in Phase 2.5; SPENT for model selection
    dev_test_v1   inspected during v1 development; CONTAMINATED

Building A / B1 / B2 / C from real, anonymized, labelled emails
(make_real_splits):
    1. C = emails from c_start_month on. Every email needs received_month.
    2. Emails before that form the development pool. Any development email
       sharing a sender or a portal template with C is REMOVED from the pool
       (C stays intact), so no candidate or template is on both sides.
    3. The pool is split into A / B1 / B2 by GROUPS (same sender or same
       template = one group, never split), stratified by label, fixed seed.
    4. A leakage report (leakage.py) over the result must pass before use.

Burn rule: once anything is changed because of C's results, C is spent.
Collect a new C from a newer time window.
"""

import datetime
import hashlib
import json
import os

import numpy as np

from decision.dataset import build_splits, describe, load_holdout, validate_example
from decision.labels import DECISION_LABELS
from decision.leakage import template_key


SET_PURPOSES = {
    "A": {"training"},
    "B1": {"early_stopping", "model_selection"},
    "B2": {"calibration", "thresholds"},
    "C": {"final_evaluation"},
}

SPENT_SETS = {
    "holdout_v1": "evaluated in Phase 2.5 (2026-10-07); spent for model selection, reference reports only",
    "dev_test_v1": "inspected during decision-v1 development; contaminated, reference reports only",
}

REFERENCE_PURPOSE = "reference_report"


class ProtocolError(Exception):
    pass


def check_use(set_name, purpose):
    """Raise ProtocolError unless set_name may be used for purpose."""
    if set_name in SPENT_SETS:
        if purpose != REFERENCE_PURPOSE:
            raise ProtocolError(f"{set_name} is spent ({SPENT_SETS[set_name]}); it cannot be used for {purpose!r}")
        return

    if set_name not in SET_PURPOSES:
        raise ProtocolError(f"Unknown set {set_name!r}; expected one of {sorted(SET_PURPOSES)} or a spent set")

    if purpose not in SET_PURPOSES[set_name]:
        raise ProtocolError(f"{set_name} may be used only for {sorted(SET_PURPOSES[set_name])}, not {purpose!r}")


# -------------------------
# Synthetic splits under the protocol's names
# -------------------------

def synthetic_protocol_splits(seed=0):
    """
    Today's synthetic data under the protocol names: A / B1 / B2 from
    dataset.build_splits. There is NO synthetic C: the spent sets are
    returned separately, for reference reports only.
    """
    splits = build_splits(seed)

    return (
        {"A": splits["train"], "B1": splits["validation"], "B2": splits["calibration"]},
        {"dev_test_v1": splits["dev_test_v1"], "holdout_v1": load_holdout()},
    )


# -------------------------
# Real data: grouped, time-based splits
# -------------------------

def group_ids(examples):
    """Union of 'same sender' and 'same template': {example id: group id}."""
    parent = {e["id"]: e["id"] for e in examples}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first_with = {}

    for e in examples:
        for key in [("sender", e.get("sender_group")), ("template", template_key(e))]:
            if key[1] is None:
                continue
            if key in first_with:
                parent[find(e["id"])] = find(first_with[key])
            else:
                first_with[key] = e["id"]

    return {e["id"]: find(e["id"]) for e in examples}


def grouped_stratified_split(examples, fractions, seed=0):
    """
    Split into len(fractions) parts (fractions sum to 1) without splitting a
    group. Groups are visited in a seeded random order; each goes to the
    part furthest below its target for the group's most common label.
    """
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must add up to 1")

    membership = group_ids(examples)
    members = {}
    for e in examples:
        members.setdefault(membership[e["id"]], []).append(e)

    order = sorted(members)
    random = np.random.default_rng(seed)
    order = [order[int(i)] for i in random.permutation(len(order))]

    totals = {label: sum(1 for e in examples if e["label"] == label) for label in DECISION_LABELS}
    filled = [{label: 0 for label in DECISION_LABELS} for _ in fractions]
    parts = [[] for _ in fractions]

    for group in order:
        items = members[group]
        counts = {label: sum(1 for e in items if e["label"] == label) for label in DECISION_LABELS}
        label = max(DECISION_LABELS, key=lambda l: (counts[l], -DECISION_LABELS.index(l)))

        # Room left relative to the target; larger = more room
        def room(i):
            target = fractions[i] * totals[label]
            return (target - filled[i][label]) / max(target, 1e-9)

        best = max(range(len(fractions)), key=lambda i: (room(i), fractions[i]))
        parts[best].extend(items)

        for l, c in counts.items():
            filled[best][l] += c

    ids = {e["id"]: i for i, part in enumerate(parts) for e in part}
    return [[e for e in examples if ids[e["id"]] == i] for i in range(len(fractions))]


def make_real_splits(examples, c_start_month, b1_fraction=0.15, b2_fraction=0.15, seed=0):
    """
    Real, anonymized, labelled emails -> ({"A", "B1", "B2", "C"}, manifest).
    See the module docstring for the rules.
    """
    examples = [validate_example(e, e.get("id", "example")) for e in examples]

    missing = [e["id"] for e in examples if not e.get("received_month")]
    if missing:
        raise ValueError(f"{len(missing)} emails have no received_month (first: {missing[:5]})")

    evaluation = [e for e in examples if e["received_month"] >= c_start_month]
    pool = [e for e in examples if e["received_month"] < c_start_month]

    if not evaluation or not pool:
        raise ValueError("Both the development pool and C must be non-empty; check c_start_month")

    c_senders = {e.get("sender_group") for e in evaluation} - {None}
    c_templates = {template_key(e) for e in evaluation} - {None}

    excluded = [e for e in pool if e.get("sender_group") in c_senders or template_key(e) in c_templates]
    excluded_ids = {e["id"] for e in excluded}
    pool = [e for e in pool if e["id"] not in excluded_ids]

    a, b1, b2 = grouped_stratified_split(pool, [1 - b1_fraction - b2_fraction, b1_fraction, b2_fraction], seed)
    splits = {"A": a, "B1": b1, "B2": b2, "C": evaluation}

    manifest = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "c_start_month": c_start_month,
        "seed": seed,
        "fractions": {"A": 1 - b1_fraction - b2_fraction, "B1": b1_fraction, "B2": b2_fraction},
        "counts": {name: describe(part)["labels"] for name, part in splits.items()},
        "excluded_for_sender_or_template_overlap_with_C": sorted(excluded_ids),
    }

    return splits, manifest


# -------------------------
# Freezing C and logged access
# -------------------------

def sha256_file(path):
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def freeze_split(examples, path, overwrite=False):
    """
    Write a split as JSONL plus '<path>.manifest.json' holding its SHA-256.
    Refuses to overwrite a frozen split unless overwrite=True.
    """
    manifest_path = path + ".manifest.json"

    if (os.path.exists(path) or os.path.exists(manifest_path)) and not overwrite:
        raise FileExistsError(f"{path} is already frozen")

    with open(path, "w", encoding="utf-8", newline="\n") as file:
        for e in examples:
            file.write(json.dumps(e, ensure_ascii=False) + "\n")

    manifest = {
        "sha256": sha256_file(path),
        "count": len(examples),
        "labels": describe(examples)["labels"],
        "frozen": datetime.datetime.now().isoformat(timespec="seconds"),
    }

    with open(manifest_path, "w", encoding="utf-8", newline="\n") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")

    return manifest


def verify_frozen(path):
    """Raise ProtocolError if the file changed since it was frozen."""
    with open(path + ".manifest.json", encoding="utf-8") as file:
        manifest = json.load(file)

    actual = sha256_file(path)

    if actual != manifest["sha256"]:
        raise ProtocolError(f"{path} changed after freezing (sha256 {actual[:12]} != {manifest['sha256'][:12]})")

    return manifest


def load_evaluation_set(path, purpose, log_path, note=""):
    """
    Read the frozen C set: checks the purpose, verifies the hash, and appends
    one line to log_path BEFORE returning the data.
    """
    check_use("C", purpose)
    manifest = verify_frozen(path)

    with open(log_path, "a", encoding="utf-8", newline="\n") as log:
        log.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} read {os.path.basename(path)} "
                  f"sha256 {manifest['sha256'][:16]} purpose {purpose} {note}\n")

    with open(path, encoding="utf-8") as file:
        return [validate_example(json.loads(line), path) for line in file if line.strip()]
