"""
Leakage checks between dataset splits (A, B1, B2, C, or any named sets).

    duplicate text      same tokens after normalizing (dataset.normalized)
    near duplicates     token-set overlap (Jaccard) >= threshold, found with
                        an inverted index so it scales to thousands of emails
    sender groups       the same sender_group (salted sender hash) in two sets:
                        one candidate's emails must all be in ONE set
    template groups     the same portal/form template in two sets: either the
                        labellers' template_group, or an automatic key built
                        from "Field: value" lines (3 or more of them, e.g.
                        "Candidate ID:", "Experience:", "Key skills:")
    time window         every email in the evaluation set (C) must be from a
                        later month than every email in the other sets

Each check returns passed True / False, or None when the data has no
information for it (synthetic data has no senders or dates): None means
"could not check", never "passed".
"""

import re

from tokenizer import tokenize

from decision.dataset import full_text, normalized


FIELD_LINE = re.compile(r"^\s*([A-Za-z][A-Za-z /&-]{1,30}?)\s*:\s*\S")


def template_key(example, min_fields=3):
    """
    'fields:candidate id|experience|key skills' for an email with at least
    min_fields 'Field: value' lines, else None. The labellers' template_group
    wins when present.
    """
    if example.get("template_group"):
        return f"labelled:{example['template_group']}"

    fields = []

    for line in example["text"].split("\n"):
        match = FIELD_LINE.match(line)

        if match and len(match.group(1).split()) <= 3:
            fields.append(match.group(1).strip().lower())

    if len(fields) < min_fields:
        return None

    return "fields:" + "|".join(fields)


def near_duplicate_pairs(examples_a, examples_b, threshold=0.8):
    """[(id_a, id_b, overlap)] with token-set Jaccard >= threshold, via an inverted index."""
    sets_a = [(e["id"], set(tokenize(full_text(e)))) for e in examples_a]
    index = {}

    for position, (_, tokens) in enumerate(sets_a):
        for token in tokens:
            index.setdefault(token, []).append(position)

    pairs = []

    for b in examples_b:
        tokens_b = set(tokenize(full_text(b)))
        shared = {}

        for token in tokens_b:
            for position in index.get(token, ()):
                shared[position] = shared.get(position, 0) + 1

        for position, count in shared.items():
            id_a, tokens_a = sets_a[position]
            overlap = count / (len(tokens_a) + len(tokens_b) - count)

            if overlap >= threshold:
                pairs.append((id_a, b["id"], round(overlap, 3)))

    return sorted(pairs)


def _overlap(split_a, split_b, key):
    values_a = {key(e) for e in split_a} - {None}
    values_b = {key(e) for e in split_b} - {None}

    return sorted(values_a & values_b), bool(values_a or values_b)


def check_pair(name_a, split_a, name_b, split_b, near_threshold=0.8):
    checks = []

    shared_text = sorted({normalized(e) for e in split_a} & {normalized(e) for e in split_b})
    checks.append({"check": "duplicate text", "sets": (name_a, name_b), "passed": not shared_text,
                   "details": shared_text[:10], "count": len(shared_text)})

    near = near_duplicate_pairs(split_a, split_b, near_threshold)
    checks.append({"check": f"near duplicates (Jaccard >= {near_threshold})", "sets": (name_a, name_b),
                   "passed": not near, "details": near[:10], "count": len(near)})

    shared_senders, has_senders = _overlap(split_a, split_b, lambda e: e.get("sender_group"))
    checks.append({"check": "sender groups", "sets": (name_a, name_b),
                   "passed": (not shared_senders) if has_senders else None,
                   "details": shared_senders[:10], "count": len(shared_senders)})

    shared_templates, has_templates = _overlap(split_a, split_b, template_key)
    checks.append({"check": "template groups", "sets": (name_a, name_b),
                   "passed": (not shared_templates) if has_templates else None,
                   "details": shared_templates[:10], "count": len(shared_templates)})

    return checks


def check_time_window(splits, evaluation_set="C"):
    """Every email in evaluation_set must be from a later month than all other emails."""
    evaluation = splits.get(evaluation_set) or []
    others = [e for name, part in splits.items() if name != evaluation_set for e in part]

    months_eval = [e.get("received_month") for e in evaluation]
    months_other = [e.get("received_month") for e in others]

    if not evaluation or not any(months_eval) or not any(months_other):
        return {"check": "time window", "sets": (evaluation_set, "others"), "passed": None,
                "details": "no received_month information", "count": 0}

    missing = sum(1 for m in months_eval + months_other if not m)
    earliest_eval = min(m for m in months_eval if m)
    latest_other = max(m for m in months_other if m)
    too_late = sorted(e["id"] for e in others if e.get("received_month") and e["received_month"] >= earliest_eval)

    return {
        "check": "time window",
        "sets": (evaluation_set, "others"),
        "passed": not too_late and missing == 0,
        "details": {"earliest_evaluation_month": earliest_eval, "latest_other_month": latest_other,
                    "other_emails_not_earlier": too_late[:10], "emails_without_month": missing},
        "count": len(too_late) + missing,
    }


def leakage_report(splits, evaluation_set=None, near_threshold=0.8):
    """
    Every check for every pair of sets, plus the time window when an
    evaluation_set name is given. passed: False if any check failed,
    None if nothing failed but some checks could not be run.
    """
    names = list(splits)
    checks = []

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            checks += check_pair(a, splits[a], b, splits[b], near_threshold)

    if evaluation_set is not None:
        checks.append(check_time_window(splits, evaluation_set))

    results = [c["passed"] for c in checks]
    passed = False if False in results else (None if None in results else True)

    return {"passed": passed, "checks": checks}


def format_report(report):
    marks = {True: "PASS", False: "FAIL", None: "n/a "}
    lines = [f"Leakage checks: {marks[report['passed']].strip()}"]

    for c in report["checks"]:
        sets = " vs ".join(c["sets"])
        detail = f" ({c['count']} found)" if c["passed"] is False else ""
        lines.append(f"  {marks[c['passed']]}  {c['check']:<32} {sets}{detail}")

    return "\n".join(lines)
