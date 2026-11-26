"""
Error analysis: for every wrong prediction, what did the model see?

For each example the report shows the text, gold and predicted labels,
calibrated confidence, the runner-up label, the margin, the review status,
the unknown words, and WORD EVIDENCE:

    Word evidence (leave-one-out)
        Delete one token, run the model again, and see how much the
        probability of a label drops. A word whose removal drops the
        predicted label a lot is a word the model leaned on. This is
        measured on the model itself, not guessed. It shows single words
        only, so effects that need two words together are missed.

"Likely reason" in the written reports is a person's reading of this
evidence. The script adds short automatic notes (unknown words, which
words pushed toward the wrong label) to make that reading easier; they
are hints, not ground truth.

Run from the project root:
    python -m decision.error_analysis --model models/decision-v1 --split dev_test_v1 --out reports/x.md
    splits: validation, dev_test_v1, holdout (holdout: only after final evaluation)
"""

import argparse
import os
import sys

import numpy as np

from tokenizer import UNK_ID

from decision.dataset import build_splits, full_text, load_holdout
from decision.labels import DISPLAY_NAMES
from decision.model import review
from decision.model_io import load_model


def label_probabilities(model, token_ids):
    return model.probabilities(model.steps(token_ids)["head"]["logits"])


def word_evidence(model, tokens, token_ids, class_id, top=3):
    """
    [(token, drop)] for the `top` tokens whose removal lowers the probability
    of class_id the most. Repeated words are reported once (largest drop).
    """
    if len(token_ids) < 2:
        return []

    base = label_probabilities(model, token_ids)[class_id]
    drops = {}

    for i in range(len(token_ids)):
        reduced = token_ids[:i] + token_ids[i + 1:]
        drop = float(base - label_probabilities(model, reduced)[class_id])
        drops[tokens[i]] = max(drops.get(tokens[i], -np.inf), drop)

    ranked = sorted(drops.items(), key=lambda item: -item[1])

    return [(token, drop) for token, drop in ranked[:top] if drop > 0]


def analyze_example(model, example):
    prepared = model.prepare(full_text(example))
    tokens, token_ids = prepared["tokens"], prepared["token_ids"]

    probabilities = label_probabilities(model, token_ids)
    decision = review(probabilities, model.labels, prepared["unknown_ratio"], model.review_rules)

    order = np.argsort(-probabilities, kind="stable")
    predicted_id = int(order[0])
    gold_id = model.labels.index(example["label"])

    return {
        "id": example["id"],
        "case": example.get("case"),
        "subject": example.get("subject"),
        "text": example["text"],
        "gold": example["label"],
        "predicted": decision["label"],
        "correct": decision["label"] == example["label"],
        "confidence": decision["confidence"],
        "second": model.labels[int(order[1])],
        "second_probability": float(probabilities[order[1]]),
        "gold_probability": float(probabilities[gold_id]),
        "margin": decision["margin"],
        "status": decision["status"],
        "review_reasons": decision["review_reasons"],
        "unknown_words": sorted({t for t, i in zip(tokens, token_ids) if i == UNK_ID}),
        "unknown_ratio": prepared["unknown_ratio"],
        "evidence_predicted": word_evidence(model, tokens, token_ids, predicted_id),
        "evidence_gold": word_evidence(model, tokens, token_ids, gold_id),
    }


def automatic_notes(row):
    """Short hints from the evidence; a person still writes the real explanation."""
    notes = []

    if row["evidence_predicted"]:
        words = ", ".join(f"'{w}'" for w, _ in row["evidence_predicted"])
        notes.append(f"leaned on {words} for {row['predicted']}")

    if row["unknown_words"]:
        notes.append(f"{len(row['unknown_words'])} unknown word(s): {', '.join(row['unknown_words'][:6])}")

    if row["gold_probability"] < 0.05:
        notes.append(f"gold {row['gold']} got almost nothing ({row['gold_probability']:.2f})")
    elif row["second"] == row["gold"]:
        notes.append(f"gold {row['gold']} was the runner-up")

    if row["status"] == "auto":
        notes.append("NOT caught by the review rules")

    return notes


def analyze(model, examples):
    return [analyze_example(model, example) for example in examples]


def summary(rows):
    errors = [r for r in rows if not r["correct"]]
    auto = [r for r in rows if r["status"] == "auto"]

    return {
        "count": len(rows),
        "errors": len(errors),
        "accuracy": (len(rows) - len(errors)) / len(rows) if rows else None,
        "auto": len(auto),
        "auto_errors": sum(1 for r in auto if not r["correct"]),
        "review": len(rows) - len(auto),
        "review_errors": sum(1 for r in rows if r["status"] != "auto" and not r["correct"]),
    }


def markdown(rows, title, intro, reasons=None):
    """
    reasons: optional {example id: "likely reason written by a person"}.
    """
    reasons = reasons or {}
    s = summary(rows)
    errors = [r for r in rows if not r["correct"]]

    lines = [f"# {title}", "", intro, "",
             f"- Examples: {s['count']}, wrong: {s['errors']} (accuracy {s['accuracy']:.2f})",
             f"- `auto`: {s['auto']} ({s['auto_errors']} of them wrong); "
             f"`needs_review`: {s['review']} ({s['review_errors']} of them wrong)",
             "", "## Every incorrect prediction", ""]

    if not errors:
        lines.append("None.")

    for r in errors:
        subject = f"**Subject:** {r['subject']}  \n" if r["subject"] else ""
        evidence_p = ", ".join(f"`{w}` (-{d:.2f})" for w, d in r["evidence_predicted"]) or "none"
        evidence_g = ", ".join(f"`{w}` (-{d:.2f})" for w, d in r["evidence_gold"]) or "none"

        lines += [
            f"### {r['id']} ({r['case'] or '-'})",
            "",
            f"{subject}**Text:** {r['text']}",
            "",
            "| Expected | Predicted | Confidence | Second-best | Margin | Status |",
            "|---|---|---|---|---|---|",
            f"| {DISPLAY_NAMES.get(r['gold'], r['gold'])} | {DISPLAY_NAMES.get(r['predicted'], r['predicted'])} "
            f"| {r['confidence']:.2f} | {DISPLAY_NAMES.get(r['second'], r['second'])} ({r['second_probability']:.2f}) "
            f"| {r['margin']:.2f} | `{r['status']}` |",
            "",
            f"- Words pushing toward **{r['predicted']}**: {evidence_p}",
            f"- Words pushing toward **{r['gold']}** (expected): {evidence_g}",
            f"- Unknown words: {', '.join(r['unknown_words']) or 'none'}",
            f"- Automatic notes: {'; '.join(automatic_notes(r))}",
        ]

        if r["id"] in reasons:
            lines.append(f"- **Likely reason:** {reasons[r['id']]}")

        lines.append("")

    return "\n".join(lines) + "\n"


def examples_for(split):
    if split == "holdout":
        return load_holdout()

    return build_splits()[split]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Decision Model error analysis")
    parser.add_argument("--model", default=os.path.join("models", "decision"))
    parser.add_argument("--split", default="validation", choices=["validation", "dev_test_v1", "holdout"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    model = load_model(args.model)
    rows = analyze(model, examples_for(args.split))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    with open(args.out, "w", encoding="utf-8", newline="\n") as file:
        file.write(markdown(rows, f"Error analysis: {model.model_version} on {args.split}",
                            f"Model `{args.model}` (temperature {model.temperature:.3f}, "
                            f"review rules {model.review_rules})."))

    s = summary(rows)
    print(f"{args.split}: {s['count']} examples, {s['errors']} wrong, "
          f"{s['auto_errors']} wrong but auto. Written to {args.out}")


if __name__ == "__main__":
    main()
