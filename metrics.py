"""
Evaluation metrics. Plain Python, no model.

intent accuracy     share of queries whose predicted intent is right
token accuracy      share of real tokens whose predicted BIO tag is right
                    (easy to look good: most tokens are "O")
span precision      of the entities the model found, share that are exactly right
span recall         of the real entities, share the model found exactly
span F1             2PR / (P + R), one number that is high only when both are

"Exactly right" means same type, same first token, same last token.
Finding "software" when the entity is "software developer" counts as
wrong: it would search for the wrong thing.
"""

from entity_decoder import decode_entities
from labels import ENTITY_TYPES, INTENT_LABELS


def intent_accuracy(gold, predicted):
    if len(gold) != len(predicted):
        raise ValueError("Need one prediction per example")

    if not gold:
        return None

    return sum(g == p for g, p in zip(gold, predicted)) / len(gold)


def token_accuracy(gold_tag_lists, predicted_tag_lists):
    """Over real tokens only (a gold tag of None, a <PAD>, is skipped)."""
    correct = 0
    total = 0

    for gold, predicted in zip(gold_tag_lists, predicted_tag_lists, strict=True):
        if len(gold) != len(predicted):
            raise ValueError("Need one predicted tag per token")

        for g, p in zip(gold, predicted):
            if g is None:
                continue

            total += 1
            correct += g == p

    return correct / total if total else None


def spans(tags):
    """Tags -> set of (type, start, end)."""
    placeholder = ["?"] * len(tags)

    return {(e["type"], e["start"], e["end"]) for e in decode_entities(placeholder, tags)}


def precision_recall_f1(true_positives, predicted_count, gold_count):
    """None where a value has nothing to be measured on."""
    precision = true_positives / predicted_count if predicted_count else None
    recall = true_positives / gold_count if gold_count else None

    if predicted_count == 0 and gold_count == 0:
        f1 = None
    elif not precision or not recall:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": true_positives,
        "predicted": predicted_count,
        "gold": gold_count,
    }


def span_scores(gold_tag_lists, predicted_tag_lists):
    """Overall and per-entity-type precision / recall / F1 on whole spans."""
    counts = {entity_type: {"tp": 0, "predicted": 0, "gold": 0} for entity_type in ENTITY_TYPES}

    for gold, predicted in zip(gold_tag_lists, predicted_tag_lists, strict=True):
        gold_spans = spans(gold)
        predicted_spans = spans(predicted)

        for entity_type, start, end in predicted_spans:
            counts[entity_type]["predicted"] += 1

        for entity_type, start, end in gold_spans:
            counts[entity_type]["gold"] += 1

        for entity_type, start, end in gold_spans & predicted_spans:
            counts[entity_type]["tp"] += 1

    per_type = {
        entity_type: precision_recall_f1(c["tp"], c["predicted"], c["gold"])
        for entity_type, c in counts.items()
    }

    overall = precision_recall_f1(
        sum(c["tp"] for c in counts.values()),
        sum(c["predicted"] for c in counts.values()),
        sum(c["gold"] for c in counts.values()),
    )

    return {"overall": overall, "per_type": per_type}


def confusion_matrix(gold, predicted, labels=INTENT_LABELS):
    """matrix[gold_label][predicted_label] = count"""
    matrix = {g: {p: 0 for p in labels} for g in labels}

    for g, p in zip(gold, predicted, strict=True):
        matrix[g][p] += 1

    return matrix
