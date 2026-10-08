"""
Classification metrics for the Decision Model. Plain Python, no model.

accuracy              share of examples whose predicted label is right
per-class P / R / F1  from the Search Model's metrics.precision_recall_f1
macro F1              plain average of the per-class F1s: every class
                      counts the same, however many examples it has
confusion matrix      matrix[gold][predicted] = count
                      (metrics.confusion_matrix with our labels)
"""

from metrics import confusion_matrix, precision_recall_f1

from decision.labels import DECISION_LABELS


def accuracy(gold, predicted):
    if len(gold) != len(predicted):
        raise ValueError("Need one prediction per example")

    if not gold:
        return None

    return sum(g == p for g, p in zip(gold, predicted)) / len(gold)


def per_class_scores(gold, predicted, labels=DECISION_LABELS):
    """{label: {"precision", "recall", "f1", "true_positives", "predicted", "gold"}}"""
    if len(gold) != len(predicted):
        raise ValueError("Need one prediction per example")

    return {
        label: precision_recall_f1(
            sum(1 for g, p in zip(gold, predicted) if g == label and p == label),
            sum(1 for p in predicted if p == label),
            sum(1 for g in gold if g == label),
        )
        for label in labels
    }


def macro_f1(scores):
    """
    Average F1 over classes that have gold examples or predictions.
    A class with neither has no F1 (None) and is left out.
    """
    values = [s["f1"] for s in scores.values() if s["f1"] is not None]

    return sum(values) / len(values) if values else None


def classification_report(gold, predicted, labels=DECISION_LABELS):
    scores = per_class_scores(gold, predicted, labels)

    return {
        "accuracy": accuracy(gold, predicted),
        "per_class": scores,
        "macro_f1": macro_f1(scores),
        "confusion": confusion_matrix(gold, predicted, labels),
    }
