"""
Multi-seed evaluation: the same protocol, 5 fixed seeds, mean +- sd.

For each seed (the seed changes weight initialisation, shuffling and
<UNK> dropout; the data splits stay fixed):
    1. train on A, early stopping on B1             (train.train)
    2. temperature fitted on B2                      (train.calibrate)
    3. review rules chosen on B2, fixed policy       (train.choose_review_rules)
    4. measured: B1 classification metrics; B2 calibration and routing

Only A, B1 and B2 are accepted: passing C or a spent set raises
ProtocolError. Nothing is saved: the models live in memory and are only
returned when keep_models=True (to evaluate the CHOSEN candidate's 5 seed
models on C later, once).

Comparing candidates
    Use the B1 mean (and look at the sd). Differences smaller than about
    one sd are not evidence of a better model.
"""

import numpy as np

from decision.calibration import calibration_summary
from decision.metrics import classification_report
from decision.protocol import ProtocolError, check_use
from decision.routing_metrics import coverage_curve, max_coverage_at_precision, routing_metrics
from decision.train import calibrate, choose_review_rules, evaluate, make_config, train


SEEDS = (0, 1, 2, 3, 4)

ALLOWED_SETS = {"A": "training", "B1": "early_stopping", "B2": "calibration"}


def check_splits(splits):
    unexpected = set(splits) - set(ALLOWED_SETS)

    if unexpected:
        raise ProtocolError(f"multiseed accepts only A, B1, B2; got {sorted(unexpected)}")

    for name, purpose in ALLOWED_SETS.items():
        if name not in splits or not splits[name]:
            raise ValueError(f"split {name} is missing or empty")
        check_use(name, purpose)


def predictions(model, examples):
    """Gold, predicted, calibrated confidence, status and correctness for every example."""
    result = evaluate(model, examples)
    decisions = result["decisions"]

    return {
        "gold": result["gold"],
        "predicted": result["predicted"],
        "confidence": [d["confidence"] for d in decisions],
        "status": [d["status"] for d in decisions],
        "correct": [g == p for g, p in zip(result["gold"], result["predicted"])],
        "unknown_ratio": result["unknown_ratios"],
        "result": result,
    }


def run_seed(splits, config, seed):
    model, history = train(splits["A"], splits["B1"], [], config=make_config(**dict(config, seed=seed)))
    calibration = calibrate(model, splits["B2"])
    selection = choose_review_rules(model, splits["B2"])

    b1 = predictions(model, splits["B1"])
    b2 = predictions(model, splits["B2"])
    b1_report = classification_report(b1["gold"], b1["predicted"], model.labels)
    routing = routing_metrics(b2["gold"], b2["predicted"], b2["status"])
    at95 = max_coverage_at_precision(coverage_curve(b2["confidence"], b2["correct"]), 0.95)

    metrics = {
        "best_epoch": history[-1]["best_epoch"],
        "b1_loss": b1["result"]["loss"],
        "b1_accuracy": b1_report["accuracy"],
        "b1_macro_f1": b1_report["macro_f1"],
        **{f"b1_f1_{label}": b1_report["per_class"][label]["f1"] for label in model.labels},
        "b1_unknown_ratio": float(np.mean(b1["unknown_ratio"])),
        "temperature": calibration["temperature"],
        "b2_nll_raw": calibration["before"]["nll"],
        "b2_nll_calibrated": calibration["after"]["nll"],
        "b2_ece_raw": calibration["before"]["ece"],
        "b2_ece_calibrated": calibration["after"]["ece"],
        "b2_coverage": routing["coverage"]["value"],
        "b2_auto_accuracy": routing["auto_accuracy"]["value"],
        "b2_false_auto_rate": routing["false_auto_rate"]["value"],
        "b2_lost_applicant_rate": routing["lost_applicant_rate"]["value"],
        "b2_coverage_at_95_point": at95["point"]["coverage"] if at95["point"] else 0.0,
        "b2_coverage_at_95_demonstrated": at95["demonstrated"]["coverage"] if at95["demonstrated"] else 0.0,
    }

    return model, {"seed": seed, "metrics": metrics, "rules": dict(model.review_rules),
                   "rules_qualified": selection["qualified"]}


def aggregate(runs):
    """{metric: {"mean", "sd", "min", "max", "values"}} over seeds. sd is the sample sd (n-1)."""
    names = runs[0]["metrics"].keys()
    summary = {}

    for name in names:
        values = [r["metrics"][name] for r in runs]
        present = [v for v in values if v is not None]

        if not present:
            summary[name] = {"mean": None, "sd": None, "min": None, "max": None, "values": values}
            continue

        array = np.array(present, dtype=float)
        summary[name] = {
            "mean": float(array.mean()),
            "sd": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
            "min": float(array.min()),
            "max": float(array.max()),
            "values": values,
        }

    return summary


def run_candidate(splits, config=None, seeds=SEEDS, keep_models=False, log=None):
    """
    Run one candidate configuration over all seeds.
    Returns {"config", "seeds", "runs", "summary"} (+ "models" if keep_models).
    """
    check_splits(splits)
    config = dict(config or {})
    make_config(**config)   # fail early on a bad setting

    runs, models = [], []

    for seed in seeds:
        model, run = run_seed(splits, config, seed)
        runs.append(run)

        if keep_models:
            models.append(model)

        if log:
            m = run["metrics"]
            log(f"  seed {seed}: epoch {m['best_epoch']:>2}  B1 acc {m['b1_accuracy']:.3f}  "
                f"macro-F1 {m['b1_macro_f1']:.3f}  T {m['temperature']:.2f}  "
                f"B2 auto acc {m['b2_auto_accuracy'] if m['b2_auto_accuracy'] is not None else float('nan'):.3f}")

    result = {"config": config, "seeds": list(seeds), "runs": runs, "summary": aggregate(runs)}

    if keep_models:
        result["models"] = models

    return result


def format_summary(result, metrics=None):
    metrics = metrics or [
        "b1_accuracy", "b1_macro_f1", "b1_f1_developer", "b1_f1_tester", "b1_f1_ui_ux", "b1_f1_hr",
        "b1_f1_other", "b1_unknown_ratio", "best_epoch", "temperature", "b2_nll_raw", "b2_nll_calibrated",
        "b2_ece_raw", "b2_ece_calibrated", "b2_coverage", "b2_auto_accuracy", "b2_false_auto_rate",
        "b2_lost_applicant_rate", "b2_coverage_at_95_point", "b2_coverage_at_95_demonstrated",
    ]
    lines = [f"  {'metric':<32} {'mean':>7} {'sd':>7} {'min':>7} {'max':>7}"]

    for name in metrics:
        s = result["summary"][name]

        if s["mean"] is None:
            lines.append(f"  {name:<32} {'n/a':>7}")
            continue

        lines.append(f"  {name:<32} {s['mean']:>7.3f} {s['sd']:>7.3f} {s['min']:>7.3f} {s['max']:>7.3f}")

    return "\n".join(lines)
