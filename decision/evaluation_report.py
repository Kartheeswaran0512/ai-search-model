"""
Evaluation reports: classification + routing + coverage, per view.

    routing_report(model, examples)      everything for one model on one set
    final_evaluation(models, c_path, log_path)
                                         the ONE evaluation of the chosen
                                         candidate's seed models on frozen C
    python -m decision.evaluation_report --example
                                         a demonstration on SYNTHETIC data
                                         only (fixtures and synthetic splits)

The demonstration trains models in memory for the multi-seed table and
saves nothing: no new weights, no change to models/ or model/.
"""

import argparse
import os
import sys

import numpy as np

from decision.metrics import classification_report
from decision.multiseed import format_summary, predictions, run_candidate
from decision.protocol import ProtocolError, check_use, load_evaluation_set
from decision.routing_metrics import (
    coverage_curve,
    curve_table,
    fixed_threshold_metrics,
    format_proportion,
    max_coverage_at_precision,
    routing_metrics,
)
from decision.views import make_views, view_summary


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def routing_report(model, examples, threshold=None):
    """
    Classification metrics, routing metrics with intervals, the coverage
    curve, coverage at 95% precision, and (if a threshold chosen on B2 is
    given) that fixed threshold's coverage and precision on this data.
    """
    p = predictions(model, examples)
    curve = coverage_curve(p["confidence"], p["correct"])

    return {
        "count": len(examples),
        "classification": classification_report(p["gold"], p["predicted"], model.labels),
        "routing": routing_metrics(p["gold"], p["predicted"], p["status"]),
        "curve": curve,
        "at_95": max_coverage_at_precision(curve, 0.95),
        "fixed_threshold": fixed_threshold_metrics(p["confidence"], p["correct"], threshold)
        if threshold is not None else None,
        "unknown_ratio_mean": float(np.mean(p["unknown_ratio"])) if examples else None,
    }


def format_routing_report(title, report):
    c, r = report["classification"], report["routing"]
    lines = [f"--- {title} ({report['count']} emails) ---",
             f"  accuracy {c['accuracy']:.3f}   macro-F1 {c['macro_f1']:.3f}   "
             f"mean unknown-word ratio {report['unknown_ratio_mean']:.2f}",
             "  per class  " + "  ".join(f"{label} F1 {s['f1']:.2f}" if s["f1"] is not None else f"{label} n/a"
                                         for label, s in c["per_class"].items()),
             f"  coverage (auto)      {format_proportion(r['coverage'])}",
             f"  review rate          {format_proportion(r['review_rate'])}",
             f"  auto accuracy        {format_proportion(r['auto_accuracy'])}"
             + (f"   one-sided lower bound {r['auto_accuracy_lower_bound_one_sided']:.2f}"
                if r["auto_accuracy_lower_bound_one_sided"] is not None else ""),
             f"  false-auto rate      {format_proportion(r['false_auto_rate'])}",
             f"  lost-applicant rate  {format_proportion(r['lost_applicant_rate'])}",
             "  coverage curve (ranked by calibrated confidence):",
             "    coverage  threshold  precision  95% interval   one-sided low"]

    for row in curve_table(report["curve"]):
        lines.append(f"    {row['coverage']:>8.2f}  {row['threshold']:>9.3f}  {row['precision']:>9.3f}  "
                     f"[{row['ci_low']:.2f}-{row['ci_high']:.2f}]   {row['lower_bound_one_sided']:>13.3f}")

    at95 = report["at_95"]
    point = f"{at95['point']['coverage']:.2f} (conf >= {at95['point']['threshold']:.3f})" if at95["point"] else "never"
    shown = (f"{at95['demonstrated']['coverage']:.2f} (conf >= {at95['demonstrated']['threshold']:.3f})"
             if at95["demonstrated"] else "NOT DEMONSTRATED")
    lines += [f"  largest coverage with precision >= 0.95: point estimate {point}; "
              f"lower bound >= 0.95: {shown}",
              "  (a cut found on this same data is optimistic: choose it on B2, report it on C)"]

    if report["fixed_threshold"]:
        f = report["fixed_threshold"]
        lines.append(f"  fixed threshold {f['threshold']:.3f} (chosen elsewhere): coverage "
                     f"{format_proportion(f['coverage'])}, precision {format_proportion(f['precision'])}, "
                     f"95% demonstrated: {f['demonstrated_95']}")

    return "\n".join(lines)


def final_evaluation(models, c_path, log_path, threshold=None, seed=0, note=""):
    """
    The single final evaluation on frozen C: each seed model of the chosen
    candidate, both views. Reading C is logged. Nothing here may feed back
    into training, thresholds or model choice.
    """
    examples = load_evaluation_set(c_path, "final_evaluation", log_path, note)
    views = make_views(examples, seed)

    reports = {name: [routing_report(model, view, threshold) for model in models]
               for name, view in views.items() if view}

    summaries = {}

    for name, per_model in reports.items():
        accuracy = [r["classification"]["accuracy"] for r in per_model]
        macro = [r["classification"]["macro_f1"] for r in per_model]
        summaries[name] = {
            "view": view_summary(views[name]),
            "accuracy_mean": float(np.mean(accuracy)), "accuracy_sd": float(np.std(accuracy, ddof=1)) if len(accuracy) > 1 else 0.0,
            "macro_f1_mean": float(np.mean(macro)), "macro_f1_sd": float(np.std(macro, ddof=1)) if len(macro) > 1 else 0.0,
        }

    return {"reports": reports, "summaries": summaries}


# -------------------------
# Demonstration (synthetic data only)
# -------------------------

FIXTURE_LABELS = {
    # Labels for the synthetic raw-email fixtures, used only by the demonstration
    "fx-001": "developer", "fx-002": "tester", "fx-003": "ui_ux", "fx-004": "hr", "fx-005": "developer",
    "fx-006": "tester", "fx-007": "developer", "fx-008": "other", "fx-009": "tester", "fx-010": "tester",
    "fx-011": "ui_ux",
}


def simulated_natural_view(examples, shares, seed=0):
    """SIMULATED inbox proportions from balanced synthetic data (demonstration only)."""
    random = np.random.default_rng(seed)
    by_label = {label: [e for e in examples if e["label"] == label] for label in shares}
    total = min(len(by_label[label]) / share for label, share in shares.items())
    chosen = []

    for label, share in shares.items():
        k = int(round(total * share))
        picked = random.choice(len(by_label[label]), size=k, replace=False)
        chosen += [dict(by_label[label][int(i)], sample="natural") for i in picked]

    return chosen


def example(argv=None):
    from decision.anonymize import preprocess_email, read_raw_jsonl
    from decision.leakage import format_report, leakage_report
    from decision.model_io import load_model
    from decision.protocol import make_real_splits, synthetic_protocol_splits

    print("=" * 78)
    print("TOOLING DEMONSTRATION - synthetic data only. No real email. Nothing is saved.")
    print("=" * 78)

    # 1. Anonymization on the synthetic raw-email fixtures
    print("\n[1] Local anonymization of data/recruitment/fixtures/raw_emails_synthetic.jsonl")
    raws = read_raw_jsonl(os.path.join(PROJECT_ROOT, "data", "recruitment", "fixtures",
                                       "raw_emails_synthetic.jsonl"))
    records, reviews = [], []

    for raw in raws:
        record, review = preprocess_email(raw, "demo-salt-not-a-real-secret", ["Zylker"])
        fixture_id = raw["message_id"].strip("<>").split("@")[0]
        records.append(dict(record, label=FIXTURE_LABELS[fixture_id]))
        reviews.append(review)

    totals = {}
    for review in reviews:
        for kind, count in review["replacements"].items():
            totals[kind] = totals.get(kind, 0) + count

    print(f"  {len(records)} emails; replacements {totals}; "
          f"leftover structured personal data: {sum(len(r['residual']) for r in reviews)}")

    for i in (0, 3):
        r = reviews[i]
        print(f"\n  BEFORE ({r['id']}): Subject: {r['raw_subject']}")
        print("    " + r["raw_body"].replace("\n", "\n    "))
        print(f"  AFTER:  Subject: {r['after_subject']}")
        print("    " + r["after_text"].replace("\n", "\n    "))

    # 2. Protocol guard
    print("\n[2] Protocol guard")
    for set_name, purpose in [("C", "thresholds"), ("holdout_v1", "model_selection"), ("B2", "thresholds")]:
        try:
            check_use(set_name, purpose)
            print(f"  {set_name} for {purpose}: allowed")
        except ProtocolError as error:
            print(f"  {set_name} for {purpose}: REFUSED - {error}")

    # 3. Leakage: real-data path on the anonymized fixtures, then synthetic splits
    print("\n[3a] Real-data split path on the anonymized fixtures (C = emails from 2026-03 on)")
    splits, manifest = make_real_splits(records, "2026-03", b1_fraction=0.2, b2_fraction=0.2, seed=0)
    print(f"  counts {{{', '.join(f'{k}: {len(v)}' for k, v in splits.items())}}}; removed from development "
          f"for sharing a sender/template with C: {manifest['excluded_for_sender_or_template_overlap_with_C']}")
    print("  " + format_report(leakage_report(splits, evaluation_set="C")).replace("\n", "\n  "))

    print("\n[3b] Synthetic development splits (A/B1/B2) and the spent synthetic sets")
    development, spent = synthetic_protocol_splits()
    print("  " + format_report(leakage_report({**development, **spent})).replace("\n", "\n  "))

    # 4. Multi-seed runner
    print("\n[4] Multi-seed runner: current decision-v2 configuration, 5 seeds, synthetic A/B1/B2")
    result = run_candidate(development, seeds=(0, 1, 2, 3, 4), log=print)
    print(format_summary(result))

    # 5. Routing / coverage with the frozen decision-v2 model, two views
    print("\n[5] Routing and coverage: frozen models/decision (v2) on synthetic B1, two views")
    model = load_model(os.path.join(PROJECT_ROOT, "models", "decision"))
    balanced = development["B1"]
    natural = simulated_natural_view(development["B1"] + development["B2"],
                                     {"developer": 0.30, "tester": 0.15, "ui_ux": 0.10, "hr": 0.10, "other": 0.35})
    print("  balanced view:", view_summary(balanced)["labels"])
    print("  SIMULATED natural view (assumed inbox shares, synthetic emails):", view_summary(natural)["labels"])
    print(format_routing_report("balanced view (B1)", routing_report(model, balanced)))
    print(format_routing_report("SIMULATED natural view", routing_report(model, natural)))
    print("\nEnd of demonstration. models/, model/ and reports/ were not written.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Decision Model evaluation reports")
    parser.add_argument("--example", action="store_true", help="run the synthetic-data demonstration")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.example:
        example()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
