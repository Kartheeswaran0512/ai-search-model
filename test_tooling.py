"""
Phase 3 tooling tests: anonymization, protocol, leakage, views, routing
metrics, multi-seed runner and reports. Synthetic data only.

Run:  python test_tooling.py
"""

import contextlib
import importlib
import io
import json
import os
import tempfile

import numpy as np

from tokenizer import tokenize

from decision.anonymize import (
    NOT_NAMES,
    PLACEHOLDERS,
    anonymize_text,
    clean_subject,
    html_to_text,
    possible_names,
    preprocess_email,
    read_eml,
    read_raw_jsonl,
    received_month,
    residual_pii,
    review_markdown,
    salted_hash,
    sender_names,
    split_thread,
    strip_signature,
)
from decision.dataset import development_examples, load_holdout, validate_example
from decision.leakage import (
    check_time_window,
    leakage_report,
    near_duplicate_pairs,
    template_key,
)
from decision.protocol import (
    ProtocolError,
    check_use,
    freeze_split,
    grouped_stratified_split,
    group_ids,
    load_evaluation_set,
    make_real_splits,
    synthetic_protocol_splits,
    verify_frozen,
)
from decision.routing_metrics import (
    coverage_curve,
    fixed_threshold_metrics,
    lower_bound,
    max_coverage_at_precision,
    routing_metrics,
    wilson_interval,
)
from decision.views import balanced_view, make_views, natural_view, view_summary


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(PROJECT_ROOT, "data", "recruitment", "fixtures", "raw_emails_synthetic.jsonl")
SALT = "unit-test-salt-0123456789"


def fixtures():
    return {raw["message_id"].strip("<>").split("@")[0]: raw for raw in read_raw_jsonl(FIXTURES)}


def processed(fixture_id, organizations=("Zylker",)):
    return preprocess_email(fixtures()[fixture_id], SALT, organizations)


def record(i, label, month=None, sender=None, text=None, **extra):
    return validate_example(dict({
        "id": f"r-{i}", "text": text or f"unique email number {i} about the {label} role word{i}",
        "label": label, "source": "real_anonymized", "received_month": month, "sender_group": sender,
    }, **extra))


# -------------------------
# Anonymization: placeholders and privacy
# -------------------------

def test_placeholders_are_single_collision_free_tokens():
    for placeholder in PLACEHOLDERS.values():
        assert tokenize(placeholder) == [placeholder]
        assert placeholder.startswith("xx")

    words = {w for e in development_examples() + load_holdout() for w in tokenize(e["text"] + " " + e.get("subject", ""))}
    assert not {w for w in words if w.startswith("xx")}


def test_anonymizer_never_touches_the_network():
    import decision.anonymize as module

    with open(module.__file__, encoding="utf-8") as file:
        source = file.read()

    for forbidden in ["urllib", "requests", "http.client", "socket", "smtplib", "imaplib", "ftplib", "openai",
                      "anthropic"]:
        assert f"import {forbidden}" not in source and f"from {forbidden}" not in source, forbidden


def test_structured_personal_data_is_replaced():
    text = ("Mail me at a.b+c@example.co.in, call +91 98765 43210 or 044-2345 6789. "
            "LinkedIn: linkedin.com/in/someone, site https://someone.dev/x. "
            "DOB: 01/02/1999. PAN ABCDE1234F. Aadhaar 1234 5678 9012. Candidate ID: CAND-12345. "
            "File my_resume_final.pdf. Ref REQ-20991.")
    result, counts = anonymize_text(text)

    for leaked in ["example.co.in", "98765", "2345 6789", "linkedin.com", "someone.dev", "01/02/1999",
                   "ABCDE1234F", "1234 5678 9012", "CAND-12345", "my_resume_final.pdf", "REQ-20991"]:
        assert leaked not in result, leaked

    assert residual_pii(result) == []
    for kind in ["email", "phone", "url", "dob", "pan", "aadhaar", "id", "file"]:
        assert counts.get(kind, 0) >= 1, kind


def test_role_words_numbers_and_tech_names_survive():
    text = ("I am a Senior Java Developer. 3 years in React, ASP.NET Core, node.js and C++. "
            "Current CTC 450000, expected 6 LPA, 10,000 users. Worked 2019-2023.")
    result, counts = anonymize_text(text)

    assert result == text.replace("  ", " ")
    assert counts == {}


def test_names_from_patterns_and_sender():
    result, counts = anonymize_text("Dear Karthik,\nMyself Priya Raman. This is Arun from the team.",
                                    known_names=["Divya"])
    assert "Karthik" not in result and "Priya" not in result and "Arun" not in result
    assert counts["name"] >= 3

    kept, _ = anonymize_text("Dear Hiring Manager,\nI am Senior QA Engineer. Hi Team, I am very interested.")
    assert kept.startswith("Dear Hiring Manager") and "Senior QA Engineer" in kept and "Team" in kept

    assert sender_names("Anitha", "anitha.design@example.com") == ["anitha"]          # not "design"
    assert sender_names("", "ravi.k@example.com") == ["ravi"]
    assert sender_names("HR Team", "careers@example.com") == []


def test_addresses_pins_cities_organizations():
    text = ("No 12, Gandhi Street, Anna Nagar, Chennai - 600040\n"
            "I live in Madurai and studied at Sri Example College of Engineering.\n"
            "Currently working at Zylker Technologies Pvt Ltd. PIN: 625001. Salary 600001 per year.")
    result, counts = anonymize_text(text, known_organizations=["Zylker"])

    for leaked in ["Gandhi", "Madurai", "Sri Example", "Zylker", "625001", "600040"]:
        assert leaked not in result, leaked

    assert "Salary 600001" in result   # a bare 6-digit number is not a PIN
    assert counts["address"] == 1 and counts["city"] >= 1 and counts["college"] == 1 and counts["company"] >= 1


def test_html_subject_signature_and_thread_handling():
    text = html_to_text("<html><style>p{}</style><script>x()</script><p>Hello&nbsp;Team &amp; all</p>"
                        "<div>Line two<br>Line three</div></html>")
    assert [line for line in text.split("\n") if line] == ["Hello Team & all", "Line two", "Line three"]

    assert clean_subject("RE: Fwd: FW: Application") == ("Application", True)
    assert clean_subject("Application") == ("Application", False)

    signature = strip_signature("I apply for QA.\n\nThanks and regards,\nPriya\n+91 98765 43210")
    assert signature["text"] == "I apply for QA." and signature["signature_removed"]
    assert strip_signature("Regards to your team, I apply for QA and testing roles here.")["signature_removed"] is False

    # A SHORT reply is still the sender's own message: the quote must not replace it
    reply = split_thread("Yes, Thursday works.\n\nOn Mon, 2 Feb 2026, HR <hr@example.com> wrote:\n> Dear Arun,\n> invite")
    assert reply["text"] == "Yes, Thursday works." and reply["quoted_removed"] and not reply["forwarded"]

    outlook_reply = split_thread("Any update?\n\nFrom: Me <me@example.com>\nSent: Monday\nSubject: QA\n\nI am a tester.")
    assert outlook_reply["text"] == "Any update?" and not outlook_reply["forwarded"]

    # The same Outlook header block in an email whose subject says FW: is a forward
    outlook_forward = split_thread("FYI\n\nFrom: A <a@example.com>\nSent: Monday\nSubject: QA\n\n"
                                   "I am a manual tester applying for the QA role.", forward_hint=True)
    assert outlook_forward["forwarded"] and outlook_forward["text"] == "I am a manual tester applying for the QA role."

    forward = split_thread("FYI\n---------- Forwarded message ---------\nFrom: A <a@example.com>\n"
                           "Subject: QA\n\nI am a manual tester applying for the QA role with 3 years experience.")
    assert forward["forwarded"] and forward["text"].startswith("I am a manual tester")


def test_fixture_pipeline_end_to_end():
    for fixture_id, raw in fixtures().items():
        record_, review = preprocess_email(raw, SALT, ["Zylker"])

        assert review["residual"] == [], (fixture_id, review["residual"])
        assert record_["source"] == "real_anonymized"
        assert record_["id"].startswith("rw-")
        validate_example(dict(record_, label="other"))   # the record format is valid once labelled

        full = record_.get("subject", "") + "\n" + record_["text"]
        for value in [raw.get("from_address", ""), "98765", "@example.com"]:
            assert not value or value not in full, (fixture_id, value)


def test_fixture_specific_cases():
    rec, review = processed("fx-004")   # forwarded application: original sender's name removed
    assert rec["forwarded"] and "Lakshmi" not in rec["text"] and "HR executive" in rec["text"]

    rec, _ = processed("fx-003")        # reply: quoted HR text (with candidate ID) removed
    assert rec["has_quoted_thread"] and "CAND-20931" not in rec["text"] and "UI/UX designer" in rec["text"]

    rec, _ = processed("fx-002")        # HTML
    assert rec["was_html"] and "<p>" not in rec["text"] and "Selenium & API testing" in rec["text"]

    rec, _ = processed("fx-010")        # subject-only role; mobile footer removed
    assert rec["subject"] == "Resume - Manual Tester" and rec["text"] == "PFA."

    rec, _ = processed("fx-008")        # email from HR: greeting name removed
    assert "Karthik" not in rec["text"] and rec["text"].startswith("Dear xxname")

    rec, _ = processed("fx-011")        # address local part must not remove "design"
    assert "design flows" in rec["text"] and "91234" not in rec["text"]


def test_salted_hashes_and_months():
    a = salted_hash("Karthik@Example.com ", SALT)
    assert a == salted_hash("karthik@example.com", SALT)
    assert a != salted_hash("karthik@example.com", SALT + "x")
    assert len(a) == 16 and salted_hash(None, SALT) is None

    try:
        salted_hash("x", "short")
        assert False, "a weak salt was accepted"
    except ValueError:
        pass

    assert received_month("2026-03-14T10:00:00") == "2026-03"
    assert received_month("Sat, 14 Mar 2026 10:00:00 +0530") == "2026-03"
    assert received_month("not a date") is None


def test_same_sender_gets_the_same_group():
    rec_6, _ = processed("fx-006")
    rec_7, _ = processed("fx-007")
    rec_1, _ = processed("fx-001")

    assert rec_6["sender_group"] == rec_7["sender_group"] != rec_1["sender_group"]


def test_review_output_shows_before_and_after():
    _, review = processed("fx-001")
    report = review_markdown([review])

    assert "LOCAL ONLY" in report and "RAW, PRIVATE" in report
    assert "BEFORE (raw)" in report and "AFTER (what the model will see)" in report
    assert "karthik.raman@example.com" in report      # raw side, for the reviewer
    assert "xxemail" in report                        # anonymized side

    assert possible_names("Kafka and Redux with Hiring Manager", known_words={"redux"}) == ["Kafka"]


def test_read_eml():
    message = ("From: Ravi Kumar <ravi.k@example.com>\nSubject: Application for Tester\n"
               "Date: Sat, 14 Mar 2026 10:00:00 +0530\nMessage-ID: <eml-1@example.com>\n"
               "Content-Type: text/plain; charset=utf-8\n\nI am Ravi, a manual tester. Call 9876543210.\n")

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "a.eml")
        with open(path, "w", encoding="utf-8") as file:
            file.write(message)

        raw = read_eml(path)

    assert raw["from_address"] == "ravi.k@example.com" and raw["subject"] == "Application for Tester"
    rec, review = preprocess_email(raw, SALT)
    assert "Ravi" not in rec["text"] and "9876543210" not in rec["text"] and rec["received_month"] == "2026-03"


def test_anonymize_cli_writes_output_and_review():
    from decision.anonymize import main

    with tempfile.TemporaryDirectory() as folder:
        salt_path = os.path.join(folder, "salt.txt")
        with open(salt_path, "w", encoding="utf-8") as file:
            file.write(SALT)

        output, review = os.path.join(folder, "out.jsonl"), os.path.join(folder, "review.md")

        with contextlib.redirect_stdout(io.StringIO()):
            main(["--input", FIXTURES, "--output", output, "--review", review, "--salt-file", salt_path])

        with open(output, encoding="utf-8") as file:
            rows = [json.loads(line) for line in file]

        assert len(rows) == len(fixtures())
        assert all("@example.com" not in json.dumps(r) for r in rows)

        with open(review, encoding="utf-8") as file:
            assert "@example.com" in file.read()   # the review file holds raw text (local only)


# -------------------------
# Real-record validation
# -------------------------

def test_real_record_metadata_is_validated():
    good = {"id": "r1", "text": "manual tester", "label": "tester", "source": "real_anonymized",
            "received_month": "2026-03", "sender_group": "abc", "ambiguous": False, "also_mentions": ["developer"],
            "sample": "natural", "template_group": "portal-a"}
    validate_example(good)

    for key, bad in [("received_month", "2026-13"), ("received_month", "March"), ("ambiguous", "no"),
                     ("also_mentions", ["designer"]), ("sample", "random"), ("sender_group", "")]:
        try:
            validate_example(dict(good, **{key: bad}))
            assert False, f"{key}={bad!r} was accepted"
        except ValueError:
            pass


# -------------------------
# Routing metrics
# -------------------------

def test_wilson_interval_known_values():
    low, high = wilson_interval(47, 49)
    assert 0.85 < low < 0.87 and 0.98 < high < 0.995
    assert wilson_interval(0, 0) == (None, None)
    assert np.isclose(wilson_interval(10, 10)[1], 1.0)

    # One-sided lower bound reaches 0.95 at about 52 out of 52, not before
    assert lower_bound(52, 52) >= 0.95 > lower_bound(50, 50)

    try:
        wilson_interval(5, 3)
        assert False, "successes > total was accepted"
    except ValueError:
        pass


def test_routing_metrics_counts():
    gold = ["developer", "tester", "hr", "other", "developer", "ui_ux"]
    predicted = ["developer", "developer", "other", "other", "other", "ui_ux"]
    status = ["auto", "auto", "auto", "needs_review", "needs_review", "auto"]

    m = routing_metrics(gold, predicted, status)

    assert m["auto"] == 4
    assert m["review_rate"]["value"] == 2 / 6
    assert m["auto_accuracy"]["value"] == 2 / 4            # developer, ui_ux right; tester, hr wrong
    assert m["false_auto_rate"]["value"] == 2 / 6
    assert m["lost_applicant_rate"]["value"] == 1 / 5      # hr -> other, auto (dev -> other was reviewed)
    assert m["overall_accuracy"]["value"] == 3 / 6

    for key in ["coverage", "review_rate", "auto_accuracy", "false_auto_rate", "lost_applicant_rate"]:
        p = m[key]
        assert p["ci_low"] <= p["value"] <= p["ci_high"]


def test_coverage_curve_and_95_point():
    confidence = [0.99, 0.98, 0.97, 0.90, 0.80, 0.70]
    correct = [True, True, True, False, True, False]

    curve = coverage_curve(confidence, correct)

    assert [r["k"] for r in curve] == [1, 2, 3, 4, 5, 6]
    assert [r["precision"] for r in curve][:4] == [1.0, 1.0, 1.0, 0.75]
    assert curve[-1]["coverage"] == 1.0

    at95 = max_coverage_at_precision(curve, 0.95)
    assert at95["point"]["k"] == 3
    assert at95["demonstrated"] is None        # 3 of 3 is far too few to demonstrate 95%

    many = coverage_curve([0.99] * 60 + [0.5] * 10, [True] * 60 + [False] * 10)
    assert max_coverage_at_precision(many, 0.95)["demonstrated"]["k"] == 60


def test_ties_cannot_be_split_by_a_threshold():
    curve = coverage_curve([0.9, 0.9, 0.9, 0.5], [True, False, True, True])
    at95 = max_coverage_at_precision(curve, 0.95)

    # k=1 has precision 1.0 but shares its confidence with 2 others: not a usable cut
    assert at95["point"] is None


def test_fixed_threshold_metrics():
    f = fixed_threshold_metrics([0.99, 0.95, 0.80, 0.60], [True, True, False, True], 0.9)

    assert f["coverage"]["value"] == 0.5 and f["precision"]["value"] == 1.0
    assert f["demonstrated_95"] is False

    empty = fixed_threshold_metrics([0.5], [True], 0.9)
    assert empty["precision"]["value"] is None and empty["demonstrated_95"] is False


# -------------------------
# Views
# -------------------------

def test_balanced_and_natural_views():
    examples = ([record(i, "developer", sample="natural") for i in range(6)]
                + [record(10 + i, "tester", sample="natural") for i in range(2)]
                + [record(20 + i, "hr", sample="balanced_extra") for i in range(3)]
                + [record(30, "other")])

    natural = natural_view(examples)
    assert len(natural) == 9 and all(e.get("sample", "natural") == "natural" for e in natural)

    balanced = balanced_view(examples, seed=0)
    summary = view_summary(balanced)
    assert summary["labels"] == {"developer": 1, "tester": 1, "ui_ux": 0, "hr": 1, "other": 1}
    assert summary["missing_labels"] == ["ui_ux"]

    assert balanced_view(examples, seed=0) == balanced_view(examples, seed=0)
    assert set(make_views(examples)) == {"natural", "balanced"}


# -------------------------
# Leakage
# -------------------------

def test_near_duplicates_with_the_index_match_brute_force():
    from decision.dataset import near_duplicates

    pool = development_examples()
    a, b = pool[:150], pool[150:300]

    assert near_duplicate_pairs(a, b, 0.6) == sorted((x, y, round(o, 3)) for x, y, o in near_duplicates(a, b, 0.6))


def test_template_key():
    portal = {"id": "p", "text": "New application\nCandidate ID: xxid\nExperience: 4 years\nKey skills: QA",
              "label": "tester"}
    assert template_key(portal) == "fields:candidate id|experience|key skills"
    assert template_key({"id": "q", "text": "Dear Sir: I apply.", "label": "tester"}) is None
    assert template_key(dict(portal, template_group="portal-x")) == "labelled:portal-x"


def test_leakage_report_finds_each_problem():
    shared_text = "manual tester with selenium and jira experience applying now"
    a = [record(1, "tester", "2026-01", "s1", shared_text),
         record(2, "developer", "2026-01", "s2"),
         record(3, "hr", "2026-04", "s3")]
    c = [record(4, "tester", "2026-03", "s9", shared_text + " today"),
         record(5, "developer", "2026-03", "s2"),
         record(6, "other", "2026-03", "s8", "Candidate ID: xxid\nExperience: 2\nKey skills: x\nNote: y"),
         ]
    a.append(record(7, "other", "2026-01", "s7", "Candidate ID: xxid\nExperience: 9\nKey skills: z\nNote: w"))

    report = leakage_report({"A": a, "C": c}, evaluation_set="C")
    failed = {c_["check"].split(" (")[0] for c_ in report["checks"] if c_["passed"] is False}

    assert report["passed"] is False
    assert failed == {"near duplicates", "sender groups", "template groups", "time window"}

    clean = leakage_report({"A": [record(1, "tester", "2026-01", "s1")], "C": [record(2, "hr", "2026-03", "s2")]},
                           evaluation_set="C")
    # No templates in this data: that check is n/a, so the whole report is n/a, not a pass
    assert clean["passed"] is None
    assert {c_["check"].split(" (")[0]: c_["passed"] for c_ in clean["checks"]} == {
        "duplicate text": True, "near duplicates": True, "sender groups": True,
        "template groups": None, "time window": True}


def test_missing_information_is_not_a_pass():
    report = leakage_report({"A": [record(1, "tester")], "B": [record(2, "hr")]})

    assert report["passed"] is None
    assert check_time_window({"A": [record(1, "tester")], "C": [record(2, "hr")]}, "C")["passed"] is None


# -------------------------
# Protocol
# -------------------------

def test_check_use_enforces_purposes():
    check_use("A", "training")
    check_use("B1", "model_selection")
    check_use("B2", "thresholds")
    check_use("C", "final_evaluation")
    check_use("holdout_v1", "reference_report")

    for set_name, purpose in [("C", "thresholds"), ("C", "training"), ("C", "model_selection"),
                              ("C", "calibration"), ("B2", "training"), ("A", "thresholds"),
                              ("holdout_v1", "model_selection"), ("holdout_v1", "thresholds"),
                              ("dev_test_v1", "model_selection"), ("Z", "training")]:
        try:
            check_use(set_name, purpose)
            assert False, f"{set_name} for {purpose} was allowed"
        except ProtocolError:
            pass


def test_synthetic_protocol_splits():
    development, spent = synthetic_protocol_splits()

    assert set(development) == {"A", "B1", "B2"} and set(spent) == {"dev_test_v1", "holdout_v1"}
    assert [len(development[k]) for k in ["A", "B1", "B2"]] == [260, 55, 55]
    assert len(spent["holdout_v1"]) == 100


def test_grouped_split_keeps_groups_together():
    examples = []
    for i in range(60):
        label = ["developer", "tester", "ui_ux", "hr", "other"][i % 5]
        examples.append(record(i, label, "2026-01", f"sender-{i // 3}"))   # 3 emails per sender

    parts = grouped_stratified_split(examples, [0.7, 0.15, 0.15], seed=1)

    assert sum(len(p) for p in parts) == 60
    for i, part_a in enumerate(parts):
        for part_b in parts[i + 1:]:
            assert not {e["sender_group"] for e in part_a} & {e["sender_group"] for e in part_b}

    assert grouped_stratified_split(examples, [0.7, 0.15, 0.15], seed=1) == parts
    assert all(len(p) > 0 for p in parts)

    groups = group_ids(examples)
    assert len(set(groups.values())) == 20


def test_make_real_splits_time_and_group_rules():
    examples = []
    for i in range(50):
        label = ["developer", "tester", "ui_ux", "hr", "other"][i % 5]
        month = "2026-01" if i < 40 else "2026-04"
        examples.append(record(i, label, month, f"s{i}"))

    examples.append(record(100, "tester", "2026-02", "s45"))   # same sender as a C email -> removed from development

    splits, manifest = make_real_splits(examples, "2026-04", seed=0)

    assert {e["id"] for e in splits["C"]} == {f"r-{i}" for i in range(40, 50)}
    assert manifest["excluded_for_sender_or_template_overlap_with_C"] == ["r-100"]
    assert sum(len(splits[k]) for k in ["A", "B1", "B2"]) == 40

    report = leakage_report(splits, evaluation_set="C")
    assert report["passed"] is not False, [c for c in report["checks"] if c["passed"] is False]

    try:
        make_real_splits([dict(examples[0], received_month=None)] + examples[1:], "2026-04")
        assert False, "an email without a month was accepted"
    except ValueError:
        pass


def test_freeze_verify_and_logged_access():
    examples = [record(i, "tester", "2026-04") for i in range(3)]

    with tempfile.TemporaryDirectory() as folder:
        path, log = os.path.join(folder, "C.jsonl"), os.path.join(folder, "runs.log")
        manifest = freeze_split(examples, path)

        assert verify_frozen(path)["sha256"] == manifest["sha256"]

        try:
            freeze_split(examples, path)
            assert False, "a frozen split was overwritten"
        except FileExistsError:
            pass

        loaded = load_evaluation_set(path, "final_evaluation", log, "unit test")
        assert [e["id"] for e in loaded] == [e["id"] for e in examples]

        with open(log, encoding="utf-8") as file:
            assert "purpose final_evaluation" in file.read()

        try:
            load_evaluation_set(path, "thresholds", log)
            assert False, "C was read for thresholds"
        except ProtocolError:
            pass

        with open(path, "a", encoding="utf-8") as file:
            file.write(json.dumps(record(9, "hr", "2026-04")) + "\n")

        try:
            verify_frozen(path)
            assert False, "a changed frozen file was accepted"
        except ProtocolError:
            pass


# -------------------------
# Multi-seed runner and reports
# -------------------------

def tiny_protocol_splits():
    from decision.dataset import build_splits

    s = build_splits()
    pick = lambda part, n: [e for label in ["developer", "tester", "ui_ux", "hr", "other"]
                            for e in [x for x in part if x["label"] == label][:n]]

    return {"A": pick(s["train"], 6), "B1": pick(s["validation"], 3), "B2": pick(s["calibration"], 3)}


SMALL = {"embedding_dim": 8, "ffn_hidden_dim": 16, "epochs": 3, "batch_size": 4, "patience": 2}


def test_multiseed_is_deterministic_and_aggregates():
    from decision.multiseed import aggregate, run_candidate

    splits = tiny_protocol_splits()
    first = run_candidate(splits, SMALL, seeds=(0, 1))
    again = run_candidate(splits, SMALL, seeds=(0, 1))

    assert [r["metrics"] for r in first["runs"]] == [r["metrics"] for r in again["runs"]]
    assert first["runs"][0]["metrics"] != first["runs"][1]["metrics"]

    accuracy = [r["metrics"]["b1_accuracy"] for r in first["runs"]]
    s = first["summary"]["b1_accuracy"]
    assert np.isclose(s["mean"], np.mean(accuracy)) and np.isclose(s["sd"], np.std(accuracy, ddof=1))

    assert aggregate([{"metrics": {"x": None}}, {"metrics": {"x": None}}])["x"]["mean"] is None


def test_multiseed_refuses_c_and_spent_sets():
    from decision.multiseed import run_candidate

    splits = tiny_protocol_splits()

    for extra in ["C", "holdout_v1"]:
        try:
            run_candidate(dict(splits, **{extra: splits["B2"]}), SMALL, seeds=(0,))
            assert False, f"{extra} was accepted"
        except ProtocolError:
            pass

    try:
        run_candidate({"A": splits["A"], "B1": splits["B1"]}, SMALL, seeds=(0,))
        assert False, "missing B2 was accepted"
    except ValueError:
        pass


def test_multiseed_saves_nothing():
    from decision.multiseed import run_candidate

    with tempfile.TemporaryDirectory() as folder:
        previous = os.getcwd()
        os.chdir(folder)

        try:
            run_candidate(tiny_protocol_splits(), SMALL, seeds=(0,))
            created = os.listdir(folder)
        finally:
            os.chdir(previous)

    assert created == []


def test_routing_report_and_final_evaluation():
    from decision.evaluation_report import final_evaluation, format_routing_report, routing_report
    from decision.multiseed import run_candidate

    splits = tiny_protocol_splits()
    result = run_candidate(splits, SMALL, seeds=(0, 1), keep_models=True)
    models = result["models"]

    report = routing_report(models[0], splits["B1"], threshold=0.5)
    assert report["count"] == len(splits["B1"])
    assert report["fixed_threshold"]["threshold"] == 0.5
    text = format_routing_report("unit", report)
    assert "lost-applicant rate" in text and "coverage curve" in text

    c_examples = [dict(e, id=f"c-{e['id']}", sample="natural", received_month="2026-05") for e in splits["B2"]]

    with tempfile.TemporaryDirectory() as folder:
        path, log = os.path.join(folder, "C.jsonl"), os.path.join(folder, "runs.log")
        freeze_split(c_examples, path)

        final = final_evaluation(models, path, log, note="unit test")

        assert set(final["summaries"]) == {"natural", "balanced"}
        assert len(final["reports"]["natural"]) == 2
        with open(log, encoding="utf-8") as file:
            assert len(file.read().strip().split("\n")) == 1


def test_imports_print_nothing():
    import decision.anonymize
    import decision.evaluation_report
    import decision.leakage
    import decision.multiseed
    import decision.protocol
    import decision.routing_metrics
    import decision.views

    output = io.StringIO()

    with contextlib.redirect_stdout(output):
        for module in [decision.anonymize, decision.evaluation_report, decision.leakage, decision.multiseed,
                       decision.protocol, decision.routing_metrics, decision.views]:
            importlib.reload(module)

    assert output.getvalue() == ""


# -------------------------
# Runner
# -------------------------

def directory_snapshot(directory):
    snapshot = {}

    if not os.path.isdir(directory):
        return snapshot

    for folder, _, names in os.walk(directory):
        for name in sorted(names):
            path = os.path.join(folder, name)
            with open(path, "rb") as file:
                snapshot[os.path.relpath(path, directory)] = file.read()

    return snapshot


def run_tests():
    tests = [(name, test) for name, test in globals().items() if name.startswith("test_")]
    tests.sort(key=lambda item: item[0] == "test_imports_print_nothing")

    guarded = {name: os.path.join(PROJECT_ROOT, *name.split("/"))
               for name in ["model", "models/decision", "models/decision-v1", "reports", "data/recruitment"]}
    before = {name: directory_snapshot(path) for name, path in guarded.items()}

    failed = 0

    for name, test in tests:
        try:
            test()
            print("PASS", name)
        except Exception as error:
            failed += 1
            print("FAIL", name, type(error).__name__, error)

    for name, path in guarded.items():
        if directory_snapshot(path) != before[name]:
            failed += 1
            print(f"FAIL the test run changed {name}/")
        else:
            print(f"PASS {name}/ is unchanged")

    print()
    print(len(tests) + len(guarded) - failed, "passed,", failed, "failed")

    return failed


if __name__ == "__main__":
    raise SystemExit(run_tests())
