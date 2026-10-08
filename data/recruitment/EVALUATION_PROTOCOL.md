# Decision Model evaluation protocol (Phase 3)

Goal: learn whether the model generalizes to real recruitment email, with
evaluation that can be repeated exactly. Not: making a number look better.

## 1. The four sets

| Set | Content | May be used for | Never for |
|---|---|---|---|
| **A** | real (+ optionally synthetic) | training | anything else |
| **B1** | real | early stopping; choosing among candidates **defined in advance** | temperature, thresholds |
| **B2** | real, disjoint from B1 | temperature; review thresholds | training, model choice |
| **C** | real, **later time window**, frozen | the final evaluation of the one chosen candidate | training, temperature, thresholds, hyperparameters, model choice |

Enforced in code by `decision.protocol.check_use(set, purpose)`: any other use
raises `ProtocolError`. `decision.multiseed` accepts only A, B1, B2.

Spent synthetic sets (reference reports only, `purpose="reference_report"`):

- `holdout_v1`: evaluated in Phase 2.5; spent for model selection.
- `dev_test_v1`: inspected during v1 development; contaminated.

## 2. From raw email to labelled records (all local)

1. Export raw email to a **private folder outside the project** (JSONL with
   `subject`, `body`/`html`, `from_name`, `from_address`, `date`, `message_id`, or `.eml` files).
   No attachments.
2. Create a secret salt (16+ characters) in a separate file. Never store it with the data.
3. Run, from the project root:

   ```
   python -m decision.anonymize --input PRIVATE/raw.jsonl --output PRIVATE/anonymized.jsonl \
       --review PRIVATE/review.md --salt-file PRIVATE/salt.txt --organizations PRIVATE/orgs.txt
   ```

   This step converts HTML, removes `Re:`/`Fwd:` from subjects, removes quoted threads (a forward with
   no message of its own keeps the forwarded email), and removes signatures. It then replaces personal
   data with `xx…` placeholders (`xxname`, `xxphone`, `xxemail`, `xxurl`, `xxaddress`, `xxpin`, `xxid`,
   `xxfile`, `xxdob`, `xxaadhaar`, `xxpan`, `xxcompany`, `xxcollege`, `xxcity`), hashes sender and
   message ids with the salt, and records `received_month`.
4. **A person reads every entry in `review.md`**: the raw text and the result side by side, plus any
   leftover personal data and possible names. Fix misses by hand. A second person spot-checks 10%.
   Then **delete `review.md`**, because it contains raw text.
5. Two people label each record independently, without seeing model output. Required: `label`.
   Optional fields: `case`, `ambiguous`, `also_mentions`, `template_group`, `language`, and `sample`
   (`natural` for random inbox samples, `balanced_extra` for hand-picked additions).
   Measure their agreement (κ) and resolve disagreements.

Nothing in this step uses the network. Never paste raw email into any online
service or AI assistant.

## 3. Building and freezing the splits

```python
from decision.protocol import make_real_splits, freeze_split
from decision.leakage import leakage_report, format_report

splits, manifest = make_real_splits(records, c_start_month="2026-09", seed=0)
print(format_report(leakage_report(splits, evaluation_set="C")))   # no FAIL allowed
freeze_split(splits["C"], "PRIVATE/C.jsonl")                       # SHA-256 manifest
```

- C contains the emails from `c_start_month` onward. A development email that shares a sender or a
  portal template with C is removed from development; C itself stays intact.
- A, B1 and B2 are split **by group**: emails from the same sender, or with the same template, are
  never separated. The split is stratified by label and uses a fixed seed.
- Leakage checks cover exact duplicates, near-duplicates (token overlap ≥ 0.8), sender groups,
  template groups and the time window. `n/a` means "could not check", not "passed".

## 4. Candidates, seeds and model choice

- Write the list of candidates down **before** running anything. The first one is the current
  decision-v2 configuration.
- Each candidate runs `decision.multiseed.run_candidate(splits_without_C, config)`:
  - 5 seeds (0–4), with an identical protocol for every seed;
  - training on A, early stopping on B1;
  - temperature and review rules fitted on B2 (the fixed policy in `review_thresholds.py`);
  - results reported as mean ± sd.
- Choose on **B1 mean macro-F1**. A difference smaller than about one standard deviation is not
  evidence. Look at the B2 routing numbers before deciding.

## 5. The one final evaluation on C

`decision.evaluation_report.final_evaluation(models_of_chosen_candidate, "PRIVATE/C.jsonl", log_path)`
does the following:

- verifies the SHA-256 and logs the read;
- evaluates all 5 seed models on the **natural** and **balanced** views.

Report:

- accuracy and macro-F1, as mean ± sd;
- per-class precision, recall and F1, and the confusion matrix;
- the unknown-word ratio;
- coverage, review rate, auto accuracy, false-auto rate and lost-applicant rate, with Wilson 95%
  intervals;
- the coverage-vs-precision curve;
- the confidence threshold chosen on **B2**, with its coverage and precision on C.

"≥ 95% precision" counts as **demonstrated** only if the one-sided 95% lower bound is ≥ 0.95. That
needs roughly 50 auto-suggested emails with no errors, or about 120 at 98% observed precision.
Otherwise report "not demonstrated".

**Burn rule:** if anything is changed because of C's results, C is spent. Collect a new C from a
newer time window.

## 6. Synthetic-only demonstration

```
python -m decision.evaluation_report --example
```

This runs every tool on the synthetic fixtures and splits. It saves nothing.
