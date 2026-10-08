# Recruitment email labeling guide

One label per email: **the role the sender is applying for**. Not every skill
they mention, and not who sent the email.

| Label | Use when | Examples |
|---|---|---|
| `developer` | Applying for a developer / software engineering role | frontend, backend, full stack, React Native, Android/iOS, embedded, developer intern |
| `tester` | Applying for a QA / testing role | manual tester, QA automation, SDET, performance/security testing, QA lead |
| `ui_ux` | Applying for a UI, UX or product design role | UI designer, UX researcher, product designer, interaction designer |
| `hr` | Applying for an HR role | HR executive, recruiter, talent acquisition, HR generalist, payroll/HR ops |
| `other` | Anything else | spam, promotions, newsletters, invoices, meeting mails, auto-replies, emails **sent by** HR, unclear "any job" requests, roles outside the four above |

## Rules for hard cases

1. **Mixed experience → the role applied for.** "1 year dev + 1 year testing,
   applying for developer" is `developer`; "former Java developer applying for QA"
   is `tester`.
2. **`hr` means applying for an HR job.** An interview invite, offer letter or
   rejection *from* an HR team is `other`. "Dear HR, I am applying for the web
   developer role" is `developer`.
3. **A recruiter who hires developers is `hr`**, even though the email is full of
   "developer" and "tester".
4. **Tech words in a non-application are `other`**: job-alert spam, newsletters,
   course ads, agencies offering developers.
5. **Frontend developer vs UI designer → the role applied for.** A frontend
   developer who does some Figma is `developer`; one applying for a UI designer
   role is `ui_ux`.
6. **Graphic designer**: `ui_ux` only when applying for UI/app/web design; print
   and branding work (brochures, logos, packaging) is `other`.
7. **No role named** ("any job", "did you get my resume?") is `other`.
8. **Subject counts.** "Subject: Manual Tester - Resume / Body: PFA my resume" is
   `tester`. The same body with subject "Resume" names no role, so it is `other`.
9. **Emails that only mention HR are `other`**: leave requests to HR, HR policy
   announcements, timesheet reminders, a referral sent to HR.
10. **Recruiter outreach is `other`**: "Hello from HR, we have a QA opening, are
    you interested?" is written by the company, not by an applicant.
11. **Software-sounding roles outside the four are `other`**: business analyst,
    data analyst, project manager, system/network admin, civil/mechanical
    "design engineer", content writer.
12. **Boilerplate is not evidence**: "immediate joiner", "notice period",
    "current CTC", "Dear HR", "write" appear in every class; label by the role.

## Fields

```json
{"id": "dev-0001", "subject": "optional", "text": "...", "label": "developer",
 "source": "synthetic", "case": "react_native"}
```

- `id`: unique, prefix by label (`dev-`, `tst-`, `uix-`, `hr-`, `oth-`; holdout `ho-dev-` ...).
- `source`: `synthetic` (written for development) or `real_anonymized`
  (a real email with names, phone numbers, emails and companies removed).
- `case`: optional short tag for the kind of example, used to read errors by group.
- Exact duplicates (same text after tokenizing) are rejected on load.

## Files and what they may be used for

| File | Examples | Use |
|---|---|---|
| `recruitment.jsonl` | 200 (v1) | split as in v1: train / held-back / `dev_test_v1` |
| `recruitment_additions_v2.jsonl` | 200 (Phase 2.5) | 60% train, 40% held-back |
| `holdout_v1.jsonl` | 100 | **untouched** final evaluation only |

- The held-back pool is split 50/50 into `validation` (early stopping only) and
  `calibration` (temperature and review thresholds only).
- `dev_test_v1` (30 examples) was inspected during v1 development: it is
  **contaminated** and reported for comparison only, never used to choose anything.
- `holdout_v1` is read only by `decision/evaluate_holdout.py`, which logs every
  run to `reports/holdout_v1_runs.log`. Once its results have been used to change
  the model, it is no longer untouched and a new holdout must be written.

## Honest limits of the current data

All 500 examples are synthetic, written by one author (the additions and the
holdout were written to target known weak spots, and the holdout in a
deliberately different, more email-like voice, but by the same author).
Scores on this data show the code works and the model can separate these
classes; they say nothing about accuracy on real inboxes. A test set of real,
anonymized emails is needed before any real-world claim.
