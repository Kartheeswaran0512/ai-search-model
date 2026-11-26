"""
The fixed label list for the Decision Model. A label's ID is its position
in DECISION_LABELS, so the order must never change once a model is trained
(the head's output columns are these IDs). A saved model also stores its
label list, and loading refuses a mismatch.

    0 developer   applying for a developer / software engineering role
    1 tester      applying for a QA / testing role
    2 ui_ux       applying for a UI / UX / product design role
    3 hr          applying for an HR role (NOT "an email sent by HR")
    4 other       not an application, spam, unrelated, unclear, or a role
                  outside the four above (accountant, driver, sales, ...)

The label is the role the applicant is APPLYING FOR, not every skill they
mention: "QA engineer who also knows some Java" applying for a QA job is
tester. See data/recruitment/LABELING_GUIDE.md.
"""


DECISION_LABELS = [
    "developer",
    "tester",
    "ui_ux",
    "hr",
    "other",
]

DISPLAY_NAMES = {
    "developer": "Developer",
    "tester": "Tester",
    "ui_ux": "UI/UX",
    "hr": "HR",
    "other": "Other",
}

LABEL_TO_ID = {label: label_id for label_id, label in enumerate(DECISION_LABELS)}

NUM_CLASSES = len(DECISION_LABELS)


def label_to_id(label):
    if label not in LABEL_TO_ID:
        raise ValueError(f"Unknown label {label!r}; expected one of {DECISION_LABELS}")

    return LABEL_TO_ID[label]


def id_to_label(label_id):
    # bool is a kind of int in Python; True must not mean ID 1
    if not isinstance(label_id, int) or isinstance(label_id, bool) or not 0 <= label_id < NUM_CLASSES:
        raise ValueError(f"Label ID must be 0 to {NUM_CLASSES - 1}; got {label_id!r}")

    return DECISION_LABELS[label_id]
