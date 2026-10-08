"""
The fixed label lists for the two heads. A label's ID is its position in
its list, so the order below must never change once a model is trained
(the heads' output columns are these IDs).

Intent: one label for the whole query ("what does the user want?")

    0 job_search   "full time software developer jobs in Madurai"
    1 greeting     "hi", "hello"
    2 help         "what can you do?"
    3 unknown      anything else

Entity: one label per token ("which words are the details?"), BIO style

    B-X  first token of an X    ("software" in "software developer")
    I-X  next token of the same X ("developer")
    O    not part of any entity ("jobs", "in")

    software   developer   jobs   in   madurai      above   30000
    B-ROLE     I-ROLE      O      O    B-LOCATION   O       B-SALARY

B and I are separate so two entities of the same type side by side stay
apart: "B-ROLE I-ROLE B-ROLE" is two roles, not one.
"""


INTENT_LABELS = [
    "job_search",
    "greeting",
    "help",
    "unknown",
]

ENTITY_TYPES = [
    "ROLE",
    "LOCATION",
    "WORK_MODE",
    "JOB_TYPE",
    "SALARY",
]

ENTITY_LABELS = [
    "O",
    "B-ROLE",
    "I-ROLE",
    "B-LOCATION",
    "I-LOCATION",
    "B-WORK_MODE",
    "I-WORK_MODE",
    "B-JOB_TYPE",
    "I-JOB_TYPE",
    "B-SALARY",
    "I-SALARY",
]

OUTSIDE = "O"

INTENT_TO_ID = {label: label_id for label_id, label in enumerate(INTENT_LABELS)}
ENTITY_TO_ID = {label: label_id for label_id, label in enumerate(ENTITY_LABELS)}

NUM_INTENTS = len(INTENT_LABELS)
NUM_ENTITY_LABELS = len(ENTITY_LABELS)


def intent_to_id(label):
    if label not in INTENT_TO_ID:
        raise ValueError(f"Unknown intent {label!r}; expected one of {INTENT_LABELS}")

    return INTENT_TO_ID[label]


def id_to_intent(label_id):
    if not is_valid_id(label_id, NUM_INTENTS):
        raise ValueError(f"Intent ID must be 0 to {NUM_INTENTS - 1}; got {label_id!r}")

    return INTENT_LABELS[label_id]


def entity_to_id(label):
    if label not in ENTITY_TO_ID:
        raise ValueError(f"Unknown entity label {label!r}; expected one of {ENTITY_LABELS}")

    return ENTITY_TO_ID[label]


def id_to_entity(label_id):
    if not is_valid_id(label_id, NUM_ENTITY_LABELS):
        raise ValueError(f"Entity label ID must be 0 to {NUM_ENTITY_LABELS - 1}; got {label_id!r}")

    return ENTITY_LABELS[label_id]


def split_entity_label(label):
    """
    "B-ROLE" -> ("B", "ROLE"), "I-JOB_TYPE" -> ("I", "JOB_TYPE"), "O" -> ("O", None)
    """
    entity_to_id(label)

    if label == OUTSIDE:
        return OUTSIDE, None

    prefix, entity_type = label.split("-", 1)

    return prefix, entity_type


def is_valid_id(label_id, count):
    # bool is a kind of int in Python; True must not mean ID 1
    return isinstance(label_id, int) and not isinstance(label_id, bool) and 0 <= label_id < count
