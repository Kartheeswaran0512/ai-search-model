"""
BIO decoder: tokens + tags -> entities. Plain rules, no model and no numpy.

    tokens  software  developer  jobs  in  madurai     above  30000
    tags    B-ROLE    I-ROLE     O     O   B-LOCATION  O      B-SALARY

    -> ROLE     "software developer"   tokens 0-1
       LOCATION "madurai"              token  4
       SALARY   "30000"                token  6

Rules, one token at a time:
    B-X        start a new X entity (closing any open one)
    I-X        continue the open entity if it is also X;
               otherwise it is not valid BIO and is treated like O: the
               token is dropped and any open entity is closed. Starting a
               new entity there would turn a stray tag from the model into
               a junk entity ("book a movie ticket" -> ROLE "movie"), and
               the connector would search for it.
    O          close any open entity
    None       a <PAD> position: close any open entity, never part of one

The text comes from the tokenizer's tokens, not from token IDs, so a
number the model saw only as <NUM> keeps its real value ("30000").
"""

from labels import OUTSIDE, split_entity_label


def decode_entities(tokens, tags):
    """
    Returns a list of entities in sentence order:
        {"type": "ROLE", "text": "software developer", "start": 0, "end": 1,
         "tokens": ["software", "developer"]}
    start and end are token positions (end included).
    """
    tokens = list(tokens)
    tags = list(tags)

    if len(tokens) != len(tags):
        raise ValueError(f"Need one tag per token; got {len(tokens)} tokens and {len(tags)} tags")

    entities = []
    current = None

    for position, (token, tag) in enumerate(zip(tokens, tags)):
        if tag is None or tag == OUTSIDE:
            current = None
            continue

        prefix, entity_type = split_entity_label(tag)

        if prefix == "I":
            if current is not None and current["type"] == entity_type:
                # I-X continues the open X entity
                current["tokens"].append(token)
                current["end"] = position
            else:
                # Stray I-X (no open X): treated like O, so it also closes
                # the open entity and a later I- cannot join across it
                current = None
            continue

        # B-X: start a new X entity
        current = {"type": entity_type, "tokens": [token], "start": position, "end": position}
        entities.append(current)

    for entity in entities:
        entity["text"] = " ".join(entity["tokens"])

    return [
        {"type": e["type"], "text": e["text"], "start": e["start"], "end": e["end"], "tokens": e["tokens"]}
        for e in entities
    ]


def group_entities(entities):
    """[{type, text, ...}, ...] -> {"ROLE": ["software developer"], "LOCATION": ["madurai"]}"""
    grouped = {}

    for entity in entities:
        grouped.setdefault(entity["type"], []).append(entity["text"])

    return grouped
