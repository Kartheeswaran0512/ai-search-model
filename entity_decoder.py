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
               otherwise start a new X entity (an I- with no B- before it
               is treated as a start, so a slightly wrong tag sequence from
               the model still gives the entity instead of losing it)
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

        # if prefix == "I" and current is not None and current["type"] == entity_type:
        #     current["tokens"].append(token)
        #     current["end"] = position
        #     continue

        # current = {"type": entity_type, "tokens": [token], "start": position, "end": position}
        # entities.append(current)
        if prefix == "I":
             if current is not None and current["type"] == entity_type:
                 current["tokens"].append(token)
                 current["end"] = position
             continue

        current = {
          "type": entity_type,
          "tokens": [token],
          "start": position,
          "end": position,
        }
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
