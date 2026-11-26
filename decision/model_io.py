"""
Save and load a trained DecisionModel, in its OWN directory.

    models/decision/
        vocab.json           the Decision Model's vocabulary
        model_weights.npz    its weights
        model_config.json    sizes, label list, version, review rules

Never the Search Model's model/ directory: save_model refuses it.
"""

import json
import os

import numpy as np

from vocabulary import Vocabulary

from decision.backward import parameters
from decision.model import DecisionModel


FORMAT_VERSION = 1

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_DIRECTORY = os.path.join(PROJECT_ROOT, "models", "decision")

# The Search Model's directory. The Decision Model must never be written there.
SEARCH_MODEL_DIRECTORY = os.path.join(PROJECT_ROOT, "model")

REQUIRED_CONFIG = [
    "embedding_dim",
    "attention_dim",
    "ffn_hidden_dim",
    "max_length",
    "labels",
    "model_version",
    "review_rules",
]


def file_paths(directory):
    return {
        "vocab": os.path.join(directory, "vocab.json"),
        "weights": os.path.join(directory, "model_weights.npz"),
        "config": os.path.join(directory, "model_config.json"),
    }


def save_model(model, directory=DEFAULT_DIRECTORY, overwrite=False):
    if not isinstance(model, DecisionModel):
        raise TypeError("model must be a DecisionModel")

    if os.path.normcase(os.path.abspath(directory)) == os.path.normcase(SEARCH_MODEL_DIRECTORY):
        raise ValueError(f"{directory} is the Search Model's directory; save the Decision Model elsewhere")

    if os.path.exists(directory) and not overwrite:
        raise FileExistsError(f"{directory} already exists. Pass overwrite=True to replace it.")

    os.makedirs(directory, exist_ok=True)
    paths = file_paths(directory)

    model.vocab.save(paths["vocab"], overwrite=True)
    np.savez(paths["weights"], **parameters(model))

    config = {
        "format_version": FORMAT_VERSION,
        "model_type": "decision",
        "embedding_dim": model.embedding.embedding_dim,
        "attention_dim": model.block.attention_dim,
        "ffn_hidden_dim": model.block.ffn_hidden_dim,
        "max_length": model.max_length,
        "labels": model.labels,
        "model_version": model.model_version,
        "review_rules": model.review_rules,
        "temperature": model.temperature,
        # Where the temperature and the review rules came from (set by training)
        "calibration": getattr(model, "calibration_info", None),
    }

    with open(paths["config"], "w", encoding="utf-8", newline="\n") as file:
        json.dump(config, file, indent=2)
        file.write("\n")

    return dict(paths, directory=directory)


def load_config(path):
    with open(path, encoding="utf-8") as file:
        config = json.load(file)

    if not isinstance(config, dict) or config.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path} is not a Decision Model config (format_version {FORMAT_VERSION})")

    if config.get("model_type") != "decision":
        raise ValueError(f"{path} is not a Decision Model config (model_type {config.get('model_type')!r})")

    for key in REQUIRED_CONFIG:
        if key not in config:
            raise ValueError(f"{path} is missing {key!r}")

    return config


def load_model(directory=DEFAULT_DIRECTORY):
    paths = file_paths(directory)

    for path in paths.values():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing Decision Model file: {path}")

    config = load_config(paths["config"])

    model = DecisionModel(
        Vocabulary.load(paths["vocab"]),
        labels=config["labels"],
        embedding_dim=config["embedding_dim"],
        ffn_hidden_dim=config["ffn_hidden_dim"],
        max_length=config["max_length"],
        seed=0,
        model_version=config["model_version"],
        review_rules=config["review_rules"],
        # decision-v1 configs have no temperature: uncalibrated
        temperature=config.get("temperature", 1.0),
    )
    model.calibration_info = config.get("calibration")

    with np.load(paths["weights"]) as weights:
        current = parameters(model)

        missing = set(current) - set(weights.files)
        extra = set(weights.files) - set(current)

        if missing or extra:
            raise ValueError(f"Weights do not match the model (missing {sorted(missing)}, extra {sorted(extra)})")

        for name, array in current.items():
            if weights[name].shape != array.shape:
                raise ValueError(f"Shape mismatch for {name}: saved {weights[name].shape}, expected {array.shape}")

            array[...] = weights[name]

    return model
