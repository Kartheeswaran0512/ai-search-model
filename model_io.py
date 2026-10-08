"""
Save and load a trained SearchModel.

The vocabulary and learned weights are saved together because embedding
row IDs depend on the exact vocabulary order.
"""

import json
import os

import numpy as np

from model import SearchModel
from vocabulary import Vocabulary


FORMAT_VERSION = 1


def _parameters(model):
    """Return every learnable NumPy parameter in one dictionary."""
    return {
        # Token embedding
        "embedding.matrix": model.embedding.matrix,

        # Self-attention
        "attention.Wq": model.block.attention.Wq,
        "attention.Wk": model.block.attention.Wk,
        "attention.Wv": model.block.attention.Wv,

        # First LayerNorm
        "norm_1.gamma": model.block.norm_1.gamma,
        "norm_1.beta": model.block.norm_1.beta,

        # Feed-forward network
        "ffn.W1": model.block.feed_forward.W1,
        "ffn.b1": model.block.feed_forward.b1,
        "ffn.W2": model.block.feed_forward.W2,
        "ffn.b2": model.block.feed_forward.b2,

        # Second LayerNorm
        "norm_2.gamma": model.block.norm_2.gamma,
        "norm_2.beta": model.block.norm_2.beta,

        # Intent head
        "intent.W": model.intent_head.W,
        "intent.b": model.intent_head.b,

        # Entity head
        "entity.W": model.entity_head.W,
        "entity.b": model.entity_head.b,
    }


def save_model(model, directory, overwrite=False):
    """
    Save vocabulary, configuration and learned weights.
    """
    if not isinstance(model, SearchModel):
        raise TypeError("model must be a SearchModel")

    if os.path.exists(directory) and not overwrite:
        raise FileExistsError(
            f"{directory} already exists. Pass overwrite=True to replace it."
        )

    os.makedirs(directory, exist_ok=True)

    vocab_path = os.path.join(directory, "vocab.json")
    weights_path = os.path.join(directory, "model_weights.npz")
    config_path = os.path.join(directory, "model_config.json")

    # Save vocabulary.
    model.vocab.save(vocab_path, overwrite=True)

    # Save every learned parameter.
    np.savez(weights_path, **_parameters(model))

    # Save architecture settings needed to rebuild the model.
    config = {
        "format_version": FORMAT_VERSION,
        "embedding_dim": model.embedding.embedding_dim,
        "attention_dim": model.block.attention_dim,
        "ffn_hidden_dim": model.block.ffn_hidden_dim,
        "max_length": model.positions.max_length,
    }

    with open(config_path, "w", encoding="utf-8", newline="\n") as file:
        json.dump(config, file, indent=2)
        file.write("\n")

    return {
        "directory": directory,
        "vocab": vocab_path,
        "weights": weights_path,
        "config": config_path,
    }


def _load_config(path):
    with open(path, encoding="utf-8") as file:
        config = json.load(file)

    if not isinstance(config, dict):
        raise ValueError("Model config must be an object")

    if config.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported model config format: {config.get('format_version')}"
        )

    required = [
        "embedding_dim",
        "attention_dim",
        "ffn_hidden_dim",
        "max_length",
    ]

    for key in required:
        if key not in config:
            raise ValueError(f"Model config is missing {key!r}")

    return config


def load_model(directory):
    """
    Load a previously saved SearchModel.
    """
    vocab_path = os.path.join(directory, "vocab.json")
    weights_path = os.path.join(directory, "model_weights.npz")
    config_path = os.path.join(directory, "model_config.json")

    for path in [vocab_path, weights_path, config_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing model artifact: {path}")

    vocab = Vocabulary.load(vocab_path)
    config = _load_config(config_path)

    model = SearchModel(
        vocab,
        embedding_dim=config["embedding_dim"],
        ffn_hidden_dim=config["ffn_hidden_dim"],
        max_length=config["max_length"],
        seed=0,
    )

    with np.load(weights_path) as weights:
        parameters = _parameters(model)

        expected = set(parameters)
        actual = set(weights.files)

        missing = expected - actual
        extra = actual - expected

        if missing:
            raise ValueError(
                f"Model weights are missing parameters: {sorted(missing)}"
            )

        if extra:
            raise ValueError(
                f"Model weights contain unexpected parameters: {sorted(extra)}"
            )

        for name, parameter in parameters.items():
            saved = weights[name]

            if saved.shape != parameter.shape:
                raise ValueError(
                    f"Shape mismatch for {name}: "
                    f"saved {saved.shape}, expected {parameter.shape}"
                )

            parameter[...] = saved

    return model