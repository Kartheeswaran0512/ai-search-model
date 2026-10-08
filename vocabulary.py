"""
Vocabulary: the fixed list of words the model knows, and each word's ID.

    vocab = Vocabulary.from_texts(training_texts)   # build once, from training data
    vocab.save("vocab.json")                        # keep it next to the trained weights

    vocab = Vocabulary.load("vocab.json")           # later, for inference
    vocab.encode(tokenize("jobs in Madurai"))       # -> [10, 11, 12]

A word's ID is its position in the list, so the file is just the list in
order. Training and inference must load the same file: the model learns one
embedding row per ID, and if "madurai" moved from ID 12 to ID 13 the model
would read the wrong row.

IDs never change once given:
  - <PAD> = 0, <UNK> = 1, <NUM> = 2 always
  - other words keep the ID they got when first seen
  - add_texts() only appends new words at the end
  - load() refuses a file whose IDs are broken, instead of quietly fixing it
  - save() refuses to overwrite an existing file unless told to
"""

import json
import os

import tokenizer
from tokenizer import NUM, NUM_ID, PAD_ID, SPECIAL_TOKENS, UNK, UNK_ID


FORMAT_VERSION = 1


class Vocabulary:

    def __init__(self, tokens=None):
        """
        tokens: every token in ID order, special tokens first.
        With no tokens, the vocabulary holds only the special tokens.
        """
        if tokens is None:
            tokens = list(SPECIAL_TOKENS)

        check_tokens(tokens)

        self.tokens = list(tokens)
        self.token_to_id_map = {token: token_id for token_id, token in enumerate(self.tokens)}

    # -------------------------
    # Building
    # -------------------------

    @classmethod
    def from_texts(cls, texts):
        """
        Build from training texts. Uses the tokenizer's create_vocab, so IDs
        follow the same rule: special tokens first, then each word in the
        order it is first seen. Numbers are not added (they all use <NUM>).
        """
        word_to_id = tokenizer.create_vocab(texts)

        tokens = sorted(word_to_id, key=word_to_id.get)

        return cls(tokens)

    def add_texts(self, texts):
        """
        Add words from more texts. New words go at the end; words already
        known keep their IDs. Returns the list of words that were added.
        """
        added = []

        for text in texts:
            for token in tokenizer.tokenize(text):
                if tokenizer.is_number(token) or token in self.token_to_id_map:
                    continue

                self.token_to_id_map[token] = len(self.tokens)
                self.tokens.append(token)
                added.append(token)

        return added

    # -------------------------
    # Lookup
    # -------------------------

    def __len__(self):
        return len(self.tokens)

    def __contains__(self, token):
        return token in self.token_to_id_map

    def token_to_id(self, token):
        """Word -> ID. Numbers give <NUM>, unknown words give <UNK>."""
        return self.encode([token])[0]

    def id_to_token(self, token_id):
        """ID -> word. An ID outside the vocabulary gives <UNK>."""
        if isinstance(token_id, int) and 0 <= token_id < len(self.tokens):
            return self.tokens[token_id]

        return UNK

    def encode(self, tokens):
        """Tokens -> IDs, the same way tokenizer.encode() does."""
        return tokenizer.encode(tokens, self.token_to_id_map)

    def decode(self, token_ids):
        """IDs -> tokens, the same way tokenizer.decode() does (skips <PAD>)."""
        return tokenizer.decode(token_ids, self.token_to_id_map)

    def encode_text(self, text):
        """Shortcut: text -> tokens -> IDs."""
        return self.encode(tokenizer.tokenize(text))

    @property
    def pad_id(self):
        return PAD_ID

    @property
    def unk_id(self):
        return UNK_ID

    @property
    def num_id(self):
        return NUM_ID

    # -------------------------
    # Save / load
    # -------------------------

    def to_dict(self):
        return {
            "format_version": FORMAT_VERSION,
            "size": len(self.tokens),
            "tokens": self.tokens,
        }

    def save(self, path, overwrite=False):
        """
        Write the vocabulary as JSON. The same vocabulary always writes the
        same file.

        An existing file is not replaced unless overwrite=True, because a
        trained model depends on the IDs in it.
        """
        if os.path.exists(path) and not overwrite:
            raise FileExistsError(
                f"{path} already exists. Pass overwrite=True to replace it."
            )

        with open(path, "w", encoding="utf-8", newline="\n") as file:
            json.dump(self.to_dict(), file, ensure_ascii=False, indent=2)
            file.write("\n")

    @classmethod
    def load(cls, path):
        """Read a file written by save(). Raises ValueError if it is broken."""
        with open(path, encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict) or data.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"{path} is not a vocabulary file (format_version {FORMAT_VERSION})")

        tokens = data.get("tokens")

        if not isinstance(tokens, list):
            raise ValueError(f"{path} has no token list")

        if data.get("size") != len(tokens):
            raise ValueError(f"{path} says size {data.get('size')} but has {len(tokens)} tokens")

        return cls(tokens)

    def __eq__(self, other):
        return isinstance(other, Vocabulary) and self.tokens == other.tokens

    def __repr__(self):
        return f"Vocabulary(size={len(self.tokens)})"


def check_tokens(tokens):
    """
    Make sure a token list is safe to use, and raise ValueError if not:
    special tokens in their fixed places, every token a non-empty string,
    no token twice, no plain numbers.
    """
    if list(tokens[:len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
        raise ValueError(
            f"The first tokens must be {SPECIAL_TOKENS} "
            f"(<PAD>={PAD_ID}, <UNK>={UNK_ID}, <NUM>={NUM_ID})"
        )

    seen = set()

    for token_id, token in enumerate(tokens):
        if not isinstance(token, str) or token == "":
            raise ValueError(f"Token at ID {token_id} is not a word: {token!r}")

        if token in seen:
            raise ValueError(f"Token {token!r} appears twice")

        if tokenizer.is_number(token):
            raise ValueError(f"Token {token!r} is a number; numbers use {NUM}")

        seen.add(token)
