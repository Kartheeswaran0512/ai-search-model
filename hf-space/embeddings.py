"""
Embeddings: turn token IDs into vectors of numbers.

    text -> tokenize() -> tokens -> Vocabulary -> token IDs -> TokenEmbedding -> vectors

    "developer"  ->  ID 7  ->  row 7 of the embedding matrix  ->  [0.12, -0.51, 0.33, 0.90]

Why a token ID is not enough
    ID 7 is just a name tag. Nothing about the number 7 says "developer" is
    closer to "engineer" than to "madurai", and ID 8 is not "one more" than
    ID 7. So the model does not do maths on the ID itself. It uses the ID
    only to pick a row of numbers, and those numbers are what it learns.

The embedding matrix
    A table with one row per vocabulary word and embedding_dim columns:

        shape = [vocab_size, embedding_dim]

        row 0  <PAD>      [0.00,  0.00,  0.00,  0.00]   always zeros
        row 1  <UNK>      [...]
        row 2  <NUM>      [...]
        ...
        row 7  developer  [0.12, -0.51,  0.33,  0.90]

    Looking up a token is just reading its row. For a whole sentence:

        token IDs       shape [sequence_length]                  e.g. (9,)
        embeddings      shape [sequence_length, embedding_dim]   e.g. (9, 4)

    Every row has the same length (embedding_dim) because every later layer
    multiplies these vectors by weight matrices of a fixed size. A 4-number
    vector for one word and a 6-number vector for another could not go
    through the same layer.

Random is not trained
    The rows start as random numbers. Right now they mean nothing: two
    related words are no closer than two unrelated ones. Training (a later
    phase) is what nudges the rows so related words end up with similar
    vectors.

Position is separate
    Token embeddings say WHICH word. They say nothing about WHERE it is:
    "jobs in madurai" and "madurai in jobs" give the same three rows.
    PositionalEncoding (below) is a separate table, one row per position.
    It is kept apart on purpose: the token table is learned per word, the
    position table is fixed maths per position, and they are only added
    together as the input to the Transformer (a later phase).
"""

import numpy as np

from tokenizer import PAD_ID, tokenize
from vocabulary import Vocabulary


DEFAULT_EMBEDDING_DIM = 4


class TokenEmbedding:

    def __init__(self, vocab, embedding_dim=DEFAULT_EMBEDDING_DIM, seed=None):
        """
        vocab:          a Phase 2 Vocabulary. Its size sets the number of rows.
        embedding_dim:  numbers per vector (columns).
        seed:           a fixed seed gives the same random matrix every time.
        """
        if not isinstance(vocab, Vocabulary):
            raise TypeError("vocab must be a Vocabulary")

        if not isinstance(embedding_dim, int) or embedding_dim < 1:
            raise ValueError("embedding_dim must be a positive whole number")

        self.vocab = vocab
        self.vocab_size = len(vocab)
        self.embedding_dim = embedding_dim

        # Random starting values, mean 0 and spread 1.
        random = np.random.default_rng(seed)
        self.matrix = random.normal(0.0, 1.0, size=(self.vocab_size, embedding_dim))

        # <PAD> only fills empty places, so it carries no information.
        self.matrix[PAD_ID] = 0.0

    @classmethod
    def from_vocab_file(cls, path, embedding_dim=DEFAULT_EMBEDDING_DIM, seed=None):
        """Build from a vocabulary saved in Phase 2."""
        return cls(Vocabulary.load(path), embedding_dim, seed)

    @property
    def shape(self):
        """(vocab_size, embedding_dim)"""
        return self.matrix.shape

    def vector(self, token_id):
        """One token ID -> its row, shape [embedding_dim]."""
        return self.lookup([token_id])[0]

    def lookup(self, token_ids):
        """
        Token IDs -> vectors.

            [sequence_length]  ->  [sequence_length, embedding_dim]

        The same ID always returns the same row. The result is a copy, so
        changing it does not change the matrix.
        """
        ids = np.asarray(token_ids)

        if ids.size == 0:
            return np.zeros(ids.shape + (self.embedding_dim,))

        if not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Token IDs must be whole numbers")

        # numpy would read -1 as "the last row", and a too-big ID usually
        # means the vocabulary changed after this matrix was made. Both are
        # mistakes, so stop instead of returning the wrong row.
        if ids.min() < 0 or ids.max() >= self.vocab_size:
            raise ValueError(
                f"Token IDs must be between 0 and {self.vocab_size - 1}; "
                f"got {ids.min()} to {ids.max()}"
            )

        return self.matrix[ids]

    def embed_tokens(self, tokens):
        """Tokens -> IDs -> vectors."""
        return self.lookup(self.vocab.encode(tokens))

    def embed_text(self, text):
        """Text -> tokens -> IDs -> vectors."""
        return self.embed_tokens(tokenize(text))


class PositionalEncoding:
    """
    One fixed vector per position (0, 1, 2, ...), shape [max_length, embedding_dim].

    Made with sine and cosine waves of different speeds, so every position
    gets a different pattern and nearby positions get similar ones. Nothing
    here is random or learned, and it does not look at the words at all.

    Position 0 -> [0,      1,       0,      1      ]
    Position 1 -> [0.8415, 0.5403,  0.0100, 0.99995]
    Position 2 -> [0.9093, -0.4161, 0.0200, 0.99980]
    """

    def __init__(self, max_length, embedding_dim=DEFAULT_EMBEDDING_DIM):
        if not isinstance(max_length, int) or max_length < 1:
            raise ValueError("max_length must be a positive whole number")

        if not isinstance(embedding_dim, int) or embedding_dim < 1:
            raise ValueError("embedding_dim must be a positive whole number")

        self.max_length = max_length
        self.embedding_dim = embedding_dim
        self.matrix = positional_encoding(max_length, embedding_dim)

    @property
    def shape(self):
        """(max_length, embedding_dim)"""
        return self.matrix.shape

    def for_length(self, sequence_length):
        """Rows for positions 0 .. sequence_length-1, shape [sequence_length, embedding_dim]."""
        if sequence_length > self.max_length:
            raise ValueError(f"Sequence of {sequence_length} is longer than max_length {self.max_length}")

        return self.matrix[:sequence_length].copy()


def positional_encoding(max_length, embedding_dim):
    """
    Even columns use sine, odd columns cosine:

        PE[pos, 2i]   = sin(pos / 10000^(2i / embedding_dim))
        PE[pos, 2i+1] = cos(pos / 10000^(2i / embedding_dim))
    """
    position = np.arange(max_length)[:, np.newaxis]

    dimension = np.arange(embedding_dim)[np.newaxis, :]

    angle_rates = 1 / np.power(
        10000,
        (2 * (dimension // 2)) / embedding_dim
    )

    angle_radians = position * angle_rates

    encoding = np.zeros((max_length, embedding_dim))

    encoding[:, 0::2] = np.sin(angle_radians[:, 0::2])

    encoding[:, 1::2] = np.cos(angle_radians[:, 1::2])

    return encoding
