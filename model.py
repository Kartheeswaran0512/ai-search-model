"""
The whole untrained model, Phase 1 to Phase 6, in one object.

    text
    -> tokenize()                      tokens (kept: they hold the real words and numbers)
    -> Vocabulary                      token IDs
    -> TokenEmbedding                  (n, d)
    -> + PositionalEncoding            X (n, d)
    -> TransformerEncoderBlock         H (n, d)
    -> IntentHead                      one intent + 4 probabilities
    -> EntityHead                      one BIO tag per token
    -> decode_entities()               entities, with text from the tokens

Every weight is random. predict() runs the arithmetic correctly but its
intent and entities are guesses until training (Phase 7).
"""

import numpy as np

from attention import attention_input, padding_mask
from embeddings import PositionalEncoding, TokenEmbedding
from entity_decoder import decode_entities, group_entities
from entity_head import EntityHead
from intent_head import IntentHead
from tokenizer import PAD, PAD_ID, tokenize
from transformer import TransformerEncoderBlock
from vocabulary import Vocabulary


DEFAULT_MAX_LENGTH = 64

# Each part gets its own seed (seed + offset), so no two parts share
# random numbers. The block uses its seed and seed + 1 internally.
EMBEDDING_SEED_OFFSET = 0
BLOCK_SEED_OFFSET = 10
INTENT_SEED_OFFSET = 20
ENTITY_SEED_OFFSET = 30


def offset_seed(seed, offset):
    return None if seed is None else seed + offset


class SearchModel:

    def __init__(self, vocab, embedding_dim=4, ffn_hidden_dim=None, max_length=DEFAULT_MAX_LENGTH, seed=None):
        if not isinstance(vocab, Vocabulary):
            raise TypeError("vocab must be a Vocabulary")

        self.vocab = vocab
        self.embedding = TokenEmbedding(vocab, embedding_dim, seed=offset_seed(seed, EMBEDDING_SEED_OFFSET))
        self.positions = PositionalEncoding(max_length, embedding_dim)
        self.block = TransformerEncoderBlock(
            embedding_dim, ffn_hidden_dim=ffn_hidden_dim, seed=offset_seed(seed, BLOCK_SEED_OFFSET)
        )
        self.intent_head = IntentHead(embedding_dim, seed=offset_seed(seed, INTENT_SEED_OFFSET))
        self.entity_head = EntityHead(embedding_dim, seed=offset_seed(seed, ENTITY_SEED_OFFSET))

    @classmethod
    def from_vocab_file(cls, path, **settings):
        return cls(Vocabulary.load(path), **settings)

    def predict(self, text, pad_to=None):
        """
        Run the full pipeline on one query.

        pad_to: optionally pad the sequence with <PAD> up to this length
                (for testing that padding changes nothing).
        """
        tokens = tokenize(text)

        if not tokens:
            raise ValueError("The text has no tokens to read")

        token_ids = self.vocab.encode(tokens)

        if pad_to is not None:
            if pad_to < len(token_ids):
                raise ValueError(f"pad_to ({pad_to}) is shorter than the query ({len(token_ids)} tokens)")

            extra = pad_to - len(token_ids)
            tokens = tokens + [PAD] * extra
            token_ids = token_ids + [PAD_ID] * extra

        mask = padding_mask(token_ids)
        X = attention_input(self.embedding, self.positions, token_ids)
        block = self.block.steps(X, mask)
        H = block["output"]

        intent = self.intent_head.steps(H, mask)
        entity = self.entity_head.steps(H, mask)
        entities = decode_entities(tokens, entity["tags"])

        return {
            "text": text,
            "tokens": tokens,
            "token_ids": token_ids,
            "mask": mask,
            "X": X,
            "transformer_output": H,
            "intent": intent["intent"],
            "intent_id": intent["intent_id"],
            "intent_probabilities": intent["probabilities"],
            "intent_steps": intent,
            "entity_tags": entity["tags"],
            "entity_probabilities": entity["probabilities"],
            "entity_steps": entity,
            "entities": entities,
            "entities_by_type": group_entities(entities),
            "trained": False,
        }
