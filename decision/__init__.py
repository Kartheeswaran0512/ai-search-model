"""
Recruitment email Decision Model: a separate classifier that reuses the
Search Model's building blocks (tokenizer, vocabulary, embeddings,
attention, Transformer block) but has its own vocabulary, labels and
weights. Nothing in here changes the Search Model.

Run from the project root:
    python -m decision.train        train and save to models/decision/
    python -m decision.inference    classify a few sample emails
    python test_decision.py         tests
"""
