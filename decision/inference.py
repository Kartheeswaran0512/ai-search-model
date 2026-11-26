"""
Classify recruitment emails with the saved Decision Model.

The model is loaded once and kept (not re-read from disk on every call).

    from decision.inference import classify
    classify("I have 2 years of React Native and TypeScript experience.")
    -> {"label": "developer", "display_label": "Developer", "confidence": 0.96,
        "margin": 0.94, "status": "auto", "review_reasons": [],
        "probabilities": {...}, "model_version": "decision-v1", ...}

Run from the project root:
    python -m decision.inference
"""

from decision.model_io import DEFAULT_DIRECTORY, load_model


_models = {}


def get_model(directory=DEFAULT_DIRECTORY):
    if directory not in _models:
        _models[directory] = load_model(directory)

    return _models[directory]


def classify(text, subject=None, directory=DEFAULT_DIRECTORY):
    """
    One email -> decision. subject, if given, is put in front of the text
    by model.compose_input, the same function the training data goes through.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")

    return get_model(directory).predict(text, subject=subject)


def format_probabilities(probabilities):
    """For display only: sorted, as whole percentages. May not add to exactly 100."""
    ordered = sorted(probabilities.items(), key=lambda item: -item[1])

    return ", ".join(f"{label} {p:.0%}" for label, p in ordered)


if __name__ == "__main__":
    samples = [
        "I have 2 years of React Native and TypeScript experience.",
        "I am a manual tester looking for a QA job.",
        "Applying for the UX designer role, my Figma portfolio is attached.",
        "I am an HR executive with experience in recruitment and payroll.",
        "Get 50 percent off on all shoes this weekend!",
        "Your interview with the HR team is scheduled for Monday.",
        "I want a job.",
        "I am a plumber with 5 years experience.",
    ]

    for text in samples:
        result = classify(text)

        print(f"{text}")
        print(f"  -> {result['display_label']} ({result['confidence']:.2f}, margin {result['margin']:.2f}, "
              f"{result['status']}{': ' + '; '.join(result['review_reasons']) if result['review_reasons'] else ''})")
        print(f"     {format_probabilities(result['probabilities'])}")
