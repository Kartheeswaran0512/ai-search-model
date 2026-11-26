
"""
Run inference using the permanently saved trained model.
"""

from model_io import load_model


MODEL_DIRECTORY = "model"


def predict(text):
    """Load the saved model and predict intent/entities for one query."""
    model = load_model(MODEL_DIRECTORY)
    return model.predict(text)


if __name__ == "__main__":
    queries = [
        "python developer jobs in Madurai",
        "hello",
        "recipe for biryani",
        "book a movie ticket",
    ]

    for query in queries:
        result = predict(query)

        print("=" * 60)
        print("Query:", query)
        print("Intent:", result["intent"])
        print("Entities:", result["entities"])
        print("Entities by type:", result["entities_by_type"])

