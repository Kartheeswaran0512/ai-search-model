"""
Intent and entity extraction with a local LLM (qwen3:0.6b) served by Ollama.

Unlike the trained Search Model (model/, labels.py), the LLM is not limited to
the job-search labels: it names the intent and the entity keys itself.

    "I need vivo model 400"
    -> {"intent": "product_search", "entities": {"brand": "vivo", "model": "400"}}

Needs a running Ollama server with the model pulled:

    ollama pull qwen3:0.6b

The server address comes from OLLAMA_HOST (default http://127.0.0.1:11434).
"""

import json

import httpx
import ollama


MODEL = "qwen3:0.6b"
TIMEOUT_SECONDS = 60

SYSTEM = """Return only JSON: {"intent": "...", "entities": {...}}
Example: "I need vivo model 400" -> {"intent":"product_search","entities":{"brand":"vivo","model":"400"}}"""

# Ollama constrains generation to this schema, so the reply always has this shape.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string"},
        "entities": {
            "type": "object",
            "additionalProperties": {"type": "string"},
        },
    },
    "required": ["intent", "entities"],
}

_client = ollama.Client(timeout=TIMEOUT_SECONDS)


class LLMIntentError(RuntimeError):
    """Ollama could not be reached, failed, or replied with something other than the expected JSON."""


def extract_intent(query: str) -> dict:
    try:
        response = _client.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": query},
            ],
            format=RESPONSE_SCHEMA,
            # qwen3 reasons before answering by default, and "/no_think" in the
            # system prompt does not stop it. Thinking took ~15-20 s per query
            # instead of ~2 s, with no better answers for this task.
            think=False,
            options={"num_ctx": 2048, "temperature": 0},
        )
    except (ConnectionError, ollama.ResponseError, httpx.HTTPError) as error:
        raise LLMIntentError(f"Ollama request failed: {error}") from error

    content = response.message.content

    try:
        result = json.loads(content)
    except (TypeError, ValueError) as error:
        raise LLMIntentError(f"LLM did not return JSON: {content!r}") from error

    if (
        not isinstance(result, dict)
        or not isinstance(result.get("intent"), str)
        or not isinstance(result.get("entities"), dict)
    ):
        raise LLMIntentError(f"LLM returned JSON without a string intent and an entities object: {content!r}")

    return {"intent": result["intent"], "entities": result["entities"]}


if __name__ == "__main__":
    for query in [
        "I need vivo model 400",
        "remote java developer jobs above 50000",
        "hello",
    ]:
        print(query, "->", extract_intent(query))
