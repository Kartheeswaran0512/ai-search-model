# AI Search Model

A Transformer encoder written from scratch in NumPy, with no deep-learning framework. It turns a short typed query into an intent and structured entities. It was built for job search: "remote java developer jobs above 50000" becomes a work mode, a role and a salary filter.

Every part is written by hand: tokenizer, embeddings, attention, LayerNorm, loss, backpropagation and the Adam optimizer. The gradients are checked against numerical gradients.

The model is live in two products:

- **WorkDu** (job portal): it runs as a FastAPI service behind an isolated Laravel connector in WorkDu. If the AI fails, WorkDu falls back to its normal keyword search.
- **LeadAtoZ**: the same model turns product requests into intent and entities JSON. See [LeadAtoZ usage](#leadatoz-usage).

## Overview

```text
"remote java developer jobs above 50000"
        │
        ▼
{"intent": "job_search",
 "entities": {"WORK_MODE": ["remote"], "ROLE": ["java developer"], "SALARY": ["50000"]},
 "salary_operator": "above"}
```

The model only parses the query; it never searches. In WorkDu, the connector turns the model's answer into filters for WorkDu's existing job search, which still decides which jobs match. The service contract is in [API_CONTRACT.md](API_CONTRACT.md). The integration design is in [WORKDU_INTEGRATION_PLAN.md](WORKDU_INTEGRATION_PLAN.md).

## Features

- **Intent classification** into `job_search`, `greeting`, `help` and `unknown`.
- **Entity extraction** with 11 BIO tags for `ROLE`, `LOCATION`, `WORK_MODE`, `JOB_TYPE` and `SALARY`. Strict decoding: a stray `I-` tag with no open entity of the same type is dropped, not turned into a junk entity.
- **Query-aware tokenizer**: `30,000` and `1,00,000` become one number, `30k` becomes `30 k`, `full-time` becomes `full time`, and skill names such as `c++`, `c#`, `node.js` and `.net` stay whole. It also handles Unicode vowel signs, for example in Tamil. All numbers share one `<NUM>` ID, but the real value comes back in the output.
- **Unseen-word test**: queries that contain `plumber`, `pharmacist`, `welder`, `coimbatore`, `trichy` or `salem` always go to the test set. Those words never enter the vocabulary, so the model sees them as `<UNK>`.
- **Early stopping** on a validation set. The test set is evaluated once, after the best checkpoint is restored.
- **FastAPI endpoint** `POST /api/ai-search/test`. It adds a rule-based `salary_operator` (`between`, `above`/`over`, `below`/`under`), matched as whole words.
- **LLM endpoint** `POST /search`. It sends the query to `qwen3:0.6b` on a local Ollama server ([llm_intent.py](llm_intent.py)). The LLM is not limited to the job-search labels: it chooses the intent and entity names itself.

## Architecture

The model is a single post-norm encoder block with one attention head, followed by two output heads.

```text
text
 ├─ tokenize()               lower-case tokens; real words and numbers kept for output
 ├─ Vocabulary               token IDs  (<PAD>=0, <UNK>=1, <NUM>=2)
 ├─ TokenEmbedding           (n, 16), learned
 ├─ + PositionalEncoding     fixed sine/cosine
 ├─ TransformerEncoderBlock  (post-norm, 1 layer, 1 head)
 │      self-attention with padding mask → add → LayerNorm
 │      feed-forward 16 → 64 → 16 (ReLU) → add → LayerNorm
 ├─ IntentHead               mean-pool → linear → softmax over 4 intents
 ├─ EntityHead               per token → linear → softmax over 11 BIO tags
 ├─ decode_entities()        BIO tags → entity spans (text taken from the original tokens)
 └─ api.py                   + rule-based salary_operator → JSON response
```

### Training

- **Loss**: intent cross-entropy plus `entity_weight` × per-token cross-entropy. `<PAD>` positions are masked out.
- **Backpropagation**: written by hand in [backward.py](backward.py) and checked against central-difference numerical gradients.
- **Optimizers**: Adam (default) and SGD.

### WorkDu integration (live)

```text
WorkDu → isolated Laravel connector → POST /api/ai-search/test (FastAPI)
  → validated filters → WorkDu's existing job search
AI fails (error, timeout or invalid response) → normal keyword search
```

## Tech Stack

| Area | Used |
|---|---|
| Language | Python 3.10+ (tested with 3.12; `metrics.py` uses `zip(strict=True)`, which needs 3.10) |
| Model math, training, inference | NumPy only. No PyTorch, TensorFlow or scikit-learn |
| API | FastAPI + Pydantic, served by an ASGI server such as Uvicorn |
| LLM (`POST /search` only) | `qwen3:0.6b` served by [Ollama](https://ollama.com), called with the `ollama` Python package |
| API client example | requests (`connector_test.py`) |
| Model files | `vocab.json`, `model_weights.npz`, `model_config.json` |
| Tests | Plain Python scripts with their own runner (no pytest) |

## Setup

Run every command from the project folder, the one that contains `api.py`.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

`requirements.txt` pins the versions the project was tested with: NumPy, FastAPI, Pydantic, Uvicorn, ollama and requests. Trained weights are included in `model/`, so you don't need to train anything before running inference.

`POST /search` also needs a running Ollama server with the model pulled:

```bash
ollama pull qwen3:0.6b
```

The client connects to `OLLAMA_HOST` (default `http://127.0.0.1:11434`). Only `/search` uses Ollama, so `POST /api/ai-search/test` keeps working when Ollama is not running.

## Usage

Predict a few sample queries:

```bash
python inference.py
```

Run the API:

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```

```bash
curl -X POST http://127.0.0.1:8000/api/ai-search/test \
     -H "Content-Type: application/json" \
     -d '{"query": "python developer jobs between 30000 and 50000"}'
```

Output from the included model:

```json
{"intent": "job_search",
 "entities": {"ROLE": ["python developer"], "SALARY": ["30000", "50000"]},
 "salary_operator": "between"}
```

| Request | Result |
|---|---|
| empty or whitespace-only `query` | HTTP 400 `{"detail": "Query cannot be empty"}` |
| `"hello"` | `{"intent": "greeting", "entities": {}}` |
| `"book a movie ticket"` | `{"intent": "unknown", "entities": {}}` |

With the API running, `python connector_test.py` sends sample queries and turns each response into WorkDu-style filters (`keyword`, `location`, `is_remote`, `price_min`, `price_max`, ...).

### LLM search (`POST /search`)

```bash
curl -X POST http://127.0.0.1:8000/search \
     -H "Content-Type: application/json" \
     -d '{"query": "I need vivo model 400"}'
```

```json
{"intent": "product_search", "entities": {"brand": "vivo", "model": "400"}}
```

The response always has a string `intent` and an `entities` object with string values. The intent and entity names come from the LLM, not from `labels.py`, so they are not fixed. For example, `"hello"` gave `{"intent": "hello", "entities": {"user": "hello"}}`. Each request took about 1 to 2.5 seconds on the machine listed under [Performance](#performance).

| Request | Result |
|---|---|
| empty or whitespace-only `query` | HTTP 400 `{"detail": "Query cannot be empty"}` |
| Ollama not running, model not pulled, or a reply that is not the expected JSON | HTTP 503 with the reason in `detail` |

To try the LLM without the API: `python llm_intent.py`.

Retrain:

```bash
python train.py          # Adam; overwrites model/
python train.py --sgd    # same run with plain SGD, for comparison
```

Training is deterministic (seed 0). `python train.py` rebuilds the same weights that are already in `model/`.

Run the tests:

```bash
python run_all_tests.py            # one line per suite
python run_all_tests.py --verbose  # full output
python test_backward.py            # any single suite
```

## LeadAtoZ usage

The same model is connected to LeadAtoZ, where it turns product requests into intent and entities JSON.

Input:

```text
I need vivo model 400
```

Output (the actual response from the model in `model/`):

```json
{"intent": "job_search", "entities": {"SALARY": ["400"]}}
```

The model uses the job-search labels from [labels.py](labels.py) for every request, and it was trained only on job-search queries. In this example, `vivo` and `model` are not in its vocabulary, so it returns the `job_search` intent and tags `400` as `SALARY`.

## Results

These numbers are for **job-search queries only** (`data/job_queries.jsonl`). The model has not been evaluated on LeadAtoZ product requests or on real user traffic. All queries are hand-written and the test set is small, so read these as evidence that the code works and the model learns this data, not as real-world accuracy.

| | |
|---|---|
| Parameters | 5,151 |
| Vocabulary | 121 tokens (built from the training split only) |
| Size | embedding 16, FFN hidden 64, max length 64, 1 block, 1 head |
| Data | 124 hand-labelled queries: 84 `job_search`, 14 `greeting`, 12 `help`, 14 `unknown` |
| Split | 82 train, 17 validation, 25 test |
| Training | Adam, learning rate 0.01, batch 8, up to 40 epochs, patience 5. Stopped at epoch 19; best epoch 14 |

| Metric | Train | Validation | Test |
|---|---|---|---|
| Intent accuracy | 1.00 | 0.76 | **0.84** (21 of 25) |
| Token tag accuracy | 1.00 | 0.86 | 0.87 |
| Entity span precision | 1.00 | 0.90 | 0.97 |
| Entity span recall | 1.00 | 0.78 | 0.74 |
| Entity span F1 | 1.00 | 0.84 | **0.84** |

Test F1 by entity type: ROLE 0.87, LOCATION 0.74, JOB_TYPE 0.86, SALARY 0.80, WORK_MODE 1.00.

- These numbers come from evaluating the saved model on the split defined in `dataset.py`. `python train.py` produces the same weights and prints the same numbers.
- The model is perfect on training data but scores 0.84 on test. With this little data, it is overfitting.
- Span scores use the strict decoder. A looser decoder that turns stray `I-` tags into entities gives the same recall but lower precision on test (0.91 instead of 0.97, F1 0.82).

### Tests

The Search Model's 9 test suites (`test_tokenizer.py` through `test_training.py`) have 271 checks, and all of them pass.

## Performance

Latency of the model in `model/`, measured on one laptop. Each run is 200 timed calls; the three numbers are three separate runs.

| | Median (ms) | p95 (ms) |
|---|---|---|
| Model only (`model.predict()`, model loaded once) | 0.79 / 0.79 / 1.22 | 2.33 / 2.60 / 3.56 |
| API (`POST /api/ai-search/test` on localhost) | 9.37 / 11.11 / 15.92 | 13.94 / 25.85 / 34.66 |

- Most of the API latency is not the model itself: `inference.predict()`, which the API calls, reloads the model from disk on every request (see [Known issues](#known-issues)).
- Machine: Intel Core i7-8650U (4 cores), Windows 11, Python 3.12.10, numpy 2.5.3.
- Method: `time.perf_counter_ns`, 10 untimed warm-up calls per run, queries from `data/job_queries.jsonl` cycled in order. API times are client-side round trips, with client and server on the same machine.

Reproduce:

```bash
python bench_model.py                                      # model only

python -m uvicorn api:app --host 127.0.0.1 --port 8000     # terminal 1
python bench_api.py                                        # terminal 2
```

## Known issues

- **No authentication**: the API accepts any request. Keep it on `127.0.0.1` or a private network (see `API_CONTRACT.md`).
- **Slow inference path**: `inference.predict()` loads the model from disk on every request. This accounts for most of the API latency (see [Performance](#performance)).
- **No product labels**: the model only has job-search intents and entities, so product requests come back with job-search labels (see [LeadAtoZ usage](#leadatoz-usage)).
- **Operator words tagged as entities**: the model sometimes tags words like `over`, `under` or `overseas` as `JOB_TYPE`. The WorkDu connector's job-type whitelist (see `WORKDU_INTEGRATION_PLAN.md`, section 6.4) drops values that are not in WorkDu's job-type list.
- **Wrong `trained` flag**: `SearchModel.predict()` always returns `"trained": False`, even for a trained, loaded model.
- **Old commented-out code**: `api.py`, `train.py`, `dataset.py` and `connector_test.py` still contain earlier versions above the live code.
- **Hand-written data only**: accuracy on real WorkDu or LeadAtoZ queries has not been measured in this repo.

## Project Structure

```text
.
├── api.py                      FastAPI service: POST /api/ai-search/test, POST /search
├── inference.py                load model/ and predict one query
├── llm_intent.py               intent and entities from qwen3:0.6b via Ollama (POST /search)
├── connector_test.py           sample client: API response → WorkDu-style filters
├── tokenizer.py                text → tokens → IDs (<PAD>, <UNK>, <NUM>)
├── vocabulary.py               fixed, versioned token list (save / load)
├── embeddings.py               TokenEmbedding + sinusoidal PositionalEncoding
├── attention.py                scaled dot-product self-attention with padding mask
├── transformer.py              LayerNorm, FeedForward, TransformerEncoderBlock
├── intent_head.py              mean-pool → 4 intents
├── entity_head.py              per token → 11 BIO tags
├── entity_decoder.py           BIO tags → entity spans
├── labels.py                   intent and entity label lists
├── model.py                    SearchModel: the full pipeline
├── loss.py                     stable log-softmax, intent and masked entity cross-entropy
├── backward.py                 hand-written backprop + numerical gradient check
├── optimizer.py                SGD and Adam
├── metrics.py                  intent accuracy, token accuracy, span P/R/F1, confusion matrix
├── dataset.py                  load and check job_queries.jsonl; split with held-out words
├── train.py                    training loop with early stopping; saves model/
├── model_io.py                 save / load the Search Model
├── run_all_tests.py            runs the test suites
├── test_tokenizer.py … test_training.py   Search Model test suites
├── requirements.txt            pinned dependencies
├── API_CONTRACT.md             request / response contract for the WorkDu connector
├── WORKDU_INTEGRATION_PLAN.md  WorkDu integration design (now live)
├── data/
│   └── job_queries.jsonl       124 labelled search queries
└── model/                      trained Search Model (vocab, weights, config)
```
