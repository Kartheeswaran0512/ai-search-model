---
title: AI Search Model
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# AI Search Model

A small Transformer encoder written from scratch in NumPy. It turns a short job-search query into an intent and entities.

## Try it

Open `/docs` on this Space for an interactive page, or send a request:

```bash
curl -X POST https://<your-space-url>/api/ai-search/test \
     -H "Content-Type: application/json" \
     -d '{"query": "python developer jobs between 30000 and 50000"}'
```

```json
{"intent": "job_search",
 "entities": {"ROLE": ["python developer"], "SALARY": ["30000", "50000"]},
 "salary_operator": "between"}
```

- Intents: `job_search`, `greeting`, `help`, `unknown`
- Entities: `ROLE`, `LOCATION`, `WORK_MODE`, `JOB_TYPE`, `SALARY`

The model was trained on 124 hand-written job-search queries, so expect some mistakes.

`POST /search` needs a local Ollama server, which this Space does not run, so it returns HTTP 503 here.
