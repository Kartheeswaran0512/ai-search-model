# AI Search API Contract

The external AI Search Model is a separate FastAPI service (`api.py`). It only
understands a search query. It never searches jobs; WorkDu's existing
`GET /api/jobs` stays the source of truth.

The only intended caller is the WorkDu backend connector (`Modules/MobileAiSearch`).
The mobile app never calls this service directly.

---

## Endpoint

POST /api/ai-search/test

Health check: `GET /` returns `{"status": "AI Search Model API is running"}`.

## Request

```json
{
  "query": "python developer jobs in Chennai"
}
```

| Field | Type | Rules |
|---|---|---|
| query | string | Required. Trimmed by the server. Empty after trimming → HTTP 400. |

## Response (HTTP 200)

```json
{
  "intent": "job_search",
  "entities": {
    "ROLE": ["python developer"],
    "LOCATION": ["chennai"]
  },
  "salary_operator": "above"
}
```

| Field | Type | Always present | Notes |
|---|---|---|---|
| intent | string | yes | One of `job_search`, `greeting`, `help`, `unknown` |
| entities | object | yes | Keys are entity types (below). Each value is a list of strings. Keys with no value are omitted. May be `{}`. |
| salary_operator | string | **no** | One of `above`, `below`, `between`. Present only when an operator word is found in the query (see Salary Operator). |

## Errors

| Status | When | Body |
|---|---|---|
| 400 | `query` is empty after trimming | `{"detail": "Query cannot be empty"}` |
| 422 | Body missing or `query` not a string (FastAPI/pydantic default) | FastAPI validation error |
| 5xx | Model failure | Undefined; the connector treats any non-200 as failure |

The connector must treat **every** non-200 response, timeout, connection error,
non-JSON body, or body that does not match this contract as a failure, and
fall back to WorkDu's normal keyword search.

---

## Supported Intents

| Intent | Meaning |
|---|---|
| job_search | The user is looking for jobs. Entities may be present. |
| greeting | "hi", "hello" |
| help | "what can you do?" |
| unknown | Anything else ("book a movie ticket") |

Any other intent value is invalid and must be treated as a failure by the connector.

## Supported Entities

Fixed set, from `labels.py` (`ENTITY_TYPES`). Any other key must be ignored by the connector.

| Entity | Example values | Notes |
|---|---|---|
| ROLE | `"python developer"` | Free text from the query. |
| LOCATION | `"chennai"` | Free text from the query. |
| WORK_MODE | `"remote"`, `"hybrid"`, `"onsite"` | Any other value is unsupported. |
| JOB_TYPE | `"full time"`, `"part time"` | Free text. WorkDu checks it against its own job-type list before using it. |
| SALARY | `"30000"` or `"30000", "50000"` | Strings. The connector accepts digits only; `"50k"`, `"5 lpa"` are dropped. |

### Multiple values

Every entity is a list, and the model can return more than one value
(for example two ROLE spans). WorkDu's search takes **one** keyword and **one**
server-side location, so the connector uses the **first supported value** of
ROLE and LOCATION and ignores the rest. This is a known limitation, not a bug.

---

## Salary Operator

`salary_operator` tells the connector what a SALARY number means.

| salary_operator | SALARY values | Meaning |
|---|---|---|
| above | 1 number | minimum salary |
| below | 1 number | maximum salary |
| between | 2 numbers | salary range (lower, upper) |
| (absent) | any | No operator: the connector drops the salary |

Operator words recognised:

| Operator | Words |
|---|---|
| between | `between` |
| above | `above`, `over` |
| below | `below`, `under` |

Precedence when several appear: `between`, then `above`, then `below`.

### Whole-word matching (REQUIRED)

Operator words must be matched as **complete words**, case-insensitive
(regex `\bover\b`, not `"over" in query`). Substrings must not count:

| Query | Correct salary_operator |
|---|---|
| "jobs over 50000" | above |
| "overseas jobs 50000" | (absent) |
| "turnover analyst 40000" | (absent) |
| "undergraduate jobs 30000" | (absent) |
| "jobs under 30000" | below |

**Current status:** `api.py` uses substring checks (`"over" in query_lower`),
so it currently returns a wrong operator for "overseas", "turnover",
"undergraduate" and similar words. This must be fixed in the AI project
(`api.py`) before production. The WorkDu connector also applies its own
validation (below), but it cannot recover the right operator from a wrong one.

### Connector validation of salary

- Values must be digits only, converted to integers, greater than 0.
- `above` / `below`: use the first valid value.
- `between`: requires 2 valid values; if they are reversed, sort them so min ≤ max.
  With fewer than 2 valid values, drop the salary.
- No `salary_operator`: drop the salary.

---

## Authentication

**Not implemented.** The FastAPI server currently accepts any request with no
key or token. An `AI_SEARCH_KEY` setting on the WorkDu side does **not** provide
authentication until this server is changed to require and check one (for
example an `X-AI-Search-Key` header, compared in constant time).

Until then, the service must not be reachable from the public internet:

- run it on the same host as WorkDu bound to `127.0.0.1`, or
- on a private network / VPC reachable only from the WorkDu server, or
- behind a firewall that allows only the WorkDu server's IP.

If it is reached over any network that is not private, it must use HTTPS.

---

## Examples

### Example 1: remote

Request:

```json
{ "query": "remote python developer jobs" }
```

Response:

```json
{
  "intent": "job_search",
  "entities": {
    "WORK_MODE": ["remote"],
    "ROLE": ["python developer"]
  }
}
```

### Example 2: below

Request:

```json
{ "query": "python developer jobs below 30000" }
```

Response:

```json
{
  "intent": "job_search",
  "entities": {
    "ROLE": ["python developer"],
    "SALARY": ["30000"]
  },
  "salary_operator": "below"
}
```

### Example 3: between

Request:

```json
{ "query": "python developer jobs between 30000 and 50000" }
```

Response:

```json
{
  "intent": "job_search",
  "entities": {
    "ROLE": ["python developer"],
    "SALARY": ["30000", "50000"]
  },
  "salary_operator": "between"
}
```

### Example 4: job type and location

Request:

```json
{ "query": "full time software developer in Chennai" }
```

Response:

```json
{
  "intent": "job_search",
  "entities": {
    "JOB_TYPE": ["full time"],
    "ROLE": ["software developer"],
    "LOCATION": ["chennai"]
  }
}
```

### Example 5: above

Request:

```json
{ "query": "remote java developer jobs above 50000" }
```

Response:

```json
{
  "intent": "job_search",
  "entities": {
    "WORK_MODE": ["remote"],
    "ROLE": ["java developer"],
    "SALARY": ["50000"]
  },
  "salary_operator": "above"
}
```

### Example 6: not a job search

Request:

```json
{ "query": "book a movie ticket" }
```

Response:

```json
{
  "intent": "unknown",
  "entities": {}
}
```
