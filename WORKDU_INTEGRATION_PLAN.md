# WorkDu AI Search Integration Plan

Status: **implemented and live.** The AI Search Model runs as a FastAPI
service behind an isolated Laravel connector in WorkDu. If the AI fails, WorkDu
falls back to its normal keyword search.

The sections below are the design the integration was built from. They are
not updated for details that changed during the build. The design was revised
after the read-only audit of `D:\workdu\workdu.com` and `D:\workdu\workduapp`
(2026-10-01).

## 1. Goal

Connect the external AI Search Model to WorkDu without moving the model into WorkDu.

The AI model remains a separate project:

D:\ai-search-model

WorkDu communicates with it only through HTTP. The model only turns a typed query
into filters. WorkDu's existing job search finds the jobs.

---

## 2. Architecture Rules (non-negotiable)

1. `GET /api/jobs` stays unchanged.
2. `JobApiService` stays unchanged.
3. The existing WorkDu job search stays the source of truth for which jobs exist and match.
4. The AI model stays outside WorkDu. No `tokenizer.py`, `transformer.py`,
   `model.py`, `embeddings.py`, weights, vocab or any other model file is copied
   into WorkDu.
5. The AI step is optional. Any AI failure falls back to today's search, unchanged.
6. The connector never queries the jobs table.

---

## 3. Flow

```
SearchScreen: user types a query and presses Search (runSearch only)
  ↓
optional AI Search request (mobile → WorkDu backend)
  ↓
WorkDu isolated connector: Modules/MobileAiSearch
  ↓  HTTP, server-side only
external AI Search Model (FastAPI, D:\ai-search-model)
  ↓
intent + entities + salary_operator
  ↓
connector validates and whitelists
  ↓
app maps to the EXISTING JobFilters + existing mobile-side predicates
  ↓
existing applySearch() → useJobs → GET /api/jobs (unchanged)
  ↓
existing results list and JobCards (unchanged)

Any failure at any step → today's runSearch() with the typed text as keyword.
```

### Entry points that never use AI

These keep today's behaviour exactly:

- trending role chip (`searchRole`)
- company suggestion (`searchCompany`)
- recent search (`runRecent`)
- filter drawer Apply (`handleApplyFilters`)
- keyword passed in from the Jobs tab search bar

---

## 4. AI Search Model

Project: D:\ai-search-model

API: `POST /api/ai-search/test`. The full contract, including
`salary_operator`, errors and authentication status, is in `API_CONTRACT.md`.

Example request:

```json
{ "query": "remote java developer jobs above 50000" }
```

Example response:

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

---

## 5. Connector Responsibilities

The connector (`Modules/MobileAiSearch`) will:

1. Receive the user's typed query from the app.
2. Send it to the external AI Search API, with a short timeout.
3. Validate the response against `API_CONTRACT.md`; drop anything unknown.
4. Return validated, normalised fields to the app.

The connector must NOT:

- query the jobs database
- replace or call into `JobApiService`
- change existing job-search SQL
- change website search
- change MobileAssistant
- change job cards
- contain any model code

Proposed connector response (`POST /api/mobile/ai-search/parse`):

```json
{
  "success": true,
  "data": {
    "search": true,
    "intent": "job_search",
    "filters": {
      "role": "java developer",
      "location": null,
      "work_mode": "remote",
      "job_type": null,
      "price_min": 50000,
      "price_max": null
    }
  },
  "meta": { "source": "ai" }
}
```

`search: false` means the app must fall back (section 8). `work_mode` and
`job_type` in this response are **inputs for the app's mapping**, not values to
forward to `/api/jobs` as they are (sections 6.3 and 6.4).

---

## 6. Entity Mapping

### 6.1 ROLE → keyword

AI `ROLE = ["python developer"]` → WorkDu `keyword = "python developer"`.

- Use the **first** supported value; ignore the rest.
- `/api/jobs` matches keyword as `title LIKE %keyword%` OR company name. That is
  today's behaviour and is not changed.

### 6.2 LOCATION → location

AI `LOCATION = ["chennai"]` → WorkDu `location = "chennai"`.

- Use the **first** supported value; ignore the rest.
- Pass it through the existing `applySearch(filters, label, places)` so the
  existing mobile-side location check (`buildLocationTextFilter` /
  `matchesLocationText`) also applies, exactly as for a typed city.
- If the user has already picked cities in the location field, their pick wins
  and the AI location is ignored.

### 6.3 WORK_MODE

| AI value | WorkDu handling |
|---|---|
| remote | Existing `is_remote=true` path: `is_remote` sent to `/api/jobs` (as today when Remote is the only pick), plus the existing mobile-side work-mode check |
| hybrid | Existing mobile-side work-mode check only (`buildWorkModeFilter` / `matchesWorkMode`) |
| onsite | Existing mobile-side work-mode check only |
| anything else | Dropped |

**NEVER send `work_mode` to `/api/jobs`.** That endpoint does not read it
and would silently ignore it, so results would look filtered when they are not.

Where the work-mode value is stored is decided in section 11 (UI decision): the
same helpers that `filterValues.work_mode` feeds today are used, but the value
is held in a separate AI-search state, not written into the filter drawer.

### 6.4 JOB_TYPE (whitelist)

`/api/jobs` resolves `job_type` by **exact** translated name. If the name
matches nothing, the server ends up filtering on `job_type_id IS NULL` and
returns wrong jobs, not an empty list. So:

1. Load the existing job types from `GET /api/job-types` (already in the app as
   `jobService.getJobTypes()`; used read-only).
2. Compare the AI value with each name **case-insensitively**, after trimming
   and collapsing spaces.
3. On a match, send the **exact existing WorkDu name** (for example
   `"Full Time"`), never the AI's spelling.
4. No match → **drop** the job type. Spellings like `"full-time"` or
   `"fulltime"` count as no match unless an alias list is later agreed.
5. If the job-type list cannot be loaded, drop the job type.

**Never send an unverified AI job type to `/api/jobs`.**

This is the one mapping that adds a parameter SearchScreen does not send today.
`/api/jobs` already supports it, so no backend change is involved.

---

## 7. Salary Mapping

| salary_operator | SALARY | WorkDu |
|---|---|---|
| above | 1 number | `price_min = N` |
| below | 1 number | `price_max = N` |
| between | 2 numbers | `price_min = lower`, `price_max = upper` (sorted) |
| absent | any | salary dropped |

Rules (see `API_CONTRACT.md` → Salary Operator):

- Digits only, integer, greater than 0. `"50k"`, `"5 lpa"` are dropped.
- `between` with fewer than 2 valid numbers → salary dropped.
- Operator words must be matched as whole words in the AI project
  (`over` must not match "overseas" or "turnover"; `under` must not match
  "undergraduate"). Done: `api.py` now uses whole-word regex matching.

Meaning on the server is unchanged from today's salary filter:
`price_min` → `min_salary >= N`, `price_max` → `max_salary <= N`. A job posted as
40,000–80,000 does not appear for "above 50000". The salary period
(monthly/yearly) is not considered. This is existing behaviour and is not
changed by this plan.

### Examples

- "remote java developer jobs above 50000" → `price_min = 50000`
- "python developer jobs below 30000" → `price_max = 30000`
- "python developer jobs between 30000 and 50000" → `price_min = 30000`, `price_max = 50000`

---

## 8. Intent Behaviour and Fallback

| Situation | App behaviour |
|---|---|
| `job_search` with at least one usable filter | Use the AI mapping (sections 6–7). If ROLE is missing, no keyword is sent. |
| `job_search` with no usable filter | Fall back: today's typed keyword search |
| `unknown`, `greeting`, `help` | Fall back: today's typed keyword search |
| Any other intent | Fall back |
| AI failure (below) | Fall back |

"Fall back" means: run today's `runSearch()` body unchanged, with the typed text
as `keyword`. The user always gets a search; they never get an empty screen
because of the AI.

AI failures that must fall back:

- AI server down, connection refused, DNS failure
- timeout (server side and app side)
- HTTP error from the AI server
- invalid JSON, or JSON not matching the contract
- connector endpoint returns 401, 403, 404, 405, 422, 429 or 5xx
- the phone is offline
- an older app build or a server without the module

Unsupported **individual** values (unknown job type, non-digit salary,
unknown work mode) drop only that filter; the rest of the mapping is still used.

Example:

User types: `python developer`. AI unavailable.
WorkDu: `keyword = "python developer"` through the existing `/api/jobs` flow.

### Timeouts

- Connector → AI server: about 3 seconds.
- App → connector: about 5 seconds (per-request axios option), so the app
  gives up before its global 15-second timeout.

These values are a recommendation, to be confirmed after measuring latency (section 14).

---

## 9. Security

### 9.1 No AI secret in the app

The mobile app never calls the AI server and never holds its address or a key.

```
WorkDu Mobile → WorkDu Backend (connector) → AI Search Server
```

### 9.2 AI server authentication: not implemented yet

The FastAPI server currently accepts any request. **`AI_SEARCH_KEY` does not
provide authentication** until the AI project adds a check for it. Do not
describe the AI server as protected by a key until that exists.

Until then, the AI server must be protected at the network level:

- bound to `127.0.0.1` on the WorkDu host, or
- on a private network reachable only from the WorkDu server, or
- behind a firewall allowing only the WorkDu server's IP.

HTTPS is required whenever traffic leaves the host or a private network.

### 9.3 Connector endpoint

- Query: trimmed, whitespace collapsed, tags stripped, length capped (about 200 characters).
- Query text is never logged.
- The AI URL comes only from config, never from the request.
- Auth on the connector endpoint (signed-in only, or guests too): **open
  decision**. `/api/jobs` and SearchScreen work for guests today. If the
  connector requires sign-in, guests always use the fallback.

### 9.4 401 handling (mobile)

`services/api.ts` logs out a signed-in user on a 401 unless the request opts out.

- The AI Search request **must** set `skipAuthLogoutOn401: true`.
- An AI Search failure, including a 401, must **never** log the user out.
- `services/api.ts` itself is not changed; the flag is a per-request option it already supports.

Configuration lives on the server only:

- `AI_SEARCH_URL`
- `AI_SEARCH_KEY` (only once the AI server checks it)

These are never committed to Git (`.env` and `.env.*` are gitignored in `workdu.com`).

---

## 10. Rate Limiting

- The connector route sits in the existing `api` middleware group, so each AI
  parse also counts against the shared **60 requests/minute** budget. One AI
  search costs 2 requests (parse + `/jobs`).
- The module defines **its own** limiter (for example `mobile-ai-search`,
  around 20/minute and 300/hour per user or IP) inside its own service provider.
  The shared `app/Providers/RouteServiceProvider.php` is not touched.
- Do not reuse `throttle:chat`; it is the website AI chat's bucket.
- A 429 from the connector falls back to normal search.

---

## 11. UI Decision: where AI filters live

**Decision: a separate internal AI-search state. AI filters do NOT write into
`filterValues`, and the filter drawer does NOT change.**

Why:

1. The filter drawer shows what the **user** chose. If the AI wrote
   `filterValues.work_mode = "hybrid"`, the drawer would show a choice the user
   never made, and the "filters active" dot would light up. That is misleading
   filter UI state.
2. The drawer's Apply rebuilds the search from `filterValues`. AI values mixed
   in there would survive into later searches the user did not ask the AI for.
3. Keeping AI values apart makes rollback and "Clear" simple: drop one state object.

How it works (design):

- After a successful AI mapping, SearchScreen keeps an `aiSearch` state holding
  the mapped work mode, location and any other mobile-side checks.
- The results list applies the existing predicates (`matchesWorkMode`,
  `matchesLocationText`) to it, alongside the ones built from `filterValues`.
  The same helpers are used; only the source of the value differs.
- When the user's own `filterValues` sets the same field, the user's value wins.
- `aiSearch` is cleared by every new search (typed, chip, recent, company),
  by filter drawer Apply, and by "Clear".
- Filter drawer Apply keeps today's behaviour: a normal non-AI search from the
  typed text and the drawer values.

Known consequence: after an AI search, opening the drawer and pressing Apply
runs a plain search, so the AI-derived narrowing is gone. Accepted for the first
version because it keeps the drawer honest.

Visibility: hidden narrowing is also misleading, so the AI-applied filters
should be shown as a short read-only line above the results (for example
"Remote · above 50,000"), reusing the existing results header and "Clear".
That is a UI change. Under the WorkDu app rules (CLAUDE.md) it needs a
proposal and approval before implementation.

---

## 12. Files

### 12.1 To ADD

WorkDu backend, new isolated module `Modules/MobileAiSearch/`:

| File | Why |
|---|---|
| module.json | Module discovery and provider registration |
| composer.json | PSR-4 autoload (root merge-plugin includes `Modules/*/composer.json`) |
| Config/config.php | `env('AI_SEARCH_URL')`, `env('AI_SEARCH_KEY')`, timeout, limits. Safe with `config:cache`. |
| Providers/MobileAiSearchServiceProvider.php | Merges config, registers routes, defines the module's own rate limiter |
| Providers/RouteServiceProvider.php | API routes only; no web routes |
| Routes/api.php | `POST /api/mobile/ai-search/parse` (path checked: no collision) |
| Http/Controllers/AiSearchController.php | Validate, call the client, return the result; never a raw 500 |
| Services/AiSearchClient.php | The only code that knows the AI URL and key |
| Services/ParsedQuery.php | Whitelist intent, entities, salary rules |
| Tests/Feature/MobileAiSearchTest.php | `Http::fake()` tests; picked up by the existing `Modules` test suite |

WorkDu mobile:

| File | Why |
|---|---|
| services/ai-search.ts | The connector call, with a short timeout and `skipAuthLogoutOn401: true`; never throws to the screen |
| utils/ai-search-filters.ts | Pure mapping into `JobFilters` + AI-search state, including the job-type whitelist |

### 12.2 To MODIFY

| File | Change | Why |
|---|---|---|
| workdu.com/modules_statuses.json | Add `"MobileAiSearch": true` only | A module missing from this file is disabled |
| workduapp/components/SearchScreen.tsx | Optional AI step in `runSearch()` before `applySearch()`; `aiSearch` state (section 11) | The one place typed searches start. Needs UI approval first. |
| Server `.env` (each environment) | `AI_SEARCH_URL` (+ `AI_SEARCH_KEY` later) | Configuration, not code; never committed |

AI project (separate repo, not WorkDu):

| File | Change | Why |
|---|---|---|
| D:\ai-search-model\api.py | Optional key check (whole-word operator matching is already done) | Makes `AI_SEARCH_KEY` meaningful |

### 12.3 Must NOT change

WorkDu backend:

- routes/api.php, routes/web.php, routes/website.php
- app/Http/Controllers/Api/WebsiteController.php and all website controllers and views
- app/Services/API/Website/JobApiService.php
- Job models and the JobableApi / JobAble traits
- database migrations
- config/services.php
- app/Providers/RouteServiceProvider.php (shared)
- app/Http/Kernel.php
- composer.json, composer.lock
- Modules/MobileAssistant/
- all other existing modules

WorkDu mobile:

- services/jobs.ts
- hooks/use-jobs.ts
- services/api.ts
- services/for-you.ts (imported, not edited)
- components/JobFilterDrawer.tsx
- JobCard and the rest of components/ui/
- JobsScreen, HomeScreen, SeeAllJobsScreen
- Assistant files (services/assistant.ts, components/assistant/, app/AIAssistant.tsx)
- website UI

---

## 13. Rollback

| Level | Action | Effect |
|---|---|---|
| 1 | Turn the AI step off in config (if a kill switch is built), clear config cache | Connector answers `search: false`; app falls back |
| 2 | Set `"MobileAiSearch": false` in `modules_statuses.json`, clear caches | Route disappears; app falls back |
| 3 | Remove `Modules/MobileAiSearch/` and its status line | Backend back to today |
| 4 | Revert the SearchScreen change (OTA or build) | App back to today |

`/api/jobs`, `JobApiService` and the database are never touched, so no
migration or data rollback is ever needed. Normal keyword search keeps working
at every level.

---

## 14. Production Requirements and Open Verifications

### Deployment

Development:

```
AI_SEARCH_URL=http://127.0.0.1:8000
```

Production: `AI_SEARCH_URL` must point to a reachable, deployed AI Search server.
Do NOT use `http://127.0.0.1:8000` in production unless the AI service actually
runs on the same production server.

Production steps: deploy the AI server under a process manager
and protect it (section 9.2); add the module and status line; set `.env`; run
`composer dump-autoload`, `php artisan config:clear`, `php artisan route:clear`;
confirm with `php artisan route:list --path=mobile/ai-search` and a curl call.

### Must be verified before production

| Item | Why it matters | Status |
|---|---|---|
| AI server deployment location | Decides `AI_SEARCH_URL`, HTTPS, firewall | Not verified |
| Production job-type values | The whitelist compares against them | Seeder shows Full Time, Part Time, Contractual, Intern, Freelance; production not verified |
| Production DB collation | Case-insensitive matching of keyword, location, job type | Config says `utf8mb4_unicode_ci`; actual tables not verified |
| Model latency | `inference.predict()` loads the model from disk on every request; affects the timeouts | Not measured |
| Model accuracy | Trained on 124 example queries; real queries untested | Not verified |
| Production deploy branch | Production has deployed from a feature branch, not `main`; Mobile* modules were not all live on 2026-09-30 | Not verified |
| Connector auth choice | Guests included or not | Open decision |
| Operator whole-word fix in `api.py` | Wrong salary filters otherwise | Done |

---

## 15. Implementation Order

The order of work in the design:

1. Review architecture, allowed files and forbidden files (this document).
2. ~~Fix whole-word operator matching in `api.py` (AI project).~~ Done.
3. Confirm AI server deployment location and protection.
4. Confirm fallback behaviour and the connector auth choice.
5. Implement the isolated backend connector.
6. Test the backend endpoint, including every failure case.
7. Deploy the backend.
8. Test the production endpoint.
9. Propose the SearchScreen UI change (section 11) and get approval.
10. Only then connect SearchScreen.
11. Test existing search for regressions: every non-AI entry point,
    guest search, expired token (no logout), offline, Load more,
    website `/jobs` unchanged.
