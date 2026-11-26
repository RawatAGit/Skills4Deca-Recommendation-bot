# Skills4Deca

AI course advisor for construction professionals and students across the Baltic region. It recommends courses from three technical universities:

- **Tallinn University of Technology (TalTech)**, Estonia
- **Vilnius Gediminas Technical University (VilniusTech)**, Lithuania
- **Riga Technical University (RTU)**, Latvia

Topics cover energy systems, smart buildings and IoT, BIM and digital twins, materials and structures, sustainability and LCA, and construction economics.

## Features

- **Recommendations**: up to 5 directly matching courses, each with a relevance score, a short reason, and matched topics.
- **Also worth a look**: up to 3 adjacent courses (neighbouring topics, foundations, or next steps) that are not direct matches.
- **Follow-up chat**: ask about the results ("which first?", "how do these differ?", "who coordinates it?"), grounded only in the catalog.
- **Off-topic guard**: queries unrelated to the built environment return no courses.
- **Course map**: a precomputed 2D UMAP visualization of the catalog at `/visualization`.

## How it works

The catalog is 49 courses (about 12k tokens), small enough to give the model in full on every request. There is no retrieval step.

```
query ──► [ system: advisor preamble + FULL catalog (cached) + task rules ]
          [ user:   query + top_k                                       ] ──► DeepSeek (1 call)
                                                                               │
          Python guardrails: valid refs only, dedupe, score ≥ 0.70, top_k ◄────┘
```

- **One LLM call per search.** The catalog prefix is byte-identical across requests, so DeepSeek's automatic prefix cache serves about 98% of prompt tokens at the cache-hit price.
- **Chat shares the same prefix.** Follow-up questions reuse the cached catalog; only the task rules, the search context and the conversation differ.
- **Stable course references.** Courses are sorted by ID and labelled `C01`..`C49`, so the model never has to reproduce long IDs with Baltic Unicode characters.
- **In-process LRU cache.** Repeating the same search (ignoring case and whitespace) returns instantly with no API call.

### Benchmark (live DeepSeek, `deepseek-chat`, 12-query golden set)

| Metric | Value |
|---|---|
| Warm mean / p95 latency | 2.56 s / 3.23 s |
| Prompt cache hit ratio | 98% |
| Est. cost per 1,000 searches | ~$0.58 |
| Golden recall | 10/10 |
| Off-topic false positives | 0/2 |
| Chat follow-up latency | ~1.8 s |

For comparison, the 2025 pipeline (LLM query expansion → parallel Qwen3 reranking per variation → LLM validation, across Fireworks and DeepInfra) took about 44 s per search. A two-call "agentic tree" variant was also trialled. It matched this recall, but it was slower (3.33 s mean) and more expensive ($0.72 per 1,000 searches) because its prompts cache less well, so it was removed.

Re-run the benchmark with `python scripts/benchmark.py` (it needs `DEEPSEEK_API_KEY` and costs a few cents). It writes `benchmark_results.json`.

## Setup

```bash
cp .env.example .env              # then set DEEPSEEK_API_KEY
pip install -r requirements.txt
cd react-frontend && npm install && npm run build && cd ..
rm -rf static && cp -r react-frontend/dist static
python app.py                     # http://localhost:5000
```

For frontend development, run `npm run dev` in `react-frontend/`; Vite proxies `/api` to `localhost:5000`.

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `DEEPSEEK_API_KEY` | none | Required for recommendations and chat |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | Any OpenAI-compatible endpoint |
| `DEEPSEEK_MODEL` | `deepseek-chat` | Model name |
| `RATE_LIMIT_PER_MINUTE` | `20` | Per-IP limit on `/api/recommend` + `/api/chat` (`0` disables) |
| `PORT` | `5000` | Server port |

## API

### `POST /api/recommend`

```json
{ "query": "BIM and digital twins for smart housing", "top_k": 5 }
```

`query` can be at most 500 characters; `top_k` is clamped to 1-20. The response:

```json
{
  "query": "...",
  "recommendations": [
    {
      "course_id": "...", "course_title": "...", "university": "...",
      "university_short": "TalTech", "course_summary": "...",
      "relevance_score": 0.93, "reason": "...", "matched_concepts": ["..."]
    }
  ],
  "related_courses": [
    { "course_id": "...", "course_title": "...", "university": "...",
      "university_short": "RTU", "course_summary": "...", "reason": "..." }
  ],
  "total_results": 1,
  "cached": false,
  "processing_time_s": 2.4,
  "usage": { "total_llm_calls": 1, "prompt_tokens": 12129, "prompt_cache_hit_tokens": 11904, "...": 0 }
}
```

### `POST /api/chat`

```json
{
  "messages": [{ "role": "user", "content": "Which of these should I take first?" }],
  "query": "BIM and digital twins for smart housing",
  "recommended_ids": ["..."],
  "related_ids": ["..."]
}
```

The response is `{ "reply": "...", "processing_time_s": 1.7, "usage": {...} }`. The server keeps the last 12 messages, and the history must end with a user message.

### Other endpoints

- `GET /api/health`: status, model, and whether the key and catalog are loaded.
- `GET /api/visualization_data`: precomputed UMAP points for the course map.

Errors return `{ "error": "..." }` with status 400 (bad input), 429 (rate limited), 502 (LLM failure after one retry), or 503 (key not configured).

## Project structure

```
app.py                         Flask app: routes, rate limiting, SPA serving
backend/
  advisor.py                   Prompts, recommend(), chat(), response cache
  catalog.py                   Catalog loading and C01..C49 references
  schemas.py                   Pydantic LLM schemas + guardrail hydration
  llm_client.py                DeepSeek client (JSON/text, one retry, usage)
  config.py                    Settings and limits
course_metadata_cache.json     The 49-course catalog
visualization_data_precomputed.json
react-frontend/                React + TypeScript UI (built into static/)
scripts/benchmark.py           Live benchmark
tests/                         Offline tests (fake LLM, no API key needed)
```

## Tests

```bash
pytest -q
```

The suite runs offline: a fake LLM covers prompt caching, guardrails, related courses, chat history handling, the response cache, rate limiting, and the HTTP contract.

## Deployment

`render.yaml` builds the frontend into `static/` and runs a single gunicorn worker. One worker is intentional: the rate limiter and response cache live in memory. Set `DEEPSEEK_API_KEY` in the Render dashboard. A `Dockerfile` is also provided.
