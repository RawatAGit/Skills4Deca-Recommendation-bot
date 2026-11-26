# Skills4Deca Backend Modernization — Overview, Architecture & API Contract

## 1. Objective & Scope

Modernize the Skills4Deca course recommendation backend from its legacy **~44-second, 6-API-call, cross-encoder reranker pipeline** (DeepInfra `Qwen/Qwen3-Reranker-4B` + Fireworks/DeepInfra `GLM-4.6`) to a fast, clean **DeepSeek-powered** backend supporting **two selectable pipelines** for side-by-side evaluation:

1. **Option 1 (`cached_context`)**: Single-Call Cached Long-Context ("Zero-RAG") — sends the entire 49-course catalog (~16k tokens) in a deterministic prefix-cached `system` prompt and performs selection, scoring, and explanation in **1 LLM call**.
2. **Option 2 (`agentic_tree`)**: Tree-Structured Metadata + Bounded Agentic Scout ("PageIndex"-style Vectorless Agentic RAG) — uses an offline-generated taxonomy tree (`course_tree.json`) plus a fast local lexical safety net, executed as a **bounded 2-phase pipeline** (Tree Scout -> Full Candidate Hydration -> Deep Inspector).

### Hard Scope Constraints

- **DO NOT modify the React frontend** (`react-frontend/` or `static/`). All existing frontend API endpoints, SSE event schemas, and recommendation payload fields MUST remain backwards-compatible.
- **DO NOT touch `/api/visualization_data`** or `visualization_data_precomputed.json` (except ensuring `app.py` still loads and serves it unchanged).
- **DO NOT hardcode or commit API keys** anywhere in source files, tests, or markdown docs. Always load `DEEPSEEK_API_KEY` from `.env` / environment variables.

---

## 2. Measured Dataset Facts & Data-Quality Pitfalls

The runtime dataset lives in `course_metadata_cache.json` and contains **49 courses** across 3 Baltic technical universities:
- **TalTech** (Tallinn University of Technology): 17 courses
- **VilniusTech** (Vilnius Gediminas Technical University): 18 courses
- **RTU** (Riga Technical University): 14 courses
- **Total clean catalog text** (titles + universities + descriptions + topics): ~63,500 characters (~15.8k tokens).

### Critical Data Pitfalls (Must Be Handled Explicitly)

1. **Empty `topics_covered` on 3 courses (`num_topics == 0`)**:
   - `Nr. 12_MS10-Digital tools Simo Ilomets` (*Digital tools for auditing building as material bank*)
   - `MS7_N2- E-course A Banaitis` (*Blockchain and the Built Environment*)
   - `MS8_N4- E-course S. Raslanas (1)` (*Digital twins and affective computing in built environments: an investigation of the characteristics, applications, and challenges*)
   - **Rule:** Never rely solely on `topics_covered` for matching or tree indexing; always include `description` (and use `description` to derive tags during offline tree generation).

2. **Empty `enhanced_description` on 3 courses**:
   - `Nr. 1_MS8_Roode Liias imp`
   - `Nr. 2_MS8_Practical digital twins - Raido Puust`
   - `Nr. 3_MS15- Virgo Sulakatko (17.10.25)`
   - **Rule:** Always prefer the authentic `description` field first, falling back to `enhanced_description` only if `description` is empty. (Note: `enhanced_description` is also synthetic/verbose and sometimes repetitive; `description` is cleaner and more accurate.)

3. **Duplicate or near-duplicate `course_title` values with distinct `course_id`s**:
   - `MS9_N3-E-course D.Kalibatas` and `MS10_N7- E-course N.Lepkova` both share the title `"Green house by using IoT and cloud computing"` (note: `MS9_N3` actually covers construction robotics & drones in its description!).
   - `Nr. 4_A.Prozuments_WP4_MS13` (*Housing: Thermal performance of well-insulated building envelopes*) and `! Nr. 4_A.Borodinecs_WP4_MS13` (*Thermal performance of well insulated building envelopes*) are two distinct courses.
   - **Rule:** Always key, lookup, and deduplicate strictly by `course_id` (or its deterministic `Cxx` reference), NEVER by `course_title`.

4. **Complex `course_id` strings (spaces, leading `!`, punctuation, Unicode)**:
   - Examples: `! Nr. 2_A.Prozuments_WP3_MS6`, `MS10_N14- E-course A.Šneideris`, `MS10_N17- E-course J.Valivonis, A.Jokūbaitis`.
   - **Rule:** Sort `course_id`s lexicographically at load time and assign deterministic short references `C01`..`C49` inside LLM prompts. Have the LLM return `course_ref` (`"C01"`, etc.), then hydrate exact metadata in Python using the `Cxx -> course_id` map. This completely eliminates ID typos/truncation/Unicode mangling.

---

## 3. DeepSeek API Configuration

- **Client:** Official `openai` Python SDK (`openai>=1.55.3`) pointed at DeepSeek:
  - `base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")`
  - `api_key = os.getenv("DEEPSEEK_API_KEY")`
- **Default Model:** `DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")` (non-thinking V3.x endpoint, fastest latency, supports automatic prefix caching and `response_format={"type": "json_object"}`).
- **Context Caching Details:**
  - DeepSeek performs **automatic prefix caching** on identical leading prompt tokens (>= 64 tokens).
  - Keep all static instructions, JSON schema specification, and catalog/tree data in the `system` message (or immutable prefix) with **zero dynamic fields** (no timestamps, request IDs, `top_k`, or queries in `system`).
  - Extract cache telemetry cleanly from `response.usage` (handle both DeepSeek top-level attributes and OpenAI `prompt_tokens_details`):
    ```python
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0
    cache_hit = getattr(usage, "prompt_cache_hit_tokens", None)
    if cache_hit is None:
        details = getattr(usage, "prompt_tokens_details", None)
        cache_hit = getattr(details, "cached_tokens", 0) if details else 0
    cache_miss = getattr(usage, "prompt_cache_miss_tokens", None)
    if cache_miss is None:
        cache_miss = max(0, prompt_tokens - (cache_hit or 0))
    ```
- **JSON Mode + Pydantic Validation:**
  - Always pass `response_format={"type": "json_object"}`.
  - Ensure the prompt explicitly contains the word `JSON` and the expected field schema.
  - Validate parsed JSON with **Pydantic v2** (`model_validate`). On `JSONDecodeError` or `ValidationError`, retry **at most 1 time** with a brief exponential backoff (`0.5s`).

### Environment Variables

Update `.env.example` to document:
```env
# DeepSeek API Key (required) - set in your local .env file, NEVER commit .env
DEEPSEEK_API_KEY=your_deepseek_api_key_here
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

# Active recommendation pipeline: "cached_context" (Option 1) or "agentic_tree" (Option 2)
PIPELINE_MODE=cached_context

# Server configuration
PORT=5000
FLASK_ENV=production
```

> **Security Reminder:** Ensure `.env` remains in `.gitignore` and put your real `DEEPSEEK_API_KEY` only inside `.env` (never in `.env.example`, code, specs, or tests).

---

## 4. Target Backend File Architecture

Refactor the monolithic `app.py` into a clean modular structure while keeping `app.py` as the Flask entrypoint (`app:app` for Gunicorn/Docker/Render):

```text
Skills4Deca-Recommendation-bot/
├── app.py                              # Slim Flask routes + startup wiring (preserves `app:app`)
├── course_metadata_cache.json          # Existing 49-course database (unchanged)
├── course_tree.json                    # NEW: Offline taxonomy tree for Option 2
├── visualization_data_precomputed.json # Existing UMAP cache (unchanged)
├── backend/
│   ├── __init__.py
│   ├── config.py                       # Env config, validation, defaults
│   ├── catalog.py                      # Catalog loader, C01..C49 mapping, lexical/BM25 safety net
│   ├── llm_client.py                   # DeepSeek client wrapper, JSON mode, retry, usage extraction
│   ├── schemas.py                      # Pydantic schemas for LLM outputs & API formatting
│   └── pipelines/
│       ├── __init__.py                 # Pipeline dispatcher (`cached_context` vs `agentic_tree`)
│       ├── cached_context.py           # Option 1 specification implementation
│       └── agentic_tree.py             # Option 2 specification implementation
├── scripts/
│   ├── build_course_tree.py            # Offline generator & validator for course_tree.json
│   └── benchmark_pipelines.py          # Live A/B benchmark & golden-set evaluator
├── tests/
│   ├── test_catalog.py
│   ├── test_course_tree.py
│   ├── test_pipelines.py
│   └── test_api_contract.py
├── requirements.txt
├── requirements-production.txt
├── render.yaml
└── .env.example
```

---

## 5. Strict Zero-Change Frontend API & SSE Contract

The React frontend (`react-frontend/src/App.tsx`, `SearchProgress.tsx`, `VisualizationPage.tsx`) MUST work without any modification.

### 5.1 `GET /api/health`
Returns `200 OK` with JSON:
```json
{
  "status": "healthy",
  "provider": "deepseek",
  "pipeline_mode": "cached_context",
  "available_modes": ["cached_context", "agentic_tree"],
  "api_keys_configured": {
    "deepseek": true
  },
  "clients_initialized": {
    "deepseek": true
  },
  "course_metadata_loaded": 49,
  "tree_loaded": true,
  "visualization_cached": true,
  "models": {
    "llm": "deepseek-chat"
  }
}
```
Note: `app.py` MUST NOT crash on startup if `DEEPINFRA_API_KEY` or `FIREWORKS_API_KEY` is absent. If `DEEPSEEK_API_KEY` is missing during unit tests or health checks, log a clear error and fail gracefully on recommendation calls (or validate explicitly via config).

### 5.2 `POST /api/recommend` (and legacy alias `POST /api/recommend_multi`)
**Request JSON:**
```json
{
  "query": "solar energy systems for buildings",
  "top_k": 5,
  "use_explanation": true,
  "mode": "cached_context"
}
```
- `query` (also accept legacy `prompt` key): required, stripped; return `400` `{"error": "Query parameter is required."}` if empty.
- `top_k`: optional int, default `5`, clamped to `[1, 20]`.
- `use_explanation`: optional bool (parsed safely from bool or string), default `true`.
- `mode`: optional string (`"cached_context"` or `"agentic_tree"`), defaults to `PIPELINE_MODE` env var. Return `400` if an unknown `mode` is explicitly supplied.

**Response JSON (`200 OK`):**
```json
{
  "recommendations": [
    {
      "course_id": "! Nr. 2_A.Prozuments_WP3_MS6",
      "course_title": "Solar Energy Systems Design and Simulation",
      "university": "Riga Technical University",
      "university_short": "RTU",
      "description": "...",
      "course_summary": "... (<=500 chars at sentence boundary)",
      "reranker_score": 0.96,
      "llm_relevance_score": 0.96,
      "llm_selection_reason": "Covers PV and solar thermal design and simulation...",
      "explanation": "This course equips you to size and simulate solar systems...",
      "theme_match": 96.0,
      "subtopic_coverage": 96.0,
      "topics_covered": ["Solar energy fundamentals", "..."],
      "matched_concepts": ["Photovoltaic (PV) systems", "Solar thermal systems", "TRNSYS simulation"]
    }
  ],
  "query": "solar energy systems for buildings",
  "total_results": 1,
  "pipeline_mode": "cached_context",
  "search_method": "Single-Call Cached Long-Context (DeepSeek)",
  "processing_time": {
    "total": 2.41,
    "llm_time": 2.38
  },
  "usage": {
    "total_llm_calls": 1,
    "prompt_tokens": 16120,
    "completion_tokens": 280,
    "prompt_cache_hit_tokens": 15900,
    "prompt_cache_miss_tokens": 220
  }
}
```
*(In `agentic_tree` mode, also include `"agent_trace": { ... }` at top level as documented in `02_OPTION2_AGENTIC_TREE_RAG.md`.)*

**Required Fields on Every Item in `recommendations`** (consumed by `App.tsx`):
- `course_id` (str)
- `course_title` (str)
- `university` (str)
- `university_short` (str)
- `description` (str)
- `course_summary` (str — sentence-boundary truncated <= 500 chars)
- `llm_relevance_score` (float in `[0.0, 1.0]`)
- `llm_selection_reason` (str)
- `explanation` (str)
- `theme_match` (float, `llm_relevance_score * 100`)
- `subtopic_coverage` (float, `llm_relevance_score * 100`)
- `reranker_score` (float, set equal to `llm_relevance_score` for legacy UI/client compatibility)
- `topics_covered` (list[str])
- `matched_concepts` (list[str], 2–5 matched concepts — `App.tsx` lines 290–307 already renders these as topic badges!)

### 5.3 `GET|POST /api/recommend_multi_stream` (SSE Endpoint for `SearchProgress.tsx`)
- Must support BOTH `GET` query parameters (`EventSource` in `SearchProgress.tsx`) and `POST` JSON bodies.
- **Bug Fix Required:** The legacy code ran `.lower()` on `use_explanation` and `use_llm_validation`, which crashes with `AttributeError` when `POST` sends JSON booleans (`true`/`false`). Implement a `parse_bool(val, default=True)` helper that handles `bool`, `str`, `int`, and `None`.
- Accept optional `mode` query param / JSON field (`cached_context` or `agentic_tree`), defaulting to `PIPELINE_MODE`.
- Must emit SSE messages formatted as `data: <json>\n\n`, each containing `"timestamp": int(time.time() * 1000)`, plus `: keep-alive\n\n` before blocking LLM calls.
- **`SearchProgress.tsx` tracks `step_id` `0`, `1`, `2` (with `3` being `"Ready!"` rendered automatically on `complete`).** Both pipelines MUST emit:
  - `{"type": "progress", "step_id": 0, "step_name": "...", "status": "starting", "message": "..."}`
  - `{"type": "progress", "step_id": 0, "step_name": "...", "status": "completed", "time_taken": <float>}`
  - `{"type": "progress", "step_id": 1, "step_name": "...", "status": "starting", "message": "..."}`
  - `{"type": "progress", "step_id": 1, "step_name": "...", "status": "completed", "time_taken": <float>}`
  - `{"type": "progress", "step_id": 2, "step_name": "...", "status": "starting", "message": "..."}`
  - `{"type": "progress", "step_id": 2, "step_name": "...", "status": "completed", "time_taken": <float>}`
  - Final message:
    ```json
    {
      "type": "complete",
      "status": "success",
      "recommendations": [...],
      "total_results": 3,
      "pipeline_mode": "...",
      "search_method": "...",
      "processing_time": {...},
      "usage": {...}
    }
    ```
  - On exception: emit `{"type": "error", "error": "<message>"}`.

### 5.4 Unchanged Endpoints
- `GET /api/visualization_data` — unchanged.
- `GET /` and `GET /<path:path>` — serve built React frontend from `static/` or `react-frontend/dist/` unchanged.

---

## 6. Dependency & Deployment File Updates

- **`requirements-production.txt`** (remove unused legacy deps or keep minimal; MUST pin `pydantic>=2.0.0`):
  - `flask==2.3.3`
  - `flask-cors==4.0.0`
  - `openai>=1.55.3`
  - `pydantic>=2.0.0`
  - `python-dotenv==1.0.0`
  - `gunicorn==21.2.0`
  - `httpx>=0.25.0`
  - `requests==2.31.0`
- **`requirements.txt`**: Same as `requirements-production.txt` plus `pytest>=8.0.0` (and keep `numpy`/`scikit-learn` only if needed for offline scripts; runtime does not require them).
- **`render.yaml`**: Replace `DEEPINFRA_API_KEY` / `FIREWORKS_API_KEY` envVars with `DEEPSEEK_API_KEY` (`sync: false`) and `PIPELINE_MODE` (default `cached_context` or `agentic_tree`), and verify `course_tree.json` exists alongside `visualization_data_precomputed.json` in `buildCommand`.
- **`Dockerfile`**: Keep working with `gunicorn --bind 0.0.0.0:$PORT app:app` (ensure `backend/` and `course_tree.json` are copied via `COPY . .`).
