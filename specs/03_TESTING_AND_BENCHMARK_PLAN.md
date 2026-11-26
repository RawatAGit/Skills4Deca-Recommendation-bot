# Testing, Benchmarking & Verification Plan

## 1. Testing Strategy Overview

Verification is split into four tiers:
1. **Tier 1 — Offline Automated Unit & Contract Tests (`pytest`, $0 API cost):** Validates data loading, edge-case handling, `course_tree.json` integrity, pipeline guardrails (mocked DeepSeek), and Flask/SSE API compatibility.
2. **Tier 2 — Live DeepSeek A/B Benchmark & Quality Evaluation (`scripts/benchmark_pipelines.py`):** Compares `cached_context` (Option 1) vs `agentic_tree` (Option 2) on a 12-query golden evaluation set (10 in-domain + 2 out-of-scope), measuring cold/warm latency, cache hit rate, token cost, recall, and false positives.
3. **Tier 3 — Frontend Integration Smoke Test:** Confirms the untouched React SPA works end-to-end in both pipeline modes.
4. **Tier 4 — Final Acceptance Sign-Off Checklist:** Objective pass/fail gates for verification.

---

## 2. Tier 1: Offline Automated Tests (`tests/`)

Run with: `pytest -v` (must complete in `< 5s` with no external network calls and no `DEEPSEEK_API_KEY` required via monkeypatching/mocking).

### 2.1 `tests/test_catalog.py`
- Loads `course_metadata_cache.json` and asserts:
  - Exactly `49` courses loaded (`17` TalTech, `18` VilniusTech, `14` RTU).
  - Deterministic `C01`..`C49` mapping (sorted by `course_id`, bijective `ref_to_course` and `id_to_ref`).
  - Duplicate-title courses remain distinct:
    - `MS9_N3-E-course D.Kalibatas` and `MS10_N7- E-course N.Lepkova`
    - `Nr. 4_A.Prozuments_WP4_MS13` and `! Nr. 4_A.Borodinecs_WP4_MS13`
  - Courses with empty `topics_covered` (`Nr. 12_MS10-Digital tools Simo Ilomets`, `MS7_N2- E-course A Banaitis`, `MS8_N4- E-course S. Raslanas (1)`) load with non-empty `description` and render cleanly in catalog text.
  - Courses with empty `enhanced_description` (`Nr. 1_MS8_Roode Liias imp`, `Nr. 2_MS8_Practical digital twins - Raido Puust`, `Nr. 3_MS15- Virgo Sulakatko (17.10.25)`) still have full `description` populated.
  - `lexical_search("blockchain")` ranks `MS7_N2- E-course A Banaitis` in top 3.
  - `lexical_search("ultrasonic")` ranks `Nr. 13_MS12_Ratassepp` #1.

### 2.2 `tests/test_course_tree.py`
- Loads `course_tree.json` and verifies:
  - Valid JSON with `branches` list (`6 <= len(branches) <= 8`).
  - Union of all leaf `course_id`s across all branches equals the exact set of all `49` `course_id`s in `course_metadata_cache.json` (100% coverage, 0 missing, 0 extra).
  - Every leaf `ref` matches `catalog.id_to_ref[course_id]`.
  - Every leaf has non-empty `summary` (`<= 25` words) and `len(tags) >= 3`.
  - `len(render_compact_tree(tree)) <= 14000` characters (~3,500 tokens).

### 2.3 `tests/test_pipelines.py` (Mocked DeepSeek Client)
- **Option 1 (`cached_context`) tests:**
  - **Cache stability test:** Run 2 different queries (`query_a`, `query_b`, different `top_k`) and assert the `system` message passed to the mocked client is **byte-for-byte identical**.
  - **Guardrail test:** Mock LLM response returning one valid course (`score=0.88`), one below-threshold course (`score=0.55`), one unknown ref (`C99`), and one duplicate ref; verify only the valid `>= 0.70` unique course is returned.
  - **Retry test:** First mock call returns invalid JSON, second returns valid JSON -> succeeds cleanly.
  - **Out-of-scope test:** Mock returns `{"selected_courses": []}` -> returns `recommendations: []` without raising errors.
- **Option 2 (`agentic_tree`) tests:**
  - **Happy path (2 calls):** Mock Phase 1 returning `in_domain=True, candidate_refs=["C01", "C02"]`, Phase 2 returning 1 course `>= 0.70`. Assert `total_llm_calls == 2`, `agent_trace.short_circuited is False`, and Phase 2 user prompt contains ONLY the shortlisted courses (not all 49).
  - **Short-circuit (1 call):** Mock Phase 1 returning `in_domain=False, candidate_refs=[]`. Assert `total_llm_calls == 1`, `agent_trace.short_circuited is True`, `recommendations == []`.
  - **Candidate cap:** Mock Phase 1 returning 12 refs + lexical hints -> hydrated count never exceeds `12`.

### 2.4 `tests/test_api_contract.py` (Flask `app.test_client()`)
- `GET /api/health` -> `200`, verifies `status == "healthy"`, `course_metadata_loaded == 49`, `provider == "deepseek"`, `pipeline_mode`, `available_modes`, `tree_loaded`.
- `POST /api/recommend` with empty query -> `400`.
- `POST /api/recommend` and `POST /api/recommend_multi` with `mode="cached_context"` and `mode="agentic_tree"` -> `200`, verifies every required frontend key (`course_id`, `course_title`, `university`, `university_short`, `description`, `course_summary`, `llm_relevance_score`, `llm_selection_reason`, `explanation`, `theme_match`, `subtopic_coverage`, `reranker_score`, `topics_covered`, `matched_concepts`).
- `POST /api/recommend` with invalid `mode="unknown"` -> `400`.
- `GET /api/recommend_multi_stream?query=solar&use_explanation=true&top_k=5` -> `200`, `text/event-stream`, parses `data: ` lines, verifies `progress` events for `step_id` `0`, `1`, `2` (each with `starting` and `completed` + `timestamp`), followed by `type == "complete"`, `status == "success"`, and valid `recommendations`.
- `POST /api/recommend_multi_stream` with JSON `{"query": "BIM", "use_explanation": true, "top_k": 3}` -> `200`, succeeds without the legacy `.lower()` `AttributeError` bug!
- `GET /api/visualization_data` -> `200`, returns `plot_data` list.

---

## 3. Tier 2: Live DeepSeek A/B Benchmark (`scripts/benchmark_pipelines.py`)

This script calls the live DeepSeek API using `DEEPSEEK_API_KEY` from `.env` and compares `cached_context` vs `agentic_tree` on the same 12-query golden benchmark.

> **Important Note on Course IDs:** Some VilniusTech IDs contain Baltic Unicode characters (e.g., `Š`, `ū`, `č`). Always resolve expected IDs dynamically from `course_metadata_cache.json` by exact UTF-8 string or stable ID prefix (`MS10_N14`, `MS10_N17`, etc.) inside Python — never hardcode Windows-terminal mojibake.

### 3.1 Golden 12-Query Evaluation Set

| # | Query | Type | Expected Course(s) (Must Include) |
|---|---|---|---|
| 1 | `"solar energy systems design and simulation"` | In-domain (specific) | `! Nr. 2_A.Prozuments_WP3_MS6` |
| 2 | `"blockchain applications in construction"` | In-domain (empty-topics edge case) | `MS7_N2- E-course A Banaitis` |
| 3 | `"ultrasonic non-destructive testing of building materials"` | In-domain (specific) | `Nr. 13_MS12_Ratassepp` |
| 4 | `"BIM and digital twins for smart housing"` | In-domain (multi-match) | At least 2 of: `Nr. 1_MS8_Roode Liias imp`, `Nr. 2_MS8_Practical digital twins - Raido Puust`, `Nr. 7_MS6-Pikas BIM for Construction Management` |
| 5 | `"IoT sensors and actuators for smart housing"` | In-domain (specific) | `! Nr. 15_J.SIpkovs_WP3_MS8` |
| 6 | `"building carbon footprint reporting and life cycle assessment"` | In-domain (multi-match) | At least 2 of: `Nr. 14_MS13- K-AKertsmik-1`, `Nr. 15_MS13- KAKertsmik-2`, `Nr. 16_MS13-LCA_V.Voronova` |
| 7 | `"low-carbon concrete and composite structural design"` | In-domain (multi-match) | At least 2 of courses with ID prefixes: `MS10_N10`, `MS10_N12`, `MS10_N14`, `MS10_N17` |
| 8 | `"efficient HVAC control and indoor air quality"` | In-domain (multi-match) | At least 2 of: `Nr. 8_MS13-Efficient HVAC control and management`, `! Nr. 1_A.Zajacs_WP3_MS9`, `Nr. 3_A.Prozuments_WP4_MS10` |
| 9 | `"construction economics and housing policies for decarbonisation"` | In-domain (multi-match) | At least 2 of: `Nr. 3_MS15- Virgo Sulakatko (17.10.25)`, `Nr. 8_IA_JZ_LJ_WP5_MS15`, `Nr. 14_A.Kundzina_WP5_MS15` |
| 10 | `"machine learning and big data analytics for buildings"` | In-domain (multi-match) | At least 1 of: `Nr. 9_MS6-_ML_EPJB`, `MS6_N8- E-course N_Banaitiene` |
| 11 | `"medical cardiology and surgical pharmacology"` | Out-of-scope | **MUST return `0` courses** |
| 12 | `"French pastry baking and culinary techniques"` | Out-of-scope | **MUST return `0` courses** |

*(Note: Do NOT use "quantum computing" as an out-of-scope query — `Nr. 6_MS17_Advanced Digital Tech in CPM-WITT` legitimately teaches quantum computing applications in construction project management.)*

### 3.2 Benchmark Protocol
1. Load `DEEPSEEK_API_KEY` from `.env`.
2. For each mode (`cached_context`, then `agentic_tree`):
   - Run Query #1 **twice**: record Run 1 separately as **Cold Cache** latency/tokens, and Runs 2–12 (including Query #1 Run 2) as **Warm Cache** runs.
   - Use `top_k=5`, `use_explanation=True`.
3. Compute and print a Markdown comparison table + save raw details to `benchmark_results.json` (add `benchmark_results.json` to `.gitignore` or keep as gitignored artifact):
   - **Cold latency (s)**
   - **Warm mean latency (s)** and **Warm p95 latency (s)**
   - **Cache hit ratio** (`sum(prompt_cache_hit_tokens) / sum(prompt_tokens)`) on warm runs
   - **Mean prompt tokens / completion tokens per query**
   - **Golden Recall / Hit Rate** (`X / 10` in-domain queries passing expectation)
   - **Out-of-Scope False Positive Rate** (`X / 2` — target `0%`)
   - **Option 2 Short-Circuit Rate on Out-of-Scope** (`X / 2` — target `100%`)
   - **Cross-Option Agreement:** Mean Jaccard similarity of top-5 returned `course_id` sets across the 10 in-domain queries.

---

## 4. Tier 3: Frontend Smoke Test (Manual / Browser)

1. Start Flask server with `PIPELINE_MODE=cached_context`:
   - Open `http://localhost:5000`
   - Run `"solar energy systems design and simulation"` -> verify `SearchProgress` animates steps `0 -> 1 -> 2 -> Ready!`, recommendation cards display title, university, relevance badge, summary, explanation, and `matched_concepts` badges.
   - Run `"French pastry baking"` -> verify clean empty-state message (no crash).
   - Visit `/visualization` -> verify Plotly UMAP chart renders unchanged.
2. Restart (or toggle `PIPELINE_MODE=agentic_tree`) and repeat the same 3 checks.

---

## 5. Tier 4: Final Verification Checklist (For Reviewer Verification)

| # | Check | Pass Criteria |
|---|---|---|
| 1 | Zero frontend modifications | `react-frontend/` and `static/` untouched |
| 2 | No secrets committed | Zero hardcoded `sk-...` keys anywhere in repo; `.env` gitignored; `.env.example` uses placeholder |
| 3 | Offline unit & contract suite | `pytest -v` passes 100% with 0 failures |
| 4 | Taxonomy tree coverage | `course_tree.json` covers 49/49 unique `course_id`s, `<= 3,500` tokens |
| 5 | Option 1 latency & caching | Warm mean latency `< 5.0s`; warm cache hit ratio `>= 70%` |
| 6 | Option 2 latency & short-circuit | Warm mean latency `< 8.0s`; `<= 2` LLM calls/query; `1` call on out-of-scope |
| 7 | In-domain golden recall | Both options pass `>= 9/10` (`>= 90%`) in-domain queries |
| 8 | Out-of-scope precision | Both options return `0` courses on both out-of-scope queries (`0%` false positive) |
| 9 | SSE `GET` and `POST` compatibility | Both `GET` and `POST` `/api/recommend_multi_stream` work cleanly |
| 10 | Comparison output produced | `benchmark_results.json` and summary comparison table available for review |
