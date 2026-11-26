# Option 2 Specification: Tree-Structured Metadata + Bounded Agentic Scout (`agentic_tree`)

## 1. Design Rationale

Option 2 implements a modern **vectorless, reasoning-based Agentic RAG** pattern (inspired by PageIndex / hierarchical index scouting):
1. **Offline Index (`course_tree.json`):** All 49 courses are organized into a compact 2-level domain taxonomy tree (~2–3k tokens total) with concise summaries and description-derived tags.
2. **Local Lexical Safety Net (<5ms):** A pure-Python BM25/keyword scorer runs locally on every query to catch exact rare acronyms/terms (`blockchain`, `ultrasonic`, `photonics`, `geotechnical`, `BIM`, `LCA`, `HVAC`) and pass them as hints to the Scout.
3. **Bounded 2-Phase Agentic Pipeline (NO unbounded ReAct loops):**
   - **Phase 1 — Tree Scout (LLM Call #1):** Inspects the compact tree (cached prefix) + lexical hints, decides if the query is in-domain, selects 1–3 taxonomy branches, and shortlists `0..12` candidate `Cxx` refs. **Short-circuits immediately in 1 call if out-of-scope.**
   - **Phase 1.5 — Candidate Hydration (<5ms):** Loads full, un-truncated metadata for only the shortlisted candidates (capped at 12).
   - **Phase 2 — Deep Inspector & Advisor (LLM Call #2):** Evaluates full descriptions and topics of ONLY the shortlisted candidates, filters by strict `relevance_score >= 0.70`, and writes `matched_concepts`, `selection_reason`, and `explanation`.

- **Expected latency:** ~3–6 seconds (~1–2s when short-circuited out-of-scope)
- **LLM calls per query:** 2 (1 if out-of-scope)
- **Why keep this alongside Option 1:** Scales cleanly if the catalog grows to hundreds of courses or full module syllabi/PDFs, exposes transparent `agent_trace` reasoning, and mirrors real agentic retrieval without vector-DB maintenance.

---

## 2. Offline Tree Index Builder (`scripts/build_course_tree.py` -> `course_tree.json`)

### 2.1 Recommended Top-Level Taxonomy (7 Domain Branches)
The offline script should organize the 49 courses from `course_metadata_cache.json` into these 7 domain branches (with optional 2nd-level `subtopics` or direct `courses` lists — keep structure shallow, max 2 levels):

1. `bim_digital_twins` — **BIM, Digital Twins & Digital Construction** (BIM workflows, digital twins, 3D laser scanning, photogrammetry, digital auditing, blockchain in construction)
2. `energy_hvac_solar` — **Energy Systems, Solar, HVAC & District Energy** (solar PV/thermal, HVAC control, non-refrigerant cooling, smart district energy, lighting/photonics)
3. `smart_buildings_iot_ai` — **Smart Buildings, IoT, Sensors, AI & Big Data** (IoT sensors/actuators, cognitive/affective buildings, ML, big data analytics, SHM real-time monitoring, robotics/drones)
4. `circular_lca_decarbonisation` — **Circular Economy, LCA, Carbon Footprint & Climate Adaptation** (building carbon footprint theory/reporting, product LCA, circular construction, zero-waste disassembly, climate-resilient housing)
5. `sustainable_structural_materials` — **Low-Carbon Concrete, Composites, Waste Materials & Testing** (low-carbon concrete, geopolymers, waste-based materials, composite structures, timber/steel, ultrasonic NDT, geotechnical soil testing)
6. `envelope_renovation_iaq` — **Building Envelopes, Renovation, Thermal Comfort & IAQ** (well-insulated building envelopes, hygrothermal performance, residential renovation, condition assessment, indoor air quality & thermal comfort)
7. `economics_policy_management` — **Construction Economics, Project Management, Policy & Finance** (AEC economics, cost planning, construction project management, EU Green Deal, energy citizenship, housing decarbonisation finance)

### 2.2 Multi-Tagging & Leaf Node Schema
- **Multi-tagging:** Allow each course (`C01`..`C49`) to appear in **1 or 2 branches** (e.g., *Practical digital twins for smart housing and decarbonisation* belongs in `bim_digital_twins` and optionally `circular_lca_decarbonisation`; *Blockchain and the Built Environment* belongs in `bim_digital_twins` or `economics_policy_management`).
- **Leaf Node Schema:**
  ```json
  {
    "ref": "C18",
    "course_id": "MS7_N2- E-course A Banaitis",
    "title": "Blockchain and the Built Environment",
    "university_short": "VilniusTech",
    "summary": "Distributed ledger, smart contracts, tokenization, and BIM/supply-chain transparency in the built environment.",
    "tags": ["blockchain", "smart contracts", "tokenization", "bim", "supply chain", "decentralized systems"]
  }
  ```
  - `summary`: `<= 22` words, factual, derived strictly from `description`.
  - `tags`: `3–6` lowercase keywords derived from BOTH `description` and `topics_covered` (crucial so the 3 courses with empty `topics_covered` still get rich tags!).

### 2.3 `course_tree.json` Top-Level Schema
```json
{
  "version": "1.0",
  "generated_at": "2026-...",
  "total_unique_courses": 49,
  "branches": [
    {
      "branch_id": "bim_digital_twins",
      "name": "BIM, Digital Twins & Digital Construction",
      "description": "Building Information Modeling, digital twins, 3D scanning, material banks, blockchain.",
      "courses": [ ... ]
    }
  ]
}
```

### 2.4 Strict Build-Time Invariants (`scripts/build_course_tree.py`)
After calling DeepSeek to classify courses into the 7 branches (and optionally fixing/assigning any missed course in a targeted follow-up or deterministic fallback), the script MUST validate and **exit non-zero** if any check fails:
1. Every `course_id` in `course_metadata_cache.json` (all 49) appears in **at least 1** branch (100% coverage).
2. Zero unknown `course_id`s or `ref`s exist in `course_tree.json`.
3. Every leaf's `ref` and `title` match `Catalog` (`C01`..`C49`).
4. Every leaf has a non-empty `summary` (`<= 25` words) and `>= 3` non-empty `tags`.
5. No course appears more than twice across branches (keeps tree compact).
6. Compact serialized tree size (`render_compact_tree(tree)`) is **`<= 14,000` characters (~3,500 tokens)**.
7. Deterministic ordering: branches in fixed order; courses inside each branch sorted by `ref`.

---

## 3. Fast Local Lexical Safety Net (`backend/catalog.py`)

Implement `Catalog.lexical_search(query: str, top_k: int = 5) -> List[LexicalHint]` in pure Python (zero external dependencies):
- Tokenize (`re.findall(r"[a-z0-9]+", text.lower())`) and remove minimal English stopwords (`the`, `and`, `for`, `in`, `of`, `to`, `with`, `a`, `on`, `by`, `is`).
- Index per-course fields with simple field weighting or BM25-like IDF weighting:
  - Title tokens: weight `3.0`
  - `topics_covered` tokens: weight `2.0`
  - `description` tokens: weight `1.0`
- Also normalize common domain acronyms/synonyms in query expansion locally if helpful (pure Python dict, optional, e.g., `pv` -> `photovoltaic`, `iaq` -> `indoor air quality`, `ut` -> `ultrasonic`, `shm` -> `structural health monitoring`).
- Return top `top_k` courses with `score > 0`, including `course_ref`, `course_title`, `score`, and `matched_terms`.
- Execution time: `< 5 ms`.

---

## 4. Runtime Bounded 2-Phase Pipeline (`backend/pipelines/agentic_tree.py`)

### 4.1 Phase 1 — Tree Scout (`step_id: 0`, `step_name: "tree_scouting"`)
- **Static `system` prompt (prefix-cached by DeepSeek):**
  - Role: Course Catalog Scout Agent.
  - Rules:
    - First decide `in_domain`: `true` if the query relates to construction, architecture, buildings, housing, civil engineering, building materials, energy/HVAC/solar, IoT/BIM/AI in built environments, sustainability/LCA/decarbonisation, or AEC economics/management. Set `in_domain: false` for unrelated domains (e.g., medicine, culinary arts, unrelated software/finance).
    - If `in_domain` is `false`, set `selected_branches: []` and `candidate_refs: []`.
    - Otherwise, select 1–3 relevant `branch_id`s and shortlist `1` to `12` unique `candidate_refs` (`Cxx`) ordered from most promising to least promising.
    - Pay attention to both the branch tree summaries/tags AND the `Lexical Hints` provided in the user prompt.
  - JSON schema (`ScoutDecision`).
  - Full compact rendered `course_tree.json` (`<= 3,500` tokens):
    ```text
    ## [bim_digital_twins] BIM, Digital Twins & Digital Construction
    Focus: Building Information Modeling, digital twins, 3D scanning, material banks, blockchain.
    - C01 | TalTech | Digital twins in real estate management | Real estate digital twins, simulation, maintenance... [tags: digital twin, real estate, simulation]
    ...
    ```
- **Dynamic `user` message:**
  ```text
  User Query: "{query}"
  Target Top K: {top_k}
  Lexical Hints (local keyword matches):
  - C18: "Blockchain and the Built Environment" (matched: blockchain)
  ... (or "None")

  Return valid JSON matching the ScoutDecision schema.
  ```
- **Pydantic Schema (`ScoutDecision`):**
  ```python
  class ScoutDecision(BaseModel):
      in_domain: bool
      selected_branches: List[str] = Field(default_factory=list, max_length=4)
      candidate_refs: List[str] = Field(default_factory=list, max_length=12)
      scout_reasoning: str = Field(..., min_length=1)
  ```
- **LLM Parameters:** `model=DEEPSEEK_MODEL`, `temperature=0.0`, `max_tokens=600`, `response_format={"type": "json_object"}`.
- **Short-Circuit Check:**
  - Validate `candidate_refs` against `catalog.ref_to_course`.
  - If `not scout.in_domain` OR (`len(valid_candidate_refs) == 0` and no high-confidence lexical match):
    - Still emit SSE `step_id: 1` and `step_id: 2` (`completed`, `time_taken=0.0`) so `SearchProgress.tsx` cleanly transitions to `"Ready!"`.
    - Return `recommendations: []` immediately (`total_llm_calls = 1`, `short_circuited = True`).

### 4.2 Phase 1.5 — Candidate Hydration (`step_id: 1`, `step_name: "candidate_retrieval"`)
- Pure Python (`< 5 ms`):
  1. Take valid deduplicated `candidate_refs` from `ScoutDecision` (preserving order).
  2. Safety-net merge: if any top-2 `LexicalHint` has `>= 2` matched non-trivial query terms (or exact rare keyword match in title) and isn't already in `candidate_refs`, append it if `len(candidates) < 12`.
  3. Cap total candidates at `MAX_AGENT_CANDIDATES = 12`.
  4. Load full **un-truncated** `description`, `topics_covered`, `university`, and `course_title` for each candidate.

### 4.3 Phase 2 — Deep Inspector & Advisor (`step_id: 2`, `step_name: "deep_validation"`)
- **Static `system` prompt:**
  - Expert Course Advisor instructions + strict `>= 0.70` direct-relevance criteria + `CourseSelectionLLMResponse` JSON schema (exact same schema & rules as Option 1!).
- **Dynamic `user` message:**
  - `User Query`, `top_k`, `use_explanation`, plus the full un-truncated candidate blocks for ONLY the `1..12` shortlisted courses.
- **LLM Parameters:** `model=DEEPSEEK_MODEL`, `temperature=0.1`, `max_tokens=1800`, `response_format={"type": "json_object"}`.
- **Post-Processing:**
  - Identical Python guardrails & hydration as Option 1 (`relevance_score >= 0.70`, deduplicate, sort descending, slice `[:top_k]`, `format_course_response()`).

---

## 5. Response Metadata & `agent_trace`

In addition to all standard `/api/recommend` and SSE `complete` fields:
- `pipeline_mode`: `"agentic_tree"`
- `search_method`: `"Agentic Tree RAG (Scout + Deep Inspector, DeepSeek)"`
- `processing_time`:
  ```json
  {
    "total": 3.45,
    "scout_time": 1.12,
    "retrieval_time": 0.01,
    "inspector_time": 2.31
  }
  ```
- `usage` (summed across Phase 1 + Phase 2):
  ```json
  {
    "total_llm_calls": 2,
    "prompt_tokens": 5840,
    "completion_tokens": 410,
    "prompt_cache_hit_tokens": 2600,
    "prompt_cache_miss_tokens": 3240
  }
  ```
- `agent_trace`:
  ```json
  {
    "in_domain": true,
    "selected_branches": ["energy_hvac_solar"],
    "lexical_hints": [{"ref": "C37", "matched_terms": ["solar", "energy", "simulation"]}],
    "scouted_candidates": ["C37", "C42", "C17"],
    "hydrated_count": 3,
    "scout_reasoning": "Selected energy_hvac_solar because the query targets solar PV and thermal system simulation.",
    "short_circuited": false
  }
  ```

---

## 6. SSE Step Mapping (`/api/recommend_multi_stream`)

1. **Step 0 (`step_name="tree_scouting"`):**
   - Starting: `"Scouting course taxonomy tree for relevant domains..."` -> `: keep-alive\n\n` -> Phase 1 LLM call -> Completed (`time_taken=scout_time`).
2. **Step 1 (`step_name="candidate_retrieval"`):**
   - Starting: `"Loading full syllabi for shortlisted candidate courses..."` -> Hydrate 0–12 courses -> Completed (`time_taken=retrieval_time`, `details={"candidates": len(hydrated)}`).
3. **Step 2 (`step_name="deep_validation"`):**
   - Starting: `"Deep-inspecting shortlisted courses and generating explanations..."`
   - If `short_circuited`: emit Completed immediately (`time_taken=0.0`).
   - Otherwise: emit `: keep-alive\n\n` -> Phase 2 LLM call + validation -> Completed (`time_taken=inspector_time`).
4. **Final Event (`type="complete"`):** Full response with `recommendations`, `processing_time`, `usage`, and `agent_trace`.

---

## 7. Acceptance Criteria

1. `course_tree.json` covers 49/49 unique `course_id`s with `0` unknown IDs and compact tree size `<= 3,500` tokens.
2. Out-of-scope queries trigger `in_domain=false` and `short_circuited=true` (`total_llm_calls == 1`, `recommendations == []`).
3. In-domain queries make at most `2` LLM calls (`total_llm_calls <= 2`) and inspect at most `12` full courses in Phase 2.
4. End-to-end warm latency `< 7.0s` (target ~3–5s).
5. Lexical safety net reliably surfaces courses with empty `topics_covered` (e.g., `MS7_N2` for `"blockchain"`).
