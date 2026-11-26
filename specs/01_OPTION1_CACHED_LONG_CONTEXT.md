# Option 1 Specification: Single-Call Cached Long-Context (`cached_context`)

## 1. Design Rationale

With **49 courses** totaling **~15.8k tokens** of clean metadata, the entire course catalog fits comfortably inside a single DeepSeek `deepseek-chat` context window (128k). By keeping the instructions and full 49-course catalog byte-identical at the start of the `system` message, DeepSeek's **automatic disk prefix caching** caches the ~16k-token catalog across all user queries, leaving only ~30–100 uncached query tokens per request.

- **Expected latency:** ~2–4 seconds (vs ~44s legacy)
- **LLM calls per query:** 1
- **Reranker calls per query:** 0
- **Catalog recall:** 100% (every course's full `description` and `topics_covered` are seen directly without truncation or retrieval blind spots)

---

## 2. Deterministic Catalog Prompt Construction (`backend/catalog.py` & `backend/pipelines/cached_context.py`)

### 2.1 Reference ID Assignment (`C01`..`C49`)
At application startup (`Catalog.load()`):
1. Load `course_metadata_cache.json` (`courses` dict).
2. Sort courses lexicographically by `course_id` (`sorted(courses.keys())`).
3. Assign 1-based two-digit reference codes `C01`, `C02`, ..., `C49` (`f"C{idx:02d}"`).
4. Maintain bidirectional dictionaries:
   - `ref_to_course: Dict[str, CourseRecord]`
   - `id_to_ref: Dict[str, str]`

### 2.2 Canonical Course Text Block
For each course in `C01`..`C49` order:
- Use `description = (raw.get("description") or raw.get("enhanced_description") or "").strip()`.
- Use `topics = raw.get("topics_covered") or []`.
- If `topics` is empty (3 courses in dataset), render `(see description above)`.
- Format each entry compactly and deterministically:
```text
[C01] Solar Energy Systems Design and Simulation | Riga Technical University (RTU)
Description: This course provides an overview of solar energy system design and simulation...
Topics: Solar energy fundamentals, Photovoltaic (PV) systems, Solar thermal systems, ...
```

### 2.3 Immutable `system` Message (Cache-Critical)
Construct `STATIC_SYSTEM_PROMPT` **once** after catalog load and store it as an immutable module/instance string.

**STRICT CACHE INVARIANT:**
- The `system` message MUST NOT contain `user_query`, `top_k`, `use_explanation`, timestamps, request IDs, or any per-request variation.
- All dynamic request values go exclusively into the `user` message.

Recommended `STATIC_SYSTEM_PROMPT` structure:
1. Role & domain context (expert course advisor for Skills4Deca Baltic construction/AEC education across TalTech, VilniusTech, RTU).
2. Strict selection rules:
   - Select ONLY courses that **directly** match the user's requested topic, technology, or domain.
   - Do NOT return loosely related or tangential courses just to fill `top_k`.
   - Do NOT return foundational/prerequisite courses unless the user specifically asks for fundamentals/overview.
   - If the user's query is unrelated to construction, built environment, buildings, civil engineering, energy systems, sustainability, or materials — or if no courses directly match — return `{"selected_courses": []}`.
   - Only select courses with `relevance_score >= 0.70`.
   - Return at most `top_k` courses, sorted descending by `relevance_score`.
   - Cite only facts present in the provided course description/topics. Do not invent topics or tools not listed for that course.
3. Exact JSON output schema requirement (must include the word `JSON`):
   ```json
   {
     "selected_courses": [
       {
         "course_ref": "C01",
         "relevance_score": 0.92,
         "matched_concepts": ["Concept 1", "Concept 2"],
         "selection_reason": "1-2 sentences citing specific matching topics/content from this course.",
         "explanation": "2-3 personalized sentences explaining how this course helps the user's specific goal."
       }
     ]
   }
   ```
4. The full `[C01]`..`[C49]` course catalog block.

### 2.4 Dynamic `user` Message
```text
User Query: "{query}"
Max Courses (top_k): {top_k}
Include Explanation: {str(use_explanation).lower()}

Return valid JSON matching the required schema. If Include Explanation is false, set "explanation" to "" (empty string).
```

---

## 3. Pydantic Schema & Post-Processing (`backend/schemas.py` & `backend/pipelines/cached_context.py`)

### 3.1 LLM Response Schema
```python
class CachedCourseSelection(BaseModel):
    course_ref: str = Field(..., pattern=r"^C\d{2}$")
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    matched_concepts: List[str] = Field(default_factory=list, max_length=6)
    selection_reason: str = Field(..., min_length=1)
    explanation: str = Field(default="")

class CourseSelectionLLMResponse(BaseModel):
    selected_courses: List[CachedCourseSelection] = Field(default_factory=list)
```

### 3.2 Deterministic Python Guardrails & Hydration
After receiving and validating `CourseSelectionLLMResponse`:
1. Iterate over `response.selected_courses`.
2. Drop any item whose `course_ref` is not in `catalog.ref_to_course` (log a warning).
3. Deduplicate by `course_ref` (keep highest score if duplicated).
4. Enforce `item.relevance_score >= 0.70` in Python (even if the LLM slipped a `0.65` through).
5. Sort descending by `relevance_score` and slice `[:top_k]`.
6. Hydrate each selected item using the canonical `CourseRecord` from `catalog`:
   - `course_id`, `course_title`, `university`, `university_short`, `description`, `topics_covered`
   - `course_summary = truncate_at_sentence(description, max_chars=500)`
   - `llm_relevance_score = round(item.relevance_score, 4)`
   - `reranker_score = llm_relevance_score`
   - `theme_match = round(llm_relevance_score * 100, 1)`
   - `subtopic_coverage = round(llm_relevance_score * 100, 1)`
   - `llm_selection_reason = item.selection_reason.strip()`
   - `explanation = item.explanation.strip() if use_explanation else ""` (if `use_explanation=True` and empty, fall back to `item.selection_reason` or `DEFAULT_EXPLANATION`)
   - `matched_concepts = [c.strip() for c in item.matched_concepts if c.strip()][:5]`

---

## 4. DeepSeek Call Settings

- `model`: `DEEPSEEK_MODEL` (`deepseek-chat`)
- `temperature`: `0.1` (deterministic ranking & JSON adherence)
- `max_tokens`: `1800`
- `response_format`: `{"type": "json_object"}`
- `timeout`: `45.0` seconds
- Retries: max `1` retry on `json.JSONDecodeError`, `pydantic.ValidationError`, or transient API timeout/5xx error (backoff `0.5s`).

---

## 5. SSE Streaming Integration (`/api/recommend_multi_stream`)

To integrate seamlessly with `SearchProgress.tsx` (steps `0`, `1`, `2`, then `complete`):

1. **Step 0 (`step_name="catalog_context"`, `status="starting"` -> `"completed"`):**
   - Emit starting: `"Loading 49-course catalog prefix context..."`
   - Prepare static system prompt + user message (< 0.05s) and emit `completed` with `time_taken`.
2. **Step 1 (`step_name="deep_matching"`, `status="starting"` -> `"completed"`):**
   - Emit starting: `"Matching all 49 courses with DeepSeek cached context..."`
   - Emit `: keep-alive\n\n`
   - Execute single DeepSeek API call (`llm_time`).
   - Emit `completed` with `time_taken=llm_time`.
3. **Step 2 (`step_name="validation"`, `status="starting"` -> `"completed"`):**
   - Emit starting: `"Validating schema, relevance threshold, and explanations..."`
   - Run Pydantic validation, threshold filtering, and course hydration (`validation_time`).
   - Emit `completed` with `time_taken=validation_time`.
4. **Final Event (`type="complete"`):**
   - Include `status="success"`, `recommendations`, `total_results`, `pipeline_mode="cached_context"`, `search_method="Single-Call Cached Long-Context (DeepSeek)"`, `processing_time`, and `usage`.

---

## 6. Acceptance Criteria

1. `build_static_catalog_prompt()` produces the exact same string across requests regardless of `query` or `top_k`.
2. Empty/missing `topics_covered` courses (`MS7_N2`, `Nr. 12`, `MS8_N4`) are still searchable and selectable via their full `description`.
3. Duplicate-title courses (`MS9_N3` vs `MS10_N7`; `Nr. 4_A.Prozuments` vs `! Nr. 4_A.Borodinecs`) remain independently addressable via distinct `Cxx` refs.
4. Out-of-scope queries return `recommendations: []` (0 false positives).
5. On consecutive live calls (call #2+), `prompt_cache_hit_tokens / prompt_tokens >= 0.70` and warm end-to-end latency is `< 5.0s` (target ~2–4s).
