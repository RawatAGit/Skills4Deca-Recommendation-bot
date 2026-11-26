#!/usr/bin/env python3
"""Live DeepSeek A/B benchmark: ``cached_context`` vs ``agentic_tree``.

Runs a 12-query golden set (10 in-domain, 2 out-of-scope) against the live
DeepSeek API, records cold/warm latency, cache hit rate, token usage, golden
recall, out-of-scope false positives, short-circuit rate, and cross-option
agreement.  Writes ``benchmark_results.json`` (gitignored) and prints a
Markdown comparison table.

Usage:
    set DEEPSEEK_API_KEY in .env, then:
    python scripts/benchmark_pipelines.py
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.catalog import Catalog, load_course_tree  # noqa: E402
from backend.config import COURSES_PATH, TREE_PATH, get_settings  # noqa: E402
from backend.pipelines import run_pipeline  # noqa: E402

RESULTS_PATH = os.path.join(PROJECT_ROOT, "benchmark_results.json")
MODES = ("cached_context", "agentic_tree")
TOP_K = 5

# DeepSeek V3.x (deepseek-chat) list pricing in USD per 1M tokens (override via env).
PRICE_CACHE_HIT_PER_1M = float(os.getenv("DEEPSEEK_PRICE_CACHE_HIT_PER_1M", "0.028"))
PRICE_CACHE_MISS_PER_1M = float(os.getenv("DEEPSEEK_PRICE_CACHE_MISS_PER_1M", "0.28"))
PRICE_OUTPUT_PER_1M = float(os.getenv("DEEPSEEK_PRICE_OUTPUT_PER_1M", "0.42"))

# (query, expectation) where expectation is None for out-of-scope, or a dict
# with ``prefixes`` and ``min_matches``.
GOLDEN_QUERIES: Sequence[Dict[str, Any]] = (
    {
        "query": "solar energy systems design and simulation",
        "type": "in_domain",
        "prefixes": ["! Nr. 2_A.Prozuments_WP3_MS6"],
        "min_matches": 1,
    },
    {
        "query": "blockchain applications in construction",
        "type": "in_domain",
        "prefixes": ["MS7_N2- E-course A Banaitis"],
        "min_matches": 1,
    },
    {
        "query": "ultrasonic non-destructive testing of building materials",
        "type": "in_domain",
        "prefixes": ["Nr. 13_MS12_Ratassepp"],
        "min_matches": 1,
    },
    {
        "query": "BIM and digital twins for smart housing",
        "type": "in_domain",
        "prefixes": [
            "Nr. 1_MS8_Roode Liias imp",
            "Nr. 2_MS8_Practical digital twins",
            "Nr. 7_MS6-Pikas BIM",
        ],
        "min_matches": 2,
    },
    {
        "query": "IoT sensors and actuators for smart housing",
        "type": "in_domain",
        "prefixes": ["! Nr. 15_J.SIpkovs_WP3_MS8"],
        "min_matches": 1,
    },
    {
        "query": "building carbon footprint reporting and life cycle assessment",
        "type": "in_domain",
        "prefixes": [
            "Nr. 14_MS13- K-AKertsmik-1",
            "Nr. 15_MS13- KAKertsmik-2",
            "Nr. 16_MS13-LCA",
        ],
        "min_matches": 2,
    },
    {
        "query": "low-carbon concrete and composite structural design",
        "type": "in_domain",
        "prefixes": ["MS10_N10", "MS10_N12", "MS10_N14", "MS10_N17"],
        "min_matches": 2,
    },
    {
        "query": "efficient HVAC control and indoor air quality",
        "type": "in_domain",
        "prefixes": [
            "Nr. 8_MS13-Efficient HVAC",
            "! Nr. 1_A.Zajacs_WP3_MS9",
            "Nr. 3_A.Prozuments_WP4_MS10",
        ],
        "min_matches": 2,
    },
    {
        "query": "construction economics and housing policies for decarbonisation",
        "type": "in_domain",
        "prefixes": [
            "Nr. 3_MS15- Virgo Sulakatko",
            "Nr. 8_IA_JZ_LJ_WP5_MS15",
            "Nr. 14_A.Kundzina_WP5_MS15",
        ],
        "min_matches": 2,
    },
    {
        "query": "machine learning and big data analytics for buildings",
        "type": "in_domain",
        "prefixes": ["Nr. 9_MS6-_ML_EPJB", "MS6_N8- E-course N_Banaitiene"],
        "min_matches": 1,
    },
    {
        "query": "medical cardiology and surgical pharmacology",
        "type": "out_of_scope",
        "prefixes": [],
        "min_matches": 0,
    },
    {
        "query": "French pastry baking and culinary techniques",
        "type": "out_of_scope",
        "prefixes": [],
        "min_matches": 0,
    },
)


def resolve_prefixes(catalog: Catalog, prefixes: Sequence[str]) -> List[str]:
    resolved: List[str] = []
    for prefix in prefixes:
        matches = [
            course_id
            for course_id in catalog.id_to_ref
            if course_id.startswith(prefix)
        ]
        if len(matches) != 1:
            raise SystemExit(
                f"Expected exactly one course for prefix {prefix!r}, got {matches}"
            )
        resolved.append(matches[0])
    return resolved


def percentile(values: List[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(ratio * (len(ordered) - 1))))
    return ordered[index]


def cache_ratio(usage: Dict[str, int]) -> float:
    prompt = usage.get("prompt_tokens", 0)
    if not prompt:
        return 0.0
    return usage.get("prompt_cache_hit_tokens", 0) / prompt


def jaccard(left: Sequence[str], right: Sequence[str]) -> float:
    left_set, right_set = set(left), set(right)
    if not left_set and not right_set:
        return 1.0
    return len(left_set & right_set) / max(1, len(left_set | right_set))


def run_mode(
    mode: str,
    catalog: Catalog,
    course_tree: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    runs: List[Dict[str, Any]] = []

    for index, item in enumerate(GOLDEN_QUERIES):
        repetitions = 2 if index == 0 else 1
        for repetition in range(repetitions):
            warm = not (index == 0 and repetition == 0)
            started = time.perf_counter()
            result = run_pipeline(
                mode=mode,
                query=item["query"],
                catalog=catalog,
                course_tree=course_tree,
                top_k=TOP_K,
                use_explanation=True,
            )
            elapsed = time.perf_counter() - started
            runs.append(
                {
                    "query_index": index + 1,
                    "query": item["query"],
                    "query_type": item["type"],
                    "warm": warm,
                    "latency_s": round(elapsed, 4),
                    "recommended_ids": [
                        rec["course_id"] for rec in result["recommendations"]
                    ],
                    "recommendations": result["recommendations"],
                    "usage": result["usage"],
                    "agent_trace": result.get("agent_trace"),
                }
            )
            print(
                f"[{mode}] Q{index + 1:02d} "
                f"{'warm' if warm else 'cold'} {elapsed:.2f}s "
                f"-> {len(result['recommendations'])} result(s)"
            )

    return {"mode": mode, "runs": runs, "summary": summarize(mode, runs, catalog)}


def summarize(mode: str, runs: List[Dict[str, Any]], catalog: Catalog) -> Dict[str, Any]:
    cold = [run for run in runs if not run["warm"]]
    warm = [run for run in runs if run["warm"]]
    warm_latencies = [run["latency_s"] for run in warm]

    warm_usage = {
        key: sum(run["usage"].get(key, 0) for run in warm)
        for key in (
            "prompt_tokens",
            "completion_tokens",
            "prompt_cache_hit_tokens",
            "prompt_cache_miss_tokens",
        )
    }

    # Only evaluate the final (warm) run of each query.
    latest_by_query: Dict[int, Dict[str, Any]] = {}
    for run in runs:
        latest_by_query[run["query_index"]] = run
    in_domain_latest = [
        latest_by_query[index]
        for index in sorted(latest_by_query)
        if latest_by_query[index]["query_type"] == "in_domain"
    ]
    out_of_scope_latest = [
        latest_by_query[index]
        for index in sorted(latest_by_query)
        if latest_by_query[index]["query_type"] == "out_of_scope"
    ]

    golden_hits = 0
    for run in in_domain_latest:
        expected = resolve_prefixes(
            catalog, GOLDEN_QUERIES[run["query_index"] - 1]["prefixes"]
        )
        min_matches = GOLDEN_QUERIES[run["query_index"] - 1]["min_matches"]
        overlap = len(set(expected) & set(run["recommended_ids"]))
        if overlap >= min_matches:
            golden_hits += 1

    false_positives = sum(1 for run in out_of_scope_latest if run["recommended_ids"])
    short_circuits = sum(
        1
        for run in out_of_scope_latest
        if (run.get("agent_trace") or {}).get("short_circuited")
    )

    warm_count = max(1, len(warm))
    est_cost_1k = (
        (
            (warm_usage["prompt_cache_hit_tokens"] / 1_000_000) * PRICE_CACHE_HIT_PER_1M
            + (warm_usage["prompt_cache_miss_tokens"] / 1_000_000)
            * PRICE_CACHE_MISS_PER_1M
            + (warm_usage["completion_tokens"] / 1_000_000) * PRICE_OUTPUT_PER_1M
        )
        / warm_count
        * 1000
    )

    return {
        "cold_latency_s": round(cold[0]["latency_s"], 4) if cold else 0.0,
        "warm_mean_latency_s": round(statistics.mean(warm_latencies), 4)
        if warm_latencies
        else 0.0,
        "warm_p95_latency_s": round(percentile(warm_latencies, 0.95), 4),
        "warm_cache_hit_ratio": round(cache_ratio(warm_usage), 4),
        "mean_prompt_tokens": round(warm_usage["prompt_tokens"] / warm_count, 1),
        "mean_completion_tokens": round(
            warm_usage["completion_tokens"] / warm_count, 1
        ),
        "est_cost_per_1k_warm_queries_usd": round(est_cost_1k, 4),
        "total_llm_calls": sum(run["usage"].get("total_llm_calls", 0) for run in runs),
        "golden_recall": f"{golden_hits}/10",
        "golden_recall_ratio": round(golden_hits / 10, 4),
        "out_of_scope_false_positives": f"{false_positives}/2",
        "out_of_scope_false_positive_ratio": round(false_positives / 2, 4),
        "short_circuit_rate": f"{short_circuits}/2",
        "short_circuit_ratio": round(short_circuits / 2, 4),
    }


def main() -> int:
    settings = get_settings()
    if not settings.deepseek_configured:
        print(
            "ERROR: DEEPSEEK_API_KEY is not set. Add it to your local .env file.",
            file=sys.stderr,
        )
        return 1

    catalog = Catalog.load(COURSES_PATH)
    course_tree = load_course_tree(TREE_PATH)
    if course_tree is None:
        print(
            "ERROR: course_tree.json is missing. "
            "Run 'python scripts/build_course_tree.py' first.",
            file=sys.stderr,
        )
        return 1

    print(f"Model: {settings.deepseek_model}")
    print(f"Catalog: {len(catalog.records)} courses")
    print("Running 12-query benchmark (query #1 twice per mode for cold/warm)...\n")

    mode_results = {}
    for mode in MODES:
        mode_results[mode] = run_mode(mode, catalog, course_tree)
        print()

    agreement_scores: List[float] = []
    for query_index in range(1, 11):
        left = next(
            run
            for run in mode_results["cached_context"]["runs"]
            if run["query_index"] == query_index and run["warm"]
        )
        right = next(
            run
            for run in mode_results["agentic_tree"]["runs"]
            if run["query_index"] == query_index and run["warm"]
        )
        agreement_scores.append(
            jaccard(left["recommended_ids"], right["recommended_ids"])
        )
    mean_agreement = statistics.mean(agreement_scores) if agreement_scores else 0.0

    print("| Metric | cached_context | agentic_tree |")
    print("|---|---|---|")
    metric_keys = [
        ("Cold latency (s)", "cold_latency_s"),
        ("Warm mean latency (s)", "warm_mean_latency_s"),
        ("Warm p95 latency (s)", "warm_p95_latency_s"),
        ("Warm cache hit ratio", "warm_cache_hit_ratio"),
        ("Mean prompt tokens / query", "mean_prompt_tokens"),
        ("Mean completion tokens / query", "mean_completion_tokens"),
        ("Est. cost / 1k warm queries ($)", "est_cost_per_1k_warm_queries_usd"),
        ("Golden recall", "golden_recall"),
        ("Out-of-scope false positives", "out_of_scope_false_positives"),
        ("Out-of-scope short-circuit rate", "short_circuit_rate"),
    ]
    for label, key in metric_keys:
        left = mode_results["cached_context"]["summary"][key]
        right = mode_results["agentic_tree"]["summary"][key]
        print(f"| {label} | {left} | {right} |")
    print(f"| Cross-option agreement (Jaccard) | {mean_agreement:.3f} | |")

    output = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": settings.deepseek_model,
        "catalog_size": len(catalog.records),
        "top_k": TOP_K,
        "queries": list(GOLDEN_QUERIES),
        "modes": mode_results,
        "cross_option_agreement": round(mean_agreement, 4),
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(f"\nRaw results written to {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
