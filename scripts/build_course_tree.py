#!/usr/bin/env python3
"""Build and validate ``course_tree.json`` for the agentic tree pipeline.

By default, builds deterministically and offline (no API key needed) using
curated high-signal summaries, clean tags, and branch assignments with a
keyword-scoring fallback for any newly added course.  Pass ``--use-llm`` to
generate summaries, tags, and branch assignments via DeepSeek instead.

Usage:
    python scripts/build_course_tree.py            # deterministic build + validate
    python scripts/build_course_tree.py --use-llm  # DeepSeek-assisted build + validate
    python scripts/build_course_tree.py --check    # validate existing course_tree.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.catalog import Catalog, render_compact_tree  # noqa: E402
from backend.config import COURSES_PATH, TREE_PATH  # noqa: E402
from backend.llm_client import call_structured, get_default_llm  # noqa: E402

MAX_TREE_CHARS = 14000
MAX_SUMMARY_WORDS = 20
MIN_TAGS = 3
MAX_TAGS = 4
MAX_OCCURRENCES = 2

BRANCHES: List[Dict[str, Any]] = [
    {
        "branch_id": "bim_digital_twins",
        "name": "BIM, Digital Twins & Digital Construction",
        "description": "BIM, digital twins, 3D scanning, material banks, blockchain.",
        "keywords": [
            "bim",
            "digital twin",
            "digital twins",
            "3d",
            "scanning",
            "photogrammetry",
            "digital tools",
            "material bank",
            "blockchain",
            "digital technology",
            "digital technologies",
            "reconstruction",
        ],
    },
    {
        "branch_id": "energy_hvac_solar",
        "name": "Energy Systems, Solar, HVAC & District Energy",
        "description": "Solar PV/thermal, HVAC, cooling, district energy, lighting.",
        "keywords": [
            "solar",
            "photovoltaic",
            "hvac",
            "cooling",
            "district energy",
            "lighting",
            "photonics",
            "energy simulation",
            "energy systems",
            "air quality simulation",
            "energy use",
        ],
    },
    {
        "branch_id": "smart_buildings_iot_ai",
        "name": "Smart Buildings, IoT, Sensors, AI & Big Data",
        "description": "IoT, sensors, cognitive buildings, ML, big data, monitoring, robotics.",
        "keywords": [
            "iot",
            "sensor",
            "sensors",
            "actuator",
            "cognitive",
            "affective computing",
            "machine learning",
            "big data",
            "real-time monitoring",
            "robotics",
            "drones",
            "smart cities",
            "construction 5.0",
            "smart systems",
        ],
    },
    {
        "branch_id": "circular_lca_decarbonisation",
        "name": "Circular Economy, LCA, Carbon Footprint & Climate Adaptation",
        "description": "Carbon footprint, LCA, circular construction, zero waste, climate adaptation.",
        "keywords": [
            "circular",
            "lca",
            "life cycle",
            "carbon footprint",
            "decarbonisation",
            "decarbonization",
            "zero waste",
            "recycl",
            "reuse",
            "climate change",
            "climate adaptation",
            "green deal",
        ],
    },
    {
        "branch_id": "sustainable_structural_materials",
        "name": "Low-Carbon Concrete, Composites, Waste Materials & Testing",
        "description": "Low-carbon concrete, composites, waste materials, timber, NDT, geotechnical.",
        "keywords": [
            "concrete",
            "composite",
            "composites",
            "waste",
            "material",
            "materials",
            "steel",
            "wood",
            "timber",
            "ultrasonic",
            "non-destructive",
            "ndt",
            "geotechnical",
            "soil",
            "mechanics",
            "structural",
        ],
    },
    {
        "branch_id": "envelope_renovation_iaq",
        "name": "Building Envelopes, Renovation, Thermal Comfort & IAQ",
        "description": "Envelopes, insulation, renovation, thermal comfort, indoor air quality.",
        "keywords": [
            "envelope",
            "insulation",
            "thermal performance",
            "thermal comfort",
            "indoor air quality",
            "iaq",
            "renovation",
            "hygrothermal",
            "moisture",
            "condition assessment",
            "technical condition",
            "air tightness",
        ],
    },
    {
        "branch_id": "economics_policy_management",
        "name": "Construction Economics, Project Management, Policy & Finance",
        "description": "AEC economics, cost planning, project management, policy, finance.",
        "keywords": [
            "economics",
            "economic",
            "cost",
            "investment",
            "finance",
            "financial",
            "policy",
            "policies",
            "project management",
            "management",
            "citizenship",
            "inequalities",
            "urban transformation",
            "affordable housing",
        ],
    },
]

BRANCH_ORDER = [branch["branch_id"] for branch in BRANCHES]

# Curated assignments by stable course_id prefix (49/49 coverage).
# Each course may appear in one or two branches (multi-tagging).
CURATED_ASSIGNMENTS: Sequence[tuple[str, Sequence[str]]] = (
    ("! Nr. 1_A.Zajacs_WP3_MS9", ("energy_hvac_solar",)),
    ("! Nr. 15_J.SIpkovs_WP3_MS8", ("smart_buildings_iot_ai",)),
    ("! Nr. 2_A.Prozuments_WP3_MS6", ("energy_hvac_solar",)),
    ("! Nr. 4_A.Borodinecs_WP4_MS13", ("envelope_renovation_iaq",)),
    ("! Nr. 6_A.Zajacs_WP5_MS16", ("energy_hvac_solar",)),
    ("!Nr.13_A.Borodinecs_WP5_MS16", ("envelope_renovation_iaq",)),
    ("MS10_N10", ("sustainable_structural_materials",)),
    ("MS10_N11", ("sustainable_structural_materials", "circular_lca_decarbonisation")),
    ("MS10_N12", ("sustainable_structural_materials",)),
    ("MS10_N13", ("circular_lca_decarbonisation",)),
    ("MS10_N14", ("sustainable_structural_materials",)),
    ("MS10_N17", ("sustainable_structural_materials",)),
    ("MS10_N18", ("sustainable_structural_materials",)),
    ("MS10_N7", ("smart_buildings_iot_ai",)),
    ("MS16_N15", ("circular_lca_decarbonisation", "sustainable_structural_materials")),
    ("MS16_N5", ("circular_lca_decarbonisation",)),
    ("MS16_N9", ("sustainable_structural_materials",)),
    ("MS6_N1", ("smart_buildings_iot_ai",)),
    ("MS6_N6", ("smart_buildings_iot_ai",)),
    ("MS6_N8", ("smart_buildings_iot_ai",)),
    ("MS7_N2", ("bim_digital_twins",)),
    ("MS8_N4", ("bim_digital_twins", "smart_buildings_iot_ai")),
    ("MS9_N16", ("smart_buildings_iot_ai",)),
    ("MS9_N3", ("smart_buildings_iot_ai",)),
    ("Nr. 1_MS8_Roode Liias imp", ("bim_digital_twins",)),
    ("Nr. 10_MS13", ("energy_hvac_solar",)),
    ("Nr. 11_Jesinska", ("economics_policy_management",)),
    ("Nr. 11_MS10-", ("sustainable_structural_materials",)),
    ("Nr. 12_L.Vitola", ("envelope_renovation_iaq", "bim_digital_twins")),
    ("Nr. 12_MS10-Digital tools", ("bim_digital_twins",)),
    ("Nr. 13_MS12_Ratassepp", ("sustainable_structural_materials",)),
    ("Nr. 14_A.Kundzina_WP5_MS15", ("economics_policy_management",)),
    ("Nr. 14_MS13- K-AKertsmik-1", ("circular_lca_decarbonisation",)),
    ("Nr. 15_MS13- KAKertsmik-2", ("circular_lca_decarbonisation",)),
    ("Nr. 16_MS13-LCA", ("circular_lca_decarbonisation",)),
    ("Nr. 17_MS11", ("energy_hvac_solar",)),
    ("Nr. 2_MS8_Practical digital twins", ("bim_digital_twins",)),
    ("Nr. 3_A.Prozuments_WP4_MS10", ("envelope_renovation_iaq", "energy_hvac_solar")),
    ("Nr. 3_MS15- Virgo Sulakatko", ("economics_policy_management",)),
    ("Nr. 4_A.Prozuments_WP4_MS13", ("envelope_renovation_iaq",)),
    ("Nr. 4_MS6-Advanced", ("bim_digital_twins", "circular_lca_decarbonisation")),
    ("Nr. 5_J.Pomerancevs_WP4_MS10", ("energy_hvac_solar",)),
    ("Nr. 5_MS15-IL-ES", ("economics_policy_management",)),
    ("Nr. 6_MS17_Advanced", ("bim_digital_twins",)),
    ("Nr. 7_MS6-Pikas BIM", ("bim_digital_twins",)),
    ("Nr. 8_IA_JZ_LJ_WP5_MS15", ("economics_policy_management",)),
    ("Nr. 8_MS13-Efficient HVAC", ("energy_hvac_solar",)),
    ("Nr. 9_MS6-_ML_EPJB", ("smart_buildings_iot_ai",)),
    ("Nr. 9_P.Anderberg_WP5_MS14", ("economics_policy_management",)),
)

# High-signal factual summaries & clean tags grounded in each course's description.
CURATED_METADATA: Dict[str, Tuple[str, List[str]]] = {
    "! Nr. 1_A.Zajacs_WP3_MS9": (
        "Building energy dynamics and IAQ modeling using IDA-ICE, OpenStudio, and BIM.",
        ["energy simulation", "ida-ice", "openstudio"],
    ),
    "! Nr. 15_J.SIpkovs_WP3_MS8": (
        "IoT sensors, actuators, HVAC automation, and edge analytics for smart housing.",
        ["iot sensors", "actuators", "home automation"],
    ),
    "! Nr. 2_A.Prozuments_WP3_MS6": (
        "Photovoltaic and solar thermal system design, sizing, and simulation.",
        ["solar energy", "photovoltaic", "solar thermal"],
    ),
    "! Nr. 4_A.Borodinecs_WP4_MS13": (
        "Heat-moisture transfer, thermal bridges, hygrothermal analysis in insulated envelopes.",
        ["building envelope", "thermal bridges", "hygrothermal"],
    ),
    "! Nr. 6_A.Zajacs_WP5_MS16": (
        "District thermal and electrical networks, demand profiles, and energy markets.",
        ["district energy", "smart grid", "energy markets"],
    ),
    "!Nr.13_A.Borodinecs_WP5_MS16": (
        "Residential renovation: thermal analysis, insulation, HVAC, renewables, BIM.",
        ["building renovation", "multi-apartment", "hvac retrofit"],
    ),
    "MS10_N10": (
        "Fiber-reinforced, polymeric, recycled composites, testing, and additive manufacturing.",
        ["composite materials", "fiber-reinforced", "additive manufacturing"],
    ),
    "MS10_N11": (
        "Waste-based green materials, eco-concrete, geopolymers, insulation, CO2 reduction.",
        ["waste materials", "geopolymers", "eco-concrete"],
    ),
    "MS10_N12": (
        "Nonlinear deformation, cracking, creep, shrinkage, and FEA of low-carbon concrete.",
        ["low-carbon concrete", "nonlinear mechanics", "finite element"],
    ),
    "MS10_N13": (
        "Zero-waste structural design, modularity, cradle-to-cradle reuse, disassembly.",
        ["zero waste", "design for disassembly", "material reuse"],
    ),
    "MS10_N14": (
        "Low-carbon concrete materials: geopolymers, alkali-activated binders, carbon capture.",
        ["low-carbon concrete", "alkali-activated", "geopolymer concrete"],
    ),
    "MS10_N17": (
        "Composite structure calculations, rigid/flexible layer connections, low-CO2 design.",
        ["composite structures", "layer connections", "steel-concrete"],
    ),
    "MS10_N18": (
        "Sustainable timber, steel, concrete, and composites via LCA and circularity.",
        ["timber structures", "steel and wood", "lca"],
    ),
    "MS10_N7": (
        "Green buildings with IoT, cloud computing, BREEAM/LEED, and automation.",
        ["green buildings", "cloud computing", "breeam leed"],
    ),
    "MS16_N15": (
        "Circular economy in structural design: LCA, reuse, strengthening recycled structures.",
        ["circular economy", "structural design", "recycled structures"],
    ),
    "MS16_N5": (
        "Climate-resilient affordable housing: natural materials, renewables, rainwater harvesting.",
        ["climate adaptation", "affordable housing", "rainwater harvesting"],
    ),
    "MS16_N9": (
        "Geotechnical soil lab testing: shear strength, compressibility, bearing capacity.",
        ["geotechnical", "soil testing", "foundations"],
    ),
    "MS6_N1": (
        "Cognitive buildings: occupant wellness, adaptive AI, digital twins, cybersecurity.",
        ["cognitive buildings", "occupant wellness", "cybersecurity"],
    ),
    "MS6_N6": (
        "Smart cities, Society 5.0, Construction 5.0, urban smart systems.",
        ["smart cities", "society 5.0", "construction 5.0"],
    ),
    "MS6_N8": (
        "Big data analytics and predictive modeling for healthy, sustainable housing.",
        ["big data", "predictive modeling", "housing analytics"],
    ),
    "MS7_N2": (
        "Blockchain, smart contracts, tokenization, BIM assets, supply-chain transparency.",
        ["blockchain", "smart contracts", "tokenization"],
    ),
    "MS8_N4": (
        "Digital twins and affective computing with emotional AI for responsive spaces.",
        ["digital twins", "affective computing", "emotional ai"],
    ),
    "MS9_N16": (
        "Real-time structural health monitoring (SHM), sensors, AI anomaly detection.",
        ["structural monitoring", "shm", "predictive maintenance"],
    ),
    "MS9_N3": (
        "Construction robotics, drones, aerial surveying, and site inspection automation.",
        ["construction robotics", "drones", "site automation"],
    ),
    "Nr. 1_MS8_Roode Liias imp": (
        "Real estate management principles, maintenance strategies, and digital twin simulation.",
        ["real estate", "digital twins", "asset management"],
    ),
    "Nr. 10_MS13": (
        "Data-driven building energy monitoring, consumption analysis, and energy-saving consultancy.",
        ["energy monitoring", "energy balance", "energy consultancy"],
    ),
    "Nr. 11_Jesinska": (
        "Energy citizenship, socio-technical transitions, energy poverty, justice, and energy communities.",
        ["energy citizenship", "energy poverty", "energy communities"],
    ),
    "Nr. 11_MS10-": (
        "Developing, producing, and lab-testing recycled building materials with computational tools.",
        ["building materials", "recycled materials", "material testing"],
    ),
    "Nr. 12_L.Vitola": (
        "Residential condition assessment, lifespan forecasting, NDT, 3D scanning, BIM, and sensors.",
        ["condition assessment", "3d scanning", "photogrammetry"],
    ),
    "Nr. 12_MS10-Digital tools": (
        "Digital auditing tools and 9R circularity for buildings as material banks and urban mining.",
        ["material bank", "urban mining", "pre-demolition audit"],
    ),
    "Nr. 13_MS12_Ratassepp": (
        "Ultrasonic non-destructive testing (UT) of building materials, defects, and ETICS.",
        ["ultrasonic testing", "ndt", "defect detection"],
    ),
    "Nr. 14_A.Kundzina_WP5_MS15": (
        "EU Green Deal financing, investment tools, and decision-making for housing decarbonisation.",
        ["decarbonisation finance", "eu green deal", "housing investment"],
    ),
    "Nr. 14_MS13- K-AKertsmik-1": (
        "Building carbon footprint theory, lifecycle emissions, regulations, EPDs, and renovation.",
        ["carbon footprint", "lifecycle emissions", "epd"],
    ),
    "Nr. 15_MS13- KAKertsmik-2": (
        "Building carbon footprint calculation workflows, software tools, and structured reporting.",
        ["carbon reporting", "carbon calculation", "building lifecycle"],
    ),
    "Nr. 16_MS13-LCA": (
        "Product environmental life cycle assessment (LCA), ISO 14040/14044, and OpenLCA modeling.",
        ["lca", "iso 14040", "openlca"],
    ),
    "Nr. 17_MS11": (
        "Photonics, energy-efficient LED lighting, solar conversion, and optical sensors.",
        ["photonics", "led lighting", "optical sensors"],
    ),
    "Nr. 2_MS8_Practical digital twins": (
        "Practical digital twins, level of information need, CCI classification, and BIM workflows.",
        ["digital twins", "smart housing", "bim workflows"],
    ),
    "Nr. 3_A.Prozuments_WP4_MS10": (
        "Indoor air quality (IAQ) and thermal comfort metrics, standards, and simulation.",
        ["indoor air quality", "thermal comfort", "iaq monitoring"],
    ),
    "Nr. 3_MS15- Virgo Sulakatko": (
        "AEC construction economics, macroeconomics, supply-demand, decarbonisation, and circularity.",
        ["construction economics", "macroeconomics", "circular economy"],
    ),
    "Nr. 4_A.Prozuments_WP4_MS13": (
        "Thermal performance, heat transfer, insulation materials, and hygrothermal envelope design.",
        ["building insulation", "building envelope", "delphin"],
    ),
    "Nr. 4_MS6-Advanced": (
        "Post-disaster circular housing reconstruction using BIM, digital twins, GIS, AI, IoT, blockchain.",
        ["post-disaster", "circular reconstruction", "gis"],
    ),
    "Nr. 5_J.Pomerancevs_WP4_MS10": (
        "Non-refrigerant cooling: passive, evaporative, desiccant, radiant cooling, and simulation.",
        ["non-refrigerant cooling", "evaporative cooling", "passive cooling"],
    ),
    "Nr. 5_MS15-IL-ES": (
        "Sustainable construction technology, cost planning, scheduling, modular methods, waste reduction.",
        ["cost planning", "sustainable construction", "waste reduction"],
    ),
    "Nr. 6_MS17_Advanced": (
        "Advanced digital tech in project management: LLMs, blockchain, cloud, IoT, quantum computing.",
        ["project management", "llms", "quantum computing"],
    ),
    "Nr. 7_MS6-Pikas BIM": (
        "BIM for construction management: clash detection, 4D/5D planning, quantity estimation.",
        ["bim", "construction management", "4d 5d planning"],
    ),
    "Nr. 8_IA_JZ_LJ_WP5_MS15": (
        "Economics, housing policies, incentives, energy communities, renewables, and circularity.",
        ["housing policy", "decarbonisation economics", "energy communities"],
    ),
    "Nr. 8_MS13-Efficient HVAC": (
        "HVAC systems, building automation (BMS), control algorithms, and energy-efficient control.",
        ["hvac control", "bms", "building automation"],
    ),
    "Nr. 9_MS6-_ML_EPJB": (
        "Practical machine learning, regression, classification, time series, and building energy control.",
        ["machine learning", "time series", "neural networks"],
    ),
    "Nr. 9_P.Anderberg_WP5_MS14": (
        "Sustainable urban transformation, EU Green Deal directives, standards, and climate resilience.",
        ["urban transformation", "eu green deal", "climate resilience"],
    ),
}

STOPWORD_TAGS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "into",
    "their",
    "this",
    "that",
    "using",
    "based",
    "in",
    "of",
    "to",
    "on",
    "by",
    "a",
    "an",
}

TRAILING_STOPWORDS = {"and", "in", "of", "for", "to", "with", "on", "or", "by", "the"}

BOILERPLATE_PREFIX_RE = re.compile(
    r"^(?:this\s+(?:digital\s+|e-)?course\s+"
    r"(?:is\s+designed\s+to\s+(?:provide|equip)|provides|offers|covers|"
    r"explores|introduces|delves\s+into|encompasses|teaches)\s+|"
    r"the\s+(?:e-?course|study\s+course|course|aim\s+of\s+this\s+digital\s+course)\s+"
    r"(?:is\s+to|serves\s+as|provides|introduces|focuses\s+on)\s+)",
    re.IGNORECASE,
)


class _LLMCourseEntry(BaseModel):
    ref: str
    branches: List[str] = Field(..., min_length=1, max_length=2)
    summary: str = Field(..., min_length=5)
    tags: List[str] = Field(..., min_length=3, max_length=6)


class _LLMTreeClassification(BaseModel):
    courses: List[_LLMCourseEntry]


def _normalise(text: str) -> str:
    return " ".join((text or "").lower().split())


def _fallback_summary(description: str, max_words: int = MAX_SUMMARY_WORDS) -> str:
    text = " ".join((description or "").split())
    if not text:
        return "No description provided."
    sentences = re.split(r"(?<=[.!?])\s+", text)
    picked = sentences[1].strip() if len(sentences) > 1 and BOILERPLATE_PREFIX_RE.match(sentences[0]) else sentences[0].strip()
    picked = BOILERPLATE_PREFIX_RE.sub("", picked).strip()
    if picked:
        picked = picked[0].upper() + picked[1:]
    words = picked.split()
    if len(words) > max_words:
        words = words[:max_words]
    result = " ".join(words).rstrip(",;:")
    if result and result[-1] not in ".!?":
        result += "."
    return result or "Course description unavailable."


def _clean_tag(raw: str) -> str:
    tag = _normalise(re.sub(r"\([^)]*\)", "", raw))
    tag = re.sub(r"^[^a-z0-9]+|[^a-z0-9+.\- ]+$", "", tag).strip()
    words = tag.split()[:3]
    while words and words[-1] in TRAILING_STOPWORDS:
        words.pop()
    while words and words[0] in TRAILING_STOPWORDS:
        words.pop(0)
    while words and len(" ".join(words)) > 24:
        words.pop()
    return " ".join(words).strip()


def _fallback_tags(record, branch_id: str) -> List[str]:
    candidates: List[str] = []
    for topic in record.topics_covered:
        cleaned = _clean_tag(topic)
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)
        if len(candidates) >= MAX_TAGS:
            break

    if len(candidates) < MIN_TAGS:
        for token in re.findall(r"[a-z0-9]+", record.course_title.lower()):
            if token in STOPWORD_TAGS or len(token) < 3:
                continue
            if token not in candidates:
                candidates.append(token)
            if len(candidates) >= MIN_TAGS:
                break

    if len(candidates) < MIN_TAGS:
        branch = next(b for b in BRANCHES if b["branch_id"] == branch_id)
        for keyword in branch["keywords"]:
            cleaned = _clean_tag(keyword)
            if cleaned and cleaned not in candidates:
                candidates.append(cleaned)
            if len(candidates) >= MIN_TAGS:
                break

    return candidates[:MAX_TAGS]


def _keyword_fallback(record) -> List[str]:
    corpus = _normalise(
        " ".join([record.course_title, record.description, " ".join(record.topics_covered)])
    )
    scores: List[tuple[float, str]] = []
    for branch in BRANCHES:
        score = sum(1.0 for keyword in branch["keywords"] if keyword in corpus)
        scores.append((score, branch["branch_id"]))
    scores.sort(reverse=True)
    if scores and scores[0][0] > 0:
        return [scores[0][1]]
    return ["economics_policy_management"]


def _curated_meta_for(record) -> Optional[Tuple[str, List[str]]]:
    for prefix, meta in CURATED_METADATA.items():
        if record.course_id.startswith(prefix):
            return meta
    return None


def assign_branches(catalog: Catalog) -> Dict[str, List[str]]:
    """Return ``course_id -> [branch_id, ...]`` for all catalog courses."""

    assignments: Dict[str, List[str]] = {}
    for record in catalog.records:
        matched: Optional[List[str]] = None
        for prefix, branch_ids in CURATED_ASSIGNMENTS:
            if record.course_id.startswith(prefix):
                matched = list(branch_ids)
                break
        assignments[record.course_id] = matched or _keyword_fallback(record)
    return assignments


def _classify_with_llm(catalog: Catalog) -> Dict[str, _LLMCourseEntry]:
    llm = get_default_llm()
    branch_desc = "\n".join(
        f"- {b['branch_id']}: {b['name']} ({b['description']})" for b in BRANCHES
    )
    system_prompt = (
        "You classify Baltic construction courses into a 7-branch taxonomy tree.\n"
        "Branches:\n"
        f"{branch_desc}\n\n"
        "For EVERY course ref C01..C49, assign 1 or 2 branch_ids, write a factual "
        "summary <= 18 words (no 'This course covers' boilerplate), and 3-4 clean "
        "lowercase keyword tags.\n"
        'Return valid JSON: {"courses": [{"ref": "C01", "branches": ["..."], '
        '"summary": "...", "tags": ["...", "...", "..."]}]}'
    )
    user_prompt = catalog.canonical_catalog_text()
    parsed, _ = call_structured(
        llm=llm,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema=_LLMTreeClassification,
        temperature=0.1,
        max_tokens=4000,
    )
    return {entry.ref.strip().upper(): entry for entry in parsed.courses}


def build_tree(catalog: Catalog, use_llm: bool = False) -> Dict[str, Any]:
    llm_entries = _classify_with_llm(catalog) if use_llm else {}
    assignments = assign_branches(catalog)
    by_branch: Dict[str, List[Dict[str, Any]]] = {
        branch_id: [] for branch_id in BRANCH_ORDER
    }

    for record in catalog.records:
        llm_entry = llm_entries.get(record.ref)
        if llm_entry is not None:
            branch_ids = [b for b in llm_entry.branches if b in by_branch][:MAX_OCCURRENCES]
            if not branch_ids:
                branch_ids = assignments.get(record.course_id) or _keyword_fallback(record)
            summary = " ".join(llm_entry.summary.split()[:MAX_SUMMARY_WORDS])
            tags = [t for t in (_clean_tag(x) for x in llm_entry.tags) if t][:MAX_TAGS]
        else:
            branch_ids = assignments.get(record.course_id) or _keyword_fallback(record)
            curated = _curated_meta_for(record)
            if curated is not None:
                summary, tags = curated[0], list(curated[1])
            else:
                summary = _fallback_summary(record.description)
                tags = _fallback_tags(record, branch_ids[0])

        for branch_id in branch_ids:
            if branch_id not in by_branch:
                continue
            if len(tags) < MIN_TAGS:
                tags = _fallback_tags(record, branch_id)
            by_branch[branch_id].append(
                {
                    "ref": record.ref,
                    "course_id": record.course_id,
                    "title": record.course_title,
                    "university_short": record.university_short,
                    "summary": summary,
                    "tags": tags,
                }
            )

    branches = []
    for branch in BRANCHES:
        leafs = sorted(by_branch[branch["branch_id"]], key=lambda item: item["ref"])
        branches.append(
            {
                "branch_id": branch["branch_id"],
                "name": branch["name"],
                "description": branch["description"],
                "courses": leafs,
            }
        )

    return {
        "version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_unique_courses": len(catalog.records),
        "branches": branches,
    }


def validate_tree(catalog: Catalog, tree: Dict[str, Any]) -> List[str]:
    """Return a list of validation errors (empty means valid)."""

    errors: List[str] = []
    branches = tree.get("branches")
    if not isinstance(branches, list):
        return ["tree.branches is missing or not a list"]

    branch_ids = [branch.get("branch_id") for branch in branches]
    unknown_branches = [b for b in branch_ids if b not in BRANCH_ORDER]
    if unknown_branches:
        errors.append(f"unknown branch ids: {unknown_branches}")
    if branch_ids != BRANCH_ORDER:
        errors.append(
            f"branches are not in the fixed order: expected {BRANCH_ORDER}, got {branch_ids}"
        )

    occurrences: Dict[str, int] = {}
    seen_ids = set()
    expected_ids = {record.course_id for record in catalog.records}

    for branch in branches:
        for leaf in branch.get("courses", []):
            course_id = leaf.get("course_id")
            ref = leaf.get("ref")
            if course_id not in expected_ids:
                errors.append(f"unknown course_id in tree: {course_id!r}")
                continue
            seen_ids.add(course_id)
            occurrences[course_id] = occurrences.get(course_id, 0) + 1

            record = next(r for r in catalog.records if r.course_id == course_id)
            if ref != record.ref:
                errors.append(
                    f"ref mismatch for {course_id!r}: {ref!r} != {record.ref!r}"
                )
            if leaf.get("title") != record.course_title:
                errors.append(f"title mismatch for {course_id!r}")
            if leaf.get("university_short") != record.university_short:
                errors.append(f"university mismatch for {course_id!r}")

            summary = (leaf.get("summary") or "").strip()
            if not summary:
                errors.append(f"empty summary for {course_id!r}")
            elif len(summary.split()) > 25:
                errors.append(f"summary too long for {course_id!r}")

            tags = [tag for tag in (leaf.get("tags") or []) if str(tag).strip()]
            if len(tags) < MIN_TAGS:
                errors.append(f"fewer than {MIN_TAGS} tags for {course_id!r}")

    missing = expected_ids - seen_ids
    if missing:
        errors.append(f"courses missing from tree ({len(missing)}): {sorted(missing)}")
    extra = seen_ids - expected_ids
    if extra:
        errors.append(f"extra courses in tree ({len(extra)}): {sorted(extra)}")

    too_frequent = {cid: count for cid, count in occurrences.items() if count > MAX_OCCURRENCES}
    if too_frequent:
        errors.append(f"courses appearing more than {MAX_OCCURRENCES} times: {too_frequent}")

    size = len(render_compact_tree(tree))
    if size > MAX_TREE_CHARS:
        errors.append(
            f"compact tree too large: {size} chars (limit {MAX_TREE_CHARS})"
        )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate the existing course_tree.json without rewriting it",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="classify and summarise courses using DeepSeek (requires DEEPSEEK_API_KEY)",
    )
    args = parser.parse_args()

    catalog = Catalog.load(COURSES_PATH)

    if args.check:
        if not os.path.exists(TREE_PATH):
            print(f"ERROR: {TREE_PATH} does not exist.", file=sys.stderr)
            return 1
        with open(TREE_PATH, "r", encoding="utf-8") as handle:
            tree = json.load(handle)
    else:
        tree = build_tree(catalog, use_llm=args.use_llm)

    errors = validate_tree(catalog, tree)
    if errors:
        print("course_tree.json validation FAILED:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    if not args.check:
        with open(TREE_PATH, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(tree, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    size = len(render_compact_tree(tree))
    print(
        f"OK: {tree['total_unique_courses']} courses across "
        f"{len(tree['branches'])} branches; compact tree {size} chars."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
