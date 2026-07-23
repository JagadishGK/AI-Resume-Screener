"""
FILE 1: build_gazetteer.py  (v2 - fixed noise filtering + ESCO fetch)
----------------------------------------------------------------------
Reads 421 IT_Resumes JSONs -> extracts annotated skills ->
filters noise -> augments with ESCO -> outputs gazetteer.json

Run once before anything else:
    python build_gazetteer.py

Output: output/gazetteer.json
"""

import json
import os
import requests
from collections import Counter
from tqdm import tqdm

# ── PATHS ─────────────────────────────────────────────────────────────────────
DATA_DIR    = "data/it_resumes"
OUTPUT_DIR  = "output"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "gazetteer.json")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── NOISE WORDS ───────────────────────────────────────────────────────────────
NOISE_WORDS = {
    "science", "learning", "application", "applications", "level", "support",
    "customer", "client", "clients", "tools", "tool", "web", "server", "servers",
    "programming", "services", "service", "system", "systems", "software",
    "hardware", "network", "networks", "management", "data", "information",
    "technology", "technologies", "development", "developer", "engineer",
    "engineering", "analysis", "analytics", "business", "process", "processes",
    "solution", "solutions", "platform", "platforms", "environment", "design",
    "testing", "integration", "implementation", "architecture", "infrastructure",
    "security", "performance", "quality", "delivery", "deployment", "operations",
    "experience", "knowledge", "skills", "skill", "ability", "abilities",
    "understanding", "proficiency", "expertise", "concepts", "concept",
    "principles", "methodology", "methodologies", "framework", "frameworks",
    "language", "languages", "code", "coding", "scripting", "modeling",
    "monitoring", "reporting", "documentation", "configuration", "installation",
    "maintenance", "troubleshooting", "debugging", "review",
    "research", "training", "domain", "project", "projects", "team", "teams",
    "work", "working", "used", "using", "use", "basic", "advanced", "strong",
    "good", "excellent", "hands", "years", "year", "month", "months",
    "plus", "related", "based", "driven", "oriented", "focused",
    "industry", "enterprise", "global", "international", "real", "time",
    "end", "full", "stack", "cross", "scalable", "robust", "efficient",
    "production", "computer", "computers", "internet", "online", "digital",
    "technical", "functional", "operational", "strategic", "analytical",
    "communication", "leadership", "teamwork", "collaboration", "planning",
    "office", "standard", "standards", "best", "practices", "practice",
    "object", "oriented", "procedural",
    "a", "b", "c", "i", "it", "is", "in", "on", "at", "to", "of", "or",
    "and", "the", "for", "with", "as", "by", "an", "be", "no",
}

# ── GENERIC TOOLS (down-weighted to 0.3) ─────────────────────────────────────
GENERIC_TOOLS = {
    "ms office", "microsoft office", "excel", "microsoft excel",
    "powerpoint", "microsoft powerpoint", "word", "microsoft word",
    "google docs", "google sheets", "google slides", "outlook",
    "onenote", "ms word", "ms excel", "ms powerpoint", "ms access",
    "microsoft access", "microsoft outlook", "libreoffice",
    "spreadsheet", "spreadsheets", "presentation skills",
    "typing", "data entry", "copy paste", "filing",
}

# ── SOFT SKILLS (excluded) ────────────────────────────────────────────────────
SOFT_SKILLS = {
    "communication", "leadership", "teamwork", "problem solving",
    "critical thinking", "time management", "adaptability", "creativity",
    "interpersonal", "negotiation", "decision making", "multitasking",
    "attention to detail", "self motivated", "fast learner", "quick learner",
    "willingness to learn", "positive attitude", "work ethic", "integrity",
    "punctuality", "organizational", "conflict resolution", "empathy",
    "emotional intelligence", "stress management", "active listening",
}

MAX_SKILL_WORDS = 6

def is_valid_skill(skill: str) -> bool:
    s = skill.strip().lower()
    if len(s) < 2:
        return False
    words = s.split()
    if len(words) > MAX_SKILL_WORDS:
        return False
    if len(words) == 1 and s in NOISE_WORDS:
        return False
    if all(w in NOISE_WORDS for w in words):
        return False
    if s.replace(".", "").replace("+", "").isdigit():
        return False
    if words[0].isdigit():
        return False
    return True

def assign_weight(skill: str) -> float:
    s = skill.lower().strip()
    if s in SOFT_SKILLS:
        return 0.0
    if s in GENERIC_TOOLS:
        return 0.3
    return 1.0


# ── STEP 1: EXTRACT FROM DATASET ─────────────────────────────────────────────
print("\n[1/3] Reading IT_Resumes JSONs...")

json_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".json")]
print(f"      Found {len(json_files)} files")

skill_counter  = Counter()
total_raw      = 0
total_filtered = 0

for fname in tqdm(json_files, desc="      Parsing"):
    fpath = os.path.join(DATA_DIR, fname)
    try:
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        annotations = data.get("annotations", [])
        text        = data.get("text", "")
        for ann in annotations:
            if not isinstance(ann, list) or len(ann) < 3:
                continue
            label = ann[2]
            if not isinstance(label, str) or not label.startswith("SKILL:"):
                continue
            skill_name = label.replace("SKILL:", "").strip()
            if not skill_name:
                try:
                    start, end = int(ann[0]), int(ann[1])
                    skill_name = text[start:end].strip()
                except Exception:
                    continue
            total_raw += 1
            if skill_name and is_valid_skill(skill_name):
                skill_counter[skill_name.lower().strip()] += 1
                total_filtered += 1
    except Exception as e:
        print(f"      Warning: {fname}: {e}")

print(f"      Raw annotations     : {total_raw}")
print(f"      After noise filter  : {total_filtered}  (removed {total_raw - total_filtered})")
print(f"      Unique clean skills : {len(skill_counter)}")


# ── STEP 2: FETCH ESCO ────────────────────────────────────────────────────────
print("\n[2/3] Fetching ESCO skill taxonomy...")

esco_skills = set()
try:
    offset = 0
    limit  = 100
    consecutive_empty = 0

    with tqdm(desc="      ESCO terms", unit=" skills") as pbar:
        while len(esco_skills) < 3000:
            url = (
                "https://ec.europa.eu/esco/api/search"
                f"?language=en&type=skill&full=false&limit={limit}&offset={offset}"
            )
            resp = requests.get(url, timeout=20)
            if resp.status_code != 200:
                break
            results = resp.json().get("_embedded", {}).get("results", [])
            if not results:
                consecutive_empty += 1
                if consecutive_empty >= 3:
                    break
                offset += limit
                continue
            consecutive_empty = 0
            before = len(esco_skills)
            for item in results:
                for key in ["title", "preferredLabel"]:
                    val = item.get(key, "")
                    if isinstance(val, dict):
                        val = val.get("en", "")
                    val = val.strip().lower()
                    if val and is_valid_skill(val):
                        esco_skills.add(val)
            pbar.update(len(esco_skills) - before)
            offset += limit
            if len(results) < limit:
                break

    print(f"      Fetched {len(esco_skills)} ESCO skill terms")

except requests.exceptions.ConnectionError:
    print("      No internet — skipping ESCO")
except Exception as e:
    print(f"      ESCO error: {e}")


# ── STEP 3: MERGE AND SAVE ────────────────────────────────────────────────────
print("\n[3/3] Building Gazetteer...")

gazetteer = {}

for skill, freq in skill_counter.items():
    weight = assign_weight(skill)
    if weight == 0.0:
        continue
    gazetteer[skill] = {
        "source":     "dataset",
        "frequency":  freq,
        "weight":     weight,
        "confidence": round(min(1.0, 0.5 + (freq / 200)), 3)
    }

for skill in esco_skills:
    if skill in gazetteer:
        gazetteer[skill]["source"] = "dataset+esco"
        continue
    weight = assign_weight(skill)
    if weight == 0.0:
        continue
    gazetteer[skill] = {
        "source":     "esco",
        "frequency":  0,
        "weight":     weight,
        "confidence": 0.5
    }

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(gazetteer, f, indent=2, ensure_ascii=False)

# ── SUMMARY ───────────────────────────────────────────────────────────────────
dataset_count = sum(1 for v in gazetteer.values() if "dataset" in v["source"])
esco_only     = sum(1 for v in gazetteer.values() if v["source"] == "esco")
both          = sum(1 for v in gazetteer.values() if v["source"] == "dataset+esco")
high_weight   = sum(1 for v in gazetteer.values() if v["weight"] == 1.0)
generic       = sum(1 for v in gazetteer.values() if v["weight"] == 0.3)

print(f"\n{'='*52}")
print(f"  GAZETTEER BUILT SUCCESSFULLY")
print(f"{'='*52}")
print(f"  Total skills           : {len(gazetteer)}")
print(f"  From dataset           : {dataset_count}")
print(f"  From ESCO only         : {esco_only}")
print(f"  In both sources        : {both}")
print(f"  High-weight IT skills  : {high_weight}")
print(f"  Generic tools (0.3)    : {generic}")
print(f"  Saved to               : {OUTPUT_FILE}")
print(f"{'='*52}\n")

print("  Top 20 skills by frequency (clean):")
top20 = sorted(
    [(k, v) for k, v in gazetteer.items() if "dataset" in v["source"]],
    key=lambda x: x[1]["frequency"],
    reverse=True
)[:20]
for skill, meta in top20:
    print(f"    {skill:<35} freq={meta['frequency']:<5} weight={meta['weight']}")
print()