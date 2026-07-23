"""
FILE 2: validate_pipeline.py
-----------------------------
Evaluates the Gazetteer + spaCy NER pipeline on the held-out
20% of IT_Resumes dataset (last 84 files).

Computes per-layer and combined precision, recall, F1.
Results are printed and saved to output/evaluation_report.txt

Run after build_gazetteer.py:
    python validate_pipeline.py

Output: output/evaluation_report.txt
"""

import json
import os
import spacy
from tqdm import tqdm

# ── PATHS ─────────────────────────────────────────────────────────────────────
DATA_DIR       = "data/it_resumes"
GAZETTEER_FILE = "output/gazetteer.json"
OUTPUT_DIR     = "output"
REPORT_FILE    = os.path.join(OUTPUT_DIR, "evaluation_report.txt")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── LOAD GAZETTEER ────────────────────────────────────────────────────────────
print("\n[1/4] Loading Gazetteer...")
with open(GAZETTEER_FILE, "r", encoding="utf-8") as f:
    gazetteer = json.load(f)

gazetteer_terms = set(gazetteer.keys())
print(f"      Loaded {len(gazetteer_terms)} skill terms")

# ── LOAD spaCy ────────────────────────────────────────────────────────────────
print("\n[2/4] Loading spaCy model...")
try:
    nlp = spacy.load("en_core_web_sm")
    print("      Loaded en_core_web_sm")
except OSError:
    print("      en_core_web_sm not found. Run: python -m spacy download en_core_web_sm")
    exit(1)

# ── HELD-OUT SPLIT ────────────────────────────────────────────────────────────
print("\n[3/4] Running evaluation on held-out 20%...")

all_files  = sorted([f for f in os.listdir(DATA_DIR) if f.endswith(".json")])
split_idx  = int(len(all_files) * 0.8)   # 80% train, 20% test
test_files = all_files[split_idx:]        # last 84 files
train_files = all_files[:split_idx]

print(f"      Total files  : {len(all_files)}")
print(f"      Train split  : {len(train_files)} files (used to build Gazetteer)")
print(f"      Test split   : {len(test_files)} files (held-out evaluation)")

# ── NOISE FILTER (same as build_gazetteer.py) ─────────────────────────────────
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

def is_valid_skill(skill: str) -> bool:
    s = skill.strip().lower()
    if len(s) < 2:
        return False
    words = s.split()
    if len(words) > 6:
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

# ── EXTRACTION FUNCTIONS ──────────────────────────────────────────────────────

def extract_gazetteer(text: str) -> set:
    """Layer 1: exact + substring match against Gazetteer"""
    found = set()
    text_lower = text.lower()
    for term in gazetteer_terms:
        # match whole-word only (avoid partial matches)
        import re
        pattern = r'\b' + re.escape(term) + r'\b'
        if re.search(pattern, text_lower):
            found.add(term)
    return found

def extract_spacy(text: str) -> set:
    """Layer 2: spaCy NER — extract ORG, PRODUCT entities as candidate skills"""
    found = set()
    doc = nlp(text[:10000])  # limit to avoid memory issues on long resumes
    for ent in doc.ents:
        if ent.label_ in ("ORG", "PRODUCT", "GPE", "WORK_OF_ART"):
            candidate = ent.text.strip().lower()
            if is_valid_skill(candidate) and candidate not in NOISE_WORDS:
                found.add(candidate)
    return found

def extract_combined(text: str) -> set:
    """Combined Layer 1 + Layer 2"""
    return extract_gazetteer(text) | extract_spacy(text)

# ── METRICS ───────────────────────────────────────────────────────────────────

def compute_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    return round(precision, 4), round(recall, 4), round(f1, 4)

# ── RUN EVALUATION ────────────────────────────────────────────────────────────

results = {
    "gazetteer": {"tp": 0, "fp": 0, "fn": 0},
    "spacy":     {"tp": 0, "fp": 0, "fn": 0},
    "combined":  {"tp": 0, "fp": 0, "fn": 0},
}

per_file_scores = []
files_evaluated = 0

for fname in tqdm(test_files, desc="      Evaluating"):
    fpath = os.path.join(DATA_DIR, fname)
    try:
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)

        text        = data.get("text", "")
        annotations = data.get("annotations", [])

        # ground truth: all annotated skills after noise filter
        ground_truth = set()
        for ann in annotations:
            if not isinstance(ann, list) or len(ann) < 3:
                continue
            label = ann[2]
            if not isinstance(label, str) or not label.startswith("SKILL:"):
                continue
            skill_name = label.replace("SKILL:", "").strip().lower()
            if not skill_name:
                try:
                    skill_name = text[int(ann[0]):int(ann[1])].strip().lower()
                except Exception:
                    continue
            if skill_name and is_valid_skill(skill_name):
                ground_truth.add(skill_name)

        if not ground_truth:
            continue

        # run all layers
        gaz_preds      = extract_gazetteer(text)
        spacy_preds    = extract_spacy(text)
        combined_preds = gaz_preds | spacy_preds

        # compute per-layer TP/FP/FN
        for layer, preds in [
            ("gazetteer", gaz_preds),
            ("spacy",     spacy_preds),
            ("combined",  combined_preds),
        ]:
            tp = len(preds & ground_truth)
            fp = len(preds - ground_truth)
            fn = len(ground_truth - preds)
            results[layer]["tp"] += tp
            results[layer]["fp"] += fp
            results[layer]["fn"] += fn

        # per-file combined score for variance reporting
        c_tp = len(combined_preds & ground_truth)
        c_fn = len(ground_truth - combined_preds)
        file_recall = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
        per_file_scores.append(round(file_recall, 4))

        files_evaluated += 1

    except Exception as e:
        print(f"      Warning: {fname}: {e}")

# ── COMPUTE FINAL METRICS ─────────────────────────────────────────────────────

avg_recall = sum(per_file_scores) / len(per_file_scores) if per_file_scores else 0
min_recall = min(per_file_scores) if per_file_scores else 0
max_recall = max(per_file_scores) if per_file_scores else 0

lines = []
lines.append("=" * 60)
lines.append("  AI RESUME SCREENER — PIPELINE EVALUATION REPORT")
lines.append("=" * 60)
lines.append(f"  Dataset        : IT_Resumes (Mehyaar/Annotated_NER_PDF_Resumes)")
lines.append(f"  Total files    : {len(all_files)}")
lines.append(f"  Train split    : {len(train_files)} files (80%)")
lines.append(f"  Test split     : {len(test_files)} files (20%)")
lines.append(f"  Files evaluated: {files_evaluated}")
lines.append("")
lines.append("-" * 60)
lines.append("  LAYER-BY-LAYER RESULTS")
lines.append("-" * 60)

for layer, r in results.items():
    p, rec, f1 = compute_metrics(r["tp"], r["fp"], r["fn"])
    lines.append(f"\n  [{layer.upper()}]")
    lines.append(f"    True Positives  : {r['tp']}")
    lines.append(f"    False Positives : {r['fp']}")
    lines.append(f"    False Negatives : {r['fn']}")
    lines.append(f"    Precision       : {p:.4f}  ({p*100:.1f}%)")
    lines.append(f"    Recall          : {rec:.4f}  ({rec*100:.1f}%)")
    lines.append(f"    F1 Score        : {f1:.4f}  ({f1*100:.1f}%)")

lines.append("")
lines.append("-" * 60)
lines.append("  COMBINED PIPELINE RECALL (per resume)")
lines.append("-" * 60)
lines.append(f"    Average recall  : {avg_recall*100:.1f}%")
lines.append(f"    Min recall      : {min_recall*100:.1f}%")
lines.append(f"    Max recall      : {max_recall*100:.1f}%")
lines.append(f"    Resumes > 70%   : {sum(1 for s in per_file_scores if s >= 0.7)}")
lines.append(f"    Resumes > 50%   : {sum(1 for s in per_file_scores if s >= 0.5)}")
lines.append("")
lines.append("-" * 60)
lines.append("  INTERPRETATION")
lines.append("-" * 60)
lines.append("  Gazetteer alone  = high precision (exact matches only)")
lines.append("  spaCy alone      = broader coverage via entity recognition")
lines.append("  Combined         = best recall with acceptable precision")
lines.append("  S-BERT layer catches remaining semantic matches at runtime.")
lines.append("=" * 60)

report = "\n".join(lines)
print("\n" + report)

with open(REPORT_FILE, "w", encoding="utf-8") as f:
    f.write(report)

print(f"\n  Report saved to: {REPORT_FILE}\n")