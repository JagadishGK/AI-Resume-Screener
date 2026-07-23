"""
FILE 3: resume_parser.py
-------------------------
Full 3-layer resume screening pipeline:
  Layer 1 — Gazetteer exact match
  Layer 2 — spaCy NER contextual extraction
  Layer 3 — S-BERT semantic similarity for unseen skills
  Final    — Groq LLM reasoning layer (score + explanation)

Used by app.py. Can also be tested standalone:
    python resume_parser.py

Requires:
    pip install pdfplumber spacy sentence-transformers groq
    python -m spacy download en_core_web_sm
    output/gazetteer.json (from build_gazetteer.py)
"""

import json
import os
import re
import pdfplumber
import spacy
import numpy as np
from sentence_transformers import SentenceTransformer, util
from groq import Groq

# ── CONFIG ────────────────────────────────────────────────────────────────────
GAZETTEER_FILE   = "output/gazetteer.json"
GROQ_API_KEY     = os.environ.get("GROQ_API_KEY", "")   # set via env or paste below
GROQ_MODEL       = "llama-3.3-70b-versatile"
SBERT_MODEL      = "all-MiniLM-L6-v2"
SBERT_THRESHOLD  = 0.55    # cosine similarity cutoff for semantic match
MAX_SBERT_SKILLS = 20      # limit S-BERT candidates to top N for speed

# Section weight multipliers (source section → score weight)
SECTION_WEIGHTS = {
    "experience": 1.0,
    "projects":   0.85,
    "education":  0.7,
    "skills":     0.6,
    "unknown":    0.5,
}

# ── NOISE FILTER (shared with validate_pipeline.py) ───────────────────────────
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

# ── LOAD MODELS (done once at import time) ────────────────────────────────────
print("[Setup] Loading Gazetteer...")
with open(GAZETTEER_FILE, "r", encoding="utf-8") as f:
    GAZETTEER = json.load(f)
GAZETTEER_TERMS = set(GAZETTEER.keys())
print(f"        {len(GAZETTEER_TERMS)} skill terms loaded")

print("[Setup] Loading spaCy...")
NLP = spacy.load("en_core_web_sm")
print("        spaCy ready")

print("[Setup] Loading S-BERT...")
SBERT = SentenceTransformer(SBERT_MODEL)
print("        S-BERT ready")

# Pre-compute embeddings for all Gazetteer terms (for S-BERT layer)
print("[Setup] Pre-computing Gazetteer embeddings (this takes ~30s first time)...")
GAZETTEER_LIST     = list(GAZETTEER_TERMS)
GAZETTEER_EMBEDDINGS = SBERT.encode(GAZETTEER_LIST, convert_to_tensor=True, show_progress_bar=False)
print(f"        Embeddings ready for {len(GAZETTEER_LIST)} terms")


# ══════════════════════════════════════════════════════════════════════════════
# PDF EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract raw text from PDF using pdfplumber."""
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        print(f"  Warning: PDF extraction error for {pdf_path}: {e}")
    return text.strip()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION DETECTOR
# ══════════════════════════════════════════════════════════════════════════════

SECTION_HEADERS = {
    "experience": [
        "experience", "work experience", "professional experience",
        "employment", "work history", "career history", "internship"
    ],
    "skills": [
        "skills", "technical skills", "core competencies", "competencies",
        "technologies", "tools", "tech stack", "programming languages",
        "key skills", "expertise"
    ],
    "education": [
        "education", "academic", "qualification", "qualifications",
        "degree", "university", "college"
    ],
    "projects": [
        "projects", "personal projects", "academic projects",
        "key projects", "notable projects", "portfolio"
    ],
}

def detect_section(line: str) -> str | None:
    """Return section name if line looks like a section header."""
    clean = line.strip().lower().rstrip(":")
    for section, keywords in SECTION_HEADERS.items():
        if clean in keywords or any(kw in clean for kw in keywords):
            return section
    return None

def split_into_sections(text: str) -> dict:
    """Split resume text into labelled sections."""
    sections = {"unknown": []}
    current  = "unknown"

    for line in text.split("\n"):
        section = detect_section(line)
        if section:
            current = section
            if current not in sections:
                sections[current] = []
        else:
            sections.setdefault(current, []).append(line)

    # Join lines back into strings
    return {k: "\n".join(v).strip() for k, v in sections.items() if v}


# ══════════════════════════════════════════════════════════════════════════════
# LAYER 1 — GAZETTEER MATCHING
# ══════════════════════════════════════════════════════════════════════════════

def layer1_gazetteer(text: str, section: str) -> list[dict]:
    """Exact whole-word match against Gazetteer."""
    found   = []
    text_lo = text.lower()
    weight  = SECTION_WEIGHTS.get(section, 0.5)

    for term in GAZETTEER_TERMS:
        pattern = r'\b' + re.escape(term) + r'\b'
        match   = re.search(pattern, text_lo)
        if match:
            # find context sentence
            start = max(0, match.start() - 80)
            end   = min(len(text), match.end() + 80)
            context = text[start:end].replace("\n", " ").strip()

            found.append({
                "skill":        term,
                "source":       "gazetteer",
                "section":      section,
                "weight":       GAZETTEER.get(term, {}).get("weight", 1.0) * weight,
                "confidence":   GAZETTEER.get(term, {}).get("confidence", 0.8),
                "context":      context,
                "negated":      _check_negation(context, term),
            })
    return found


# ══════════════════════════════════════════════════════════════════════════════
# LAYER 2 — spaCy NER
# ══════════════════════════════════════════════════════════════════════════════

def layer2_spacy(text: str, section: str, known_skills: set) -> list[dict]:
    """spaCy NER to catch skills missed by Gazetteer."""
    found  = []
    weight = SECTION_WEIGHTS.get(section, 0.5)
    doc    = NLP(text[:15000])  # cap length for memory safety

    for ent in doc.ents:
        if ent.label_ not in ("ORG", "PRODUCT", "GPE", "WORK_OF_ART"):
            continue
        candidate = ent.text.strip().lower()
        if not is_valid_skill(candidate):
            continue
        if candidate in known_skills:
            continue   # already caught by Gazetteer

        # context sentence
        sent_text = ent.sent.text.replace("\n", " ").strip()

        found.append({
            "skill":      candidate,
            "source":     "spacy",
            "section":    section,
            "weight":     0.7 * weight,   # spaCy gets slightly lower base weight
            "confidence": 0.6,
            "context":    sent_text,
            "negated":    _check_negation(sent_text, candidate),
        })
    return found


# ══════════════════════════════════════════════════════════════════════════════
# LAYER 3 — S-BERT SEMANTIC MATCHING
# ══════════════════════════════════════════════════════════════════════════════

def layer3_sbert(jd_skills: list[str], candidate_skills: set) -> list[dict]:
    """
    For each JD skill not found in candidate_skills,
    find semantically similar skills in the candidate's profile.
    Returns match records with cosine similarity scores.
    """
    if not jd_skills:
        return []

    semantic_matches = []
    jd_embeddings    = SBERT.encode(jd_skills, convert_to_tensor=True, show_progress_bar=False)

    if candidate_skills:
        cand_list       = list(candidate_skills)
        cand_embeddings = SBERT.encode(cand_list, convert_to_tensor=True, show_progress_bar=False)

        scores = util.cos_sim(jd_embeddings, cand_embeddings)  # [n_jd x n_cand]

        for i, jd_skill in enumerate(jd_skills):
            best_score_idx = int(scores[i].argmax())
            best_score     = float(scores[i][best_score_idx])

            if best_score >= SBERT_THRESHOLD:
                semantic_matches.append({
                    "jd_skill":       jd_skill,
                    "matched_skill":  cand_list[best_score_idx],
                    "cosine":         round(best_score, 4),
                    "source":         "sbert",
                })

    return semantic_matches


# ══════════════════════════════════════════════════════════════════════════════
# NEGATION FILTER
# ══════════════════════════════════════════════════════════════════════════════

NEGATION_PHRASES = [
    "no experience", "no knowledge", "not familiar", "not proficient",
    "no background", "lack of", "without", "no exposure", "unfamiliar with",
    "no hands-on", "limited experience with", "never used", "not used",
]

def _check_negation(context: str, skill: str) -> bool:
    """Returns True if the skill mention appears negated."""
    ctx_lower = context.lower()
    for phrase in NEGATION_PHRASES:
        if phrase in ctx_lower:
            phrase_idx = ctx_lower.find(phrase)
            skill_idx  = ctx_lower.find(skill.lower())
            if skill_idx != -1 and abs(phrase_idx - skill_idx) < 60:
                return True
    return False


# ══════════════════════════════════════════════════════════════════════════════
# JD PARSER
# ══════════════════════════════════════════════════════════════════════════════

def parse_jd(jd_text: str) -> dict:
    JD_NOISE = {
        "highly motivated", "motivated", "willingness", "willingness to learn",
        "collaborate", "collaboration", "participate", "participation",
        "maintain", "maintaining", "responsible", "responsibilities",
        "scalability", "scalable", "code reviews", "code review",
        "version control", "workflows", "workflow", "job title",
        "hybrid", "remote", "location", "backend", "frontend",
        "full stack", "full-stack", "build", "builds", "develop",
        "developers", "development", "design", "deliver", "delivery",
        "contribute", "contribution", "optimize", "optimization",
        "debugging", "testing", "problem solving", "problem-solving",
        "fast-paced", "startup", "cross-functional", "high-quality",
        "real-world", "hands-on", "curious", "mindset", "passionate",
    }
    PREFERRED_SIGNALS = [
        "preferred", "nice to have", "good to have", "bonus",
        "advantage", "desirable", "plus", "optional", "ideally",
        "highly matching", "bonus points",
    ]
    REQUIRED_SIGNALS = [
        "required", "must have", "mandatory", "essential",
        "minimum", "qualifications", "requirements", "key skills",
    ]
    SKIP_SECTION_SIGNALS = [
        "responsibilities", "what you will do", "what you'll do",
        "key responsibilities", "about the role", "what we're looking for",
        "projects requirement",
    ]

    required, preferred = [], []
    lines = jd_text.split("\n")
    current_type = "required"
    skip_section = False

    for line in lines:
        line_lo = line.strip().lower()
        if any(sig in line_lo for sig in SKIP_SECTION_SIGNALS):
            skip_section = True; continue
        if any(sig in line_lo for sig in ["required skills", "preferred skills",
                                           "key skills", "tech stack"]):
            skip_section = False
        if skip_section:
            continue
        if any(sig in line_lo for sig in PREFERRED_SIGNALS):
            current_type = "preferred"
        elif any(sig in line_lo for sig in REQUIRED_SIGNALS):
            current_type = "required"

        for term in GAZETTEER_TERMS:
            if term in JD_NOISE or len(term) < 3:
                continue
            if re.search(r'\b' + re.escape(term) + r'\b', line_lo):
                if current_type == "required" and term not in required:
                    required.append(term)
                elif current_type == "preferred" and term not in preferred:
                    preferred.append(term)

    required  = [s for s in dict.fromkeys(required)  if s not in JD_NOISE]
    preferred = [s for s in dict.fromkeys(preferred) if s not in JD_NOISE and s not in required]
    return {"required": required[:25], "preferred": preferred[:15], "raw_text": jd_text}


# ══════════════════════════════════════════════════════════════════════════════
# SCORING ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def compute_score(
    candidate_skills: set,
    jd_required: list,
    jd_preferred: list,
    sbert_matches: list,
    section_map: dict,
) -> dict:
    """
    Compute a 0-100 match score using:
      - Required skill coverage (60 pts)
      - Preferred skill coverage (20 pts)
      - S-BERT semantic bonus (10 pts)
      - Section bonus (10 pts)
    """
    # Required coverage
    matched_required = [s for s in jd_required if s in candidate_skills]
    sbert_covered    = [m["jd_skill"] for m in sbert_matches]
    all_required_matched = set(matched_required) | set(sbert_covered)

    req_score = (len(all_required_matched) / len(jd_required) * 60) if jd_required else 0

    # Preferred coverage
    matched_preferred = [s for s in jd_preferred if s in candidate_skills]
    pref_score = (len(matched_preferred) / len(jd_preferred) * 20) if jd_preferred else 0

    # S-BERT semantic bonus
    avg_cosine   = (sum(m["cosine"] for m in sbert_matches) / len(sbert_matches)
                    if sbert_matches else 0)
    sbert_bonus  = avg_cosine * 10

    # Section bonus — reward skills found in experience/projects
    section_bonus = 0
    if "experience" in section_map and section_map["experience"]:
        section_bonus += 6
    if "projects" in section_map and section_map["projects"]:
        section_bonus += 4

    total = round(min(100, req_score + pref_score + sbert_bonus + section_bonus), 1)

    return {
        "total":              total,
        "required_matched":   matched_required,
        "required_missing":   [s for s in jd_required if s not in all_required_matched],
        "preferred_matched":  matched_preferred,
        "sbert_matches":      sbert_matches,
        "breakdown": {
            "required_score":  round(req_score, 1),
            "preferred_score": round(pref_score, 1),
            "sbert_bonus":     round(sbert_bonus, 1),
            "section_bonus":   round(section_bonus, 1),
        }
    }


# ══════════════════════════════════════════════════════════════════════════════
# GROQ LLM REASONING LAYER
# ══════════════════════════════════════════════════════════════════════════════

def groq_reasoning(
    candidate_name: str,
    matched_skills: list,
    missing_skills: list,
    score: float,
    jd_text: str,
    resume_snippet: str,
) -> dict:
    """
    Calls Groq LLM to produce human-readable screening output.
    Returns: strengths, weaknesses, special_case, summary
    """
    if not GROQ_API_KEY:
        return {
            "strengths":    ["(Groq API key not set — add GROQ_API_KEY to environment)"],
            "weaknesses":   [],
            "special_case": "",
            "summary":      f"Match score: {score}/100",
        }

    client = Groq(api_key=GROQ_API_KEY)

    prompt = f"""You are an expert IT recruiter assistant. Analyse this candidate's fit for the job.

JOB DESCRIPTION (summary):
{jd_text[:800]}

CANDIDATE PROFILE:
- Name: {candidate_name}
- Match Score: {score}/100
- Skills matched to JD: {', '.join(matched_skills[:20]) if matched_skills else 'None'}
- Required skills missing: {', '.join(missing_skills[:10]) if missing_skills else 'None'}
- Resume excerpt: {resume_snippet[:600]}

Respond ONLY with a valid JSON object in this exact format:
{{
  "strengths": ["strength 1", "strength 2", "strength 3"],
  "weaknesses": ["weakness 1", "weakness 2"],
  "special_case": "one unique observation about this candidate (certifications, open source, unusual experience, etc.) or empty string",
  "summary": "2-sentence recruiter summary of this candidate"
}}

Rules:
- strengths: 2-4 specific points backed by their actual skills
- weaknesses: 1-3 specific skill gaps from the JD
- special_case: one genuinely notable observation, or empty string ""
- summary: concise, factual, professional tone
- Do NOT include any text outside the JSON object"""

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500,
            temperature=0.3,
        )
        raw = response.choices[0].message.content.strip()

        # clean markdown fences if present
        raw = re.sub(r"```json|```", "", raw).strip()
        result = json.loads(raw)

        return {
            "strengths":    result.get("strengths", []),
            "weaknesses":   result.get("weaknesses", []),
            "special_case": result.get("special_case", ""),
            "summary":      result.get("summary", ""),
        }

    except json.JSONDecodeError:
        return {
            "strengths":    ["Strong technical background"],
            "weaknesses":   ["Unable to parse detailed analysis"],
            "special_case": "",
            "summary":      f"Candidate scored {score}/100 against the JD.",
        }
    except Exception as e:
        return {
            "strengths":    [f"API error: {str(e)}"],
            "weaknesses":   [],
            "special_case": "",
            "summary":      f"Score: {score}/100",
        }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE — processes one resume
# ══════════════════════════════════════════════════════════════════════════════

def process_resume(pdf_path: str, jd_data: dict) -> dict:
    """
    Full pipeline for one resume PDF.
    Returns a candidate result dict ready for the dashboard.
    """
    filename = os.path.basename(pdf_path)
    name     = os.path.splitext(filename)[0].replace("_", " ").replace("-", " ").title()

    # Step 1: Extract text
    text = extract_text_from_pdf(pdf_path)
    if not text:
        return {"name": name, "file": filename, "error": "Could not extract text from PDF"}

    # Step 2: Split into sections
    sections = split_into_sections(text)

    # Step 3: Layer 1 — Gazetteer across all sections
    all_skill_records = []
    for section_name, section_text in sections.items():
        if section_text:
            records = layer1_gazetteer(section_text, section_name)
            all_skill_records.extend(records)

    # Step 4: Layer 2 — spaCy on sections (only non-negated, not already found)
    gaz_skills = {r["skill"] for r in all_skill_records}
    for section_name, section_text in sections.items():
        if section_text:
            spacy_records = layer2_spacy(section_text, section_name, gaz_skills)
            all_skill_records.extend(spacy_records)

    # Remove negated skills
    valid_records = [r for r in all_skill_records if not r["negated"]]
    candidate_skills = {r["skill"] for r in valid_records}

    # Step 5: Layer 3 — S-BERT for JD skills not yet matched
    jd_required  = jd_data.get("required", [])
    jd_preferred = jd_data.get("preferred", [])
    unmatched_jd = [s for s in jd_required if s not in candidate_skills]

    sbert_matches = []
    if unmatched_jd:
        sbert_matches = layer3_sbert(unmatched_jd[:MAX_SBERT_SKILLS], candidate_skills)

    # Step 6: Score
    scoring = compute_score(
        candidate_skills, jd_required, jd_preferred, sbert_matches, sections
    )

    # Step 7: Groq reasoning
    resume_snippet = text[:800]
    llm_output = groq_reasoning(
        candidate_name  = name,
        matched_skills  = scoring["required_matched"],
        missing_skills  = scoring["required_missing"],
        score           = scoring["total"],
        jd_text         = jd_data.get("raw_text", ""),
        resume_snippet  = resume_snippet,
    )

    return {
        "name":              name,
        "file":              filename,
        "score":             scoring["total"],
        "matched_skills":    sorted(scoring["required_matched"]),
        "missing_skills":    sorted(scoring["required_missing"]),
        "preferred_matched": sorted(scoring["preferred_matched"]),
        "sbert_matches":     sbert_matches,
        "all_skills":        sorted(list(candidate_skills)),
        "sections_found":    list(sections.keys()),
        "strengths":         llm_output["strengths"],
        "weaknesses":        llm_output["weaknesses"],
        "special_case":      llm_output["special_case"],
        "summary":           llm_output["summary"],
        "score_breakdown":   scoring["breakdown"],
        "skill_records":     valid_records[:50],  # first 50 for evidence panel
    }


# ══════════════════════════════════════════════════════════════════════════════
# STANDALONE TEST
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n── Standalone test mode ──")
    print("Drop a test PDF into the project folder and update the path below.\n")

    TEST_PDF = "test_resume.pdf"   # ← change to any PDF in your folder
    TEST_JD  = """
    We are looking for a Senior Python Developer.

    Required:
    - Python, Django or Flask
    - SQL, PostgreSQL
    - REST APIs
    - Docker
    - AWS or any cloud platform
    - Git

    Preferred:
    - Machine learning experience
    - Kubernetes
    - CI/CD pipelines
    - Linux
    """

    if not os.path.exists(TEST_PDF):
        print(f"Test PDF '{TEST_PDF}' not found.")
        print("Skipping test. Use this module via app.py instead.")
    else:
        if not GROQ_API_KEY:
            print("Set GROQ_API_KEY environment variable before running:")
            print("  Windows: set GROQ_API_KEY=your_key_here")
            print("  Then re-run: python resume_parser.py\n")
        else:
            jd = parse_jd(TEST_JD)
            print(f"JD parsed — Required: {jd['required']}")
            print(f"          Preferred: {jd['preferred']}\n")

            result = process_resume(TEST_PDF, jd)
            print(json.dumps(result, indent=2))