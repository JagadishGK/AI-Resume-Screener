"""
FILE 4: app.py
---------------
Flask backend for the AI Resume Screener.

Endpoints:
  GET  /                    → serves dashboard UI
  POST /upload              → accepts PDFs + JD text, starts processing
  GET  /progress            → server-sent events stream for progress bar
  GET  /results             → returns final ranked results as JSON
  GET  /uploads/<filename>  → serves uploaded PDF for preview

Run:
  set GROQ_API_KEY=your_key_here   (PowerShell: $env:GROQ_API_KEY="...")
  python app.py

Then open: http://localhost:5000
"""

import os
import json
import time
import threading
import uuid
from flask import (
    Flask, request, jsonify, render_template,
    Response, send_from_directory
)
from werkzeug.utils import secure_filename
from resume_parser import process_resume, parse_jd

# ── CONFIG ────────────────────────────────────────────────────────────────────
UPLOAD_FOLDER  = "uploads"
ALLOWED_EXT    = {"pdf"}
MAX_FILES      = 100
MAX_FILE_MB    = 10

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__, template_folder="templates")
app.config["UPLOAD_FOLDER"]    = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_MB * 1024 * 1024

# ── SESSION STATE ─────────────────────────────────────────────────────────────
# Stores processing state per session (simple in-memory for demo)
sessions = {}

def new_session():
    return {
        "status":   "idle",       # idle | processing | done | error
        "progress": 0,
        "total":    0,
        "current":  "",
        "results":  [],
        "error":    "",
        "log":      [],
    }

# ── HELPERS ───────────────────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def clean_results(results: list) -> list:
    """
    Post-process results:
    - Remove clearly non-skill words from all_skills display list
    - Sort by score descending
    """
    DISPLAY_NOISE = {
        "achieve", "rapidly", "serving", "music", "savings", "generator",
        "rollout", "content", "collection", "collaborative", "innovative",
        "efficiency", "functionality", "recognition", "permissions",
        "continuously", "continuously", "changes", "benefits", "employees",
        "financial", "product", "build", "deploy", "search", "sort",
        "test", "see", "us", "san", "maps", "analyst", "databases",
        "aptitude", "implementing", "automate", "requirements",
        "serve", "serving", "chat", "video", "music", "generator",
        "terminal", "tuning", "configured", "container", "authentication",
    }

    for r in results:
        # filter all_skills for display
        r["all_skills"] = [
            s for s in r.get("all_skills", [])
            if s not in DISPLAY_NOISE and len(s) > 2
        ]
        # limit skill_records to 20 for payload size
        r["skill_records"] = r.get("skill_records", [])[:20]

    return sorted(results, key=lambda x: x.get("score", 0), reverse=True)

def add_rank_and_badge(results: list) -> list:
    """Add rank number and shortlist badge to each result."""
    for i, r in enumerate(results):
        r["rank"] = i + 1
        score = r.get("score", 0)
        if score >= 75:
            r["badge"] = "shortlisted"
        elif score >= 50:
            r["badge"] = "review"
        else:
            r["badge"] = "rejected"
    return results


# ── BACKGROUND PROCESSING ─────────────────────────────────────────────────────

def process_all_resumes(session_id: str, pdf_paths: list, jd_text: str):
    """Runs in a background thread. Updates session state as it goes."""
    sess = sessions[session_id]
    sess["status"]  = "processing"
    sess["total"]   = len(pdf_paths)
    sess["progress"] = 0
    sess["results"] = []

    jd_data = parse_jd(jd_text)
    sess["log"].append(f"JD parsed — {len(jd_data['required'])} required skills, "
                       f"{len(jd_data['preferred'])} preferred skills")

    for i, pdf_path in enumerate(pdf_paths):
        fname = os.path.basename(pdf_path)
        sess["current"] = fname
        sess["log"].append(f"Processing {i+1}/{len(pdf_paths)}: {fname}")

        try:
            result = process_resume(pdf_path, jd_data)
            sess["results"].append(result)
        except Exception as e:
            sess["log"].append(f"  Error on {fname}: {e}")
            sess["results"].append({
                "name":  os.path.splitext(fname)[0],
                "file":  fname,
                "score": 0,
                "error": str(e),
                "matched_skills": [],
                "missing_skills": [],
                "strengths": [],
                "weaknesses": [],
                "special_case": "",
                "summary": "Processing error",
                "all_skills": [],
                "sections_found": [],
                "sbert_matches": [],
                "preferred_matched": [],
                "score_breakdown": {},
                "skill_records": [],
            })

        sess["progress"] = i + 1

    # Final cleanup
    sess["results"] = clean_results(sess["results"])
    sess["results"] = add_rank_and_badge(sess["results"])
    sess["status"]  = "done"
    sess["current"] = ""
    sess["log"].append(f"Done — {len(sess['results'])} resumes processed")


# ── ROUTES ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    """
    Accepts:
      - files: multiple PDF files (field name: 'resumes')
      - jd_text: job description string (field name: 'jd')
    Returns:
      - session_id to poll /progress and /results
    """
    if "resumes" not in request.files:
        return jsonify({"error": "No resume files uploaded"}), 400

    jd_text = request.form.get("jd", "").strip()
    if not jd_text:
        return jsonify({"error": "Job description is required"}), 400

    files = request.files.getlist("resumes")
    if not files or len(files) == 0:
        return jsonify({"error": "No files selected"}), 400
    if len(files) > MAX_FILES:
        return jsonify({"error": f"Maximum {MAX_FILES} files allowed"}), 400

    # Save uploaded PDFs
    session_id = str(uuid.uuid4())[:8]
    session_dir = os.path.join(UPLOAD_FOLDER, session_id)
    os.makedirs(session_dir, exist_ok=True)

    saved_paths = []
    skipped     = []

    for f in files:
        if f.filename == "":
            continue
        if not allowed_file(f.filename):
            skipped.append(f.filename)
            continue
        filename = secure_filename(f.filename)
        save_path = os.path.join(session_dir, filename)
        f.save(save_path)
        saved_paths.append(save_path)

    if not saved_paths:
        return jsonify({"error": "No valid PDF files found"}), 400

    # Initialise session
    sessions[session_id] = new_session()
    sessions[session_id]["log"].append(
        f"Session {session_id}: {len(saved_paths)} PDFs queued"
    )

    # Start background processing thread
    thread = threading.Thread(
        target=process_all_resumes,
        args=(session_id, saved_paths, jd_text),
        daemon=True
    )
    thread.start()

    return jsonify({
        "session_id": session_id,
        "queued":     len(saved_paths),
        "skipped":    skipped,
    })


@app.route("/progress/<session_id>")
def progress(session_id):
    """
    Server-Sent Events stream.
    Client connects once and receives live updates until done.
    """
    def event_stream():
        while True:
            sess = sessions.get(session_id)
            if not sess:
                yield f"data: {json.dumps({'error': 'Session not found'})}\n\n"
                break

            payload = {
                "status":   sess["status"],
                "progress": sess["progress"],
                "total":    sess["total"],
                "current":  sess["current"],
                "percent":  round(sess["progress"] / sess["total"] * 100)
                            if sess["total"] > 0 else 0,
            }
            yield f"data: {json.dumps(payload)}\n\n"

            if sess["status"] in ("done", "error"):
                break

            time.sleep(0.8)

    return Response(
        event_stream(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )


@app.route("/results/<session_id>")
def results(session_id):
    """Returns full ranked results JSON for a completed session."""
    sess = sessions.get(session_id)
    if not sess:
        return jsonify({"error": "Session not found"}), 404
    if sess["status"] != "done":
        return jsonify({"error": "Processing not complete", "status": sess["status"]}), 202

    return jsonify({
        "session_id": session_id,
        "total":      len(sess["results"]),
        "shortlisted": sum(1 for r in sess["results"] if r.get("badge") == "shortlisted"),
        "results":    sess["results"],
    })


@app.route("/uploads/<session_id>/<filename>")
def serve_pdf(session_id, filename):
    """Serves uploaded PDFs for in-browser preview."""
    directory = os.path.join(UPLOAD_FOLDER, session_id)
    return send_from_directory(directory, filename)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "sessions": len(sessions)})


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not os.environ.get("GROQ_API_KEY"):
        print("\n  WARNING: GROQ_API_KEY not set.")
        print("  Set it before running:")
        print("  PowerShell: $env:GROQ_API_KEY='your_key_here'")
        print("  Then re-run: python app.py\n")

    print("\n  AI Resume Screener")
    print("  ─────────────────────────────")
    print("  Starting server...")
    print("  Open: http://localhost:5000\n")

    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)