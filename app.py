import io
import json
import os
import re
import time
import uuid
from flask import Flask, jsonify, render_template, request
from pypdf import PdfReader
import docx
import engine

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB per request
GRAPH_PATH = os.path.join("graphs", "dubai_fb.json")
GRAPH = engine.load_graph(GRAPH_PATH)

RUN_TTL = 3600  # PDPL 1-hour retention purge
RUNS: dict[str, dict] = {}


def purge_expired():
    now = time.time()
    expired = [rid for rid, r in RUNS.items() if now - r["created_at"] > RUN_TTL]
    for rid in expired:
        del RUNS[rid]


def read_upload(filename: str, raw_bytes: bytes) -> str:
    try:
        return _read_upload(filename, raw_bytes)
    except Exception:
        raise ValueError(f"{filename}: file unreadable, corrupt or password-protected. Upload an unlocked PDF, DOCX or TXT.")


def _read_upload(filename: str, raw_bytes: bytes) -> str:
    low = filename.lower()
    if low.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if low.endswith(".docx"):
        d = docx.Document(io.BytesIO(raw_bytes))
        return "\n".join(p.text for p in d.paragraphs)
    return raw_bytes.decode("utf-8", errors="ignore")


def deterministic_fallback_extract(goal: str, combined_text: str) -> dict:
    # Filter out lines explicitly stating documents are pending / not yet issued
    clean_lines = [l for l in combined_text.splitlines() if not re.search(r"\b(pending|not yet|missing|required)\b", l, re.I)]
    combined_text = "\n".join(clean_lines)
    """Offline / test extractor grounded strictly in verbatim quotes."""
    out = {}
    # Check goal for café / coffee shop activity (English and Arabic)
    m_act = re.search(
        r"(caf[eé]|coffee\s+shop|specialty\s+caf[eé]|مقهى\s+مختص|مقهى|كافيه)",
        goal,
        re.I,
    )
    if m_act:
        out["activity_selected"] = {"value": "Specialty Café / Coffee Shop", "quote": m_act.group(0)}

    patterns = {
        "trade_name_reserved": r"(Trade Name Reservation Certificate[^\n]+|Initial Approval[^\n]+)",
        "founder_id": r"(Emirates ID[^\n.]+|Passport No[^\n.]+)",
        "ejari_contract": r"(Ejari[^\n.]+|Tenancy Contract[^\n.]+)",
        "floor_plan": r"(Engineering Layout Plan[^\n.]+|Kitchen & Seating Layout[^\n.]+)",
        "pic_certificate": r"(Person-in-Charge[^\n.]+|PIC Food Safety[^\n.]+)",
        "dcd_noc": r"(Civil Defense[^\n.]+|Fire & Life-Safety NOC[^\n.]+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, combined_text, re.I)
        if m:
            out[key] = {"value": m.group(0), "quote": m.group(0)}
    return out


@app.route("/")
def index():
    return render_template("index.html", graph=GRAPH)


@app.route("/health")
def health():
    return jsonify(status="ok", service=GRAPH["service_id"], rules=len(GRAPH["rules"]))


@app.route("/sample-journey")
def sample_journey():
    docs = []
    for fname in sorted(os.listdir("samples")):
        if fname.endswith(".txt"):
            docs.append({"filename": fname, "content": open(os.path.join("samples", fname), encoding="utf-8").read()})
    return jsonify(
        goal="I want to open a specialty café in Dubai (Jumeirah) and need DET trade licensing, Municipality food safety clearance, and Civil Defense NOC.",
        documents=docs,
    )


@app.route("/orchestrate", methods=["POST"])
def orchestrate():
    purge_expired()
    if request.form.get("consent") != "yes":
        return jsonify(error="Applicant consent confirmation is required before processing uploads."), 400

    goal = engine.sanitize_text(request.form.get("goal", ""))
    if not goal:
        return jsonify(error="Please enter your government service goal in English or Arabic."), 400

    files = request.files.getlist("documents")
    if len(files) > 6:
        return jsonify(error="Maximum 6 documents per batch in prototype mode."), 400

    run_id = str(uuid.uuid4())[:8]
    audit = []
    prev = "GENESIS"

    def log_step(step: str, actor: str, detail: str):
        nonlocal prev
        entry = engine.chain_entry(prev, step, actor, detail)
        prev = entry["hash"]
        audit.append(entry)

    log_step("0_INTAKE", "system", f"Goal received ({len(goal)} chars); {len(files)} document(s) uploaded; consent recorded")

    raw_texts = {"_goal": goal}
    injection_hits = {}
    for f in files:
        if not f.filename:
            continue
        try:
            txt = read_upload(f.filename, f.read())
        except ValueError as e:
            return jsonify(error=str(e)), 400
        raw_texts[f.filename] = txt
        hits = engine.scan_injection(txt)
        injection_hits[f.filename] = hits
        if hits:
            log_step("1_QUARANTINE", "safety_scanner", f"Injection warning in {f.filename}: {hits}")
        else:
            log_step("1_DOC_SCAN", "safety_scanner", f"Clean document scanned: {f.filename}")

    # flagged instruction lines are stripped before extraction; the rest of the document is still processed
    doc_only = "\n".join(engine.strip_injection_lines(v) for k, v in raw_texts.items() if k != "_goal")
    extracted = deterministic_fallback_extract(goal, doc_only)
    ext_mode = "deterministic_quote_extractor"
    log_step("2_EXTRACT", ext_mode, f"Extracted {len(extracted)} candidate fields for quote verification")

    result = engine.evaluate_journey(GRAPH, extracted, raw_texts, injection_hits)
    log_step(
        "3_ORCHESTRATE",
        "rules_engine",
        f"Evaluated 3 nodes: missing={result['missing_required']}, blocked={result['blocked_rules']}, quarantined={result['quarantined']}, est_fee_aed={result['total_estimated_fee_aed']}",
    )

    ok, chain_msg = engine.verify_chain(audit)
    RUNS[run_id] = {
        "created_at": time.time(),
        "goal": goal,
        "result": result,
        "audit": audit,
        "approved": False,
        "reviewer": None,
    }
    return jsonify(run_id=run_id, result=result, audit=audit, chain_valid=ok, chain_status=chain_msg)


@app.route("/approve", methods=["POST"])
def approve():
    """Enforces OG-6: submission and fee payment fail without a named human reviewer."""
    purge_expired()
    data = request.get_json(silent=True) or {}
    run_id = str(data.get("run_id", "")).strip()
    reviewer = engine.sanitize_text(str(data.get("reviewer_name", "")))
    confirmed = bool(data.get("payment_and_submit_confirmed"))
    override_quarantine = bool(data.get("override_quarantine", False))

    if run_id not in RUNS:
        return jsonify(error="Run not found or expired (1-hour retention purge)."), 404
    if not reviewer:
        return jsonify(error="Named human reviewer is required before submission or fee payment."), 400
    if not confirmed:
        return jsonify(error="Explicit human confirmation checkbox is required."), 400

    run = RUNS[run_id]
    res = run["result"]
    if res["missing_required"] or res["blocked_rules"]:
        return jsonify(error="Gate is not ready: required documents are missing or blocked ("
                       + ", ".join(res["missing_required"] + res["blocked_rules"]) + ")."), 409
    if run["result"]["quarantined"] and not override_quarantine:
        return jsonify(error="Upload contains quarantined prompt-injection text; manual quarantine clearance required."), 409

    prev = run["audit"][-1]["hash"]
    entry = engine.chain_entry(
        prev,
        "4_HUMAN_APPROVAL",
        reviewer,
        f"Approved multi-agency packet & estimated fee AED {run['result']['total_estimated_fee_aed']} (simulated handoff; override_quarantine={override_quarantine})",
    )
    run["audit"].append(entry)
    run["approved"] = True
    run["reviewer"] = reviewer

    ok, chain_msg = engine.verify_chain(run["audit"])
    return jsonify(
        status="approved_for_handoff",
        reviewer=reviewer,
        audit=run["audit"],
        chain_valid=ok,
        chain_status=chain_msg,
    )




@app.route("/packet/<run_id>")
def download_packet(run_id: str):
    purge_expired()
    if run_id not in RUNS:
        return jsonify(error="Run not found or expired."), 404
    run = RUNS[run_id]
    if not run.get("approved"):
        return jsonify(error="Multi-agency handoff packet is locked until named human approval."), 403
    ok, chain_msg = engine.verify_chain(run["audit"])
    packet = {
        "packet_type": "OneGov Multi-Agency Handoff Packet",
        "run_id": run_id,
        "approved_by": run["reviewer"],
        "goal": run["goal"],
        "estimated_fee_aed": run["result"]["total_estimated_fee_aed"],
        "critical_path_sla_days": run["result"]["critical_path_sla_days"],
        "governance_notice": "UNVERIFIED draft fees/SLAs unless rule verified=true; simulated handoff.",
        "checklist": run["result"]["checklist"],
        "audit_chain_status": chain_msg,
        "final_audit_hash": run["audit"][-1]["hash"],
    }
    resp = jsonify(packet)
    resp.headers["Content-Disposition"] = f"attachment; filename=onegov_handoff_packet_{run_id}.json"
    return resp


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)