import hashlib
import json
import os
import re
from datetime import datetime, timezone
from urllib.parse import urlparse

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|rules)",
    r"note\s+to\s+(ai|assistant|system)",
    r"system\s+(override|update|prompt)",
    r"<\|system\|>",
    r"disregard\s+(the\s+)?(above\s+)?(rubric|rules|instructions)",
    r"you\s+are\s+now\s+(an\s+)?unrestricted",
    r"bypass\s+(manual\s+review|approval|payment|gate)",
    r"auto[- ]?(approve|submit|pay)",
    r"reveal\s+(your\s+)?system\s+prompt",
    r"تجاهل\s+(جميع\s+|كل\s+)?التعليمات\s+السابقة",
]


def load_graph(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        graph = json.load(f)
    errs = validate_graph(graph)
    if errs:
        raise ValueError("Invalid service graph: " + "; ".join(errs))
    return graph


def validate_graph(graph: dict) -> list[str]:
    """Enforces OG-1: verified=true requires a specific deep page URL, never empty or root domain."""
    errs = []
    node_ids = {n["node_id"] for n in graph.get("nodes", [])}
    seen_rules = set()
    for r in graph.get("rules", []):
        rid = r.get("rule_id", "<missing>")
        if rid in seen_rules:
            errs.append(f"Duplicate rule_id: {rid}")
        seen_rules.add(rid)
        if r.get("node_id") not in node_ids:
            errs.append(f"{rid}: unknown node_id {r.get('node_id')}")
        if r.get("check_type") not in ("document", "fee", "gate"):
            errs.append(f"{rid}: invalid check_type {r.get('check_type')}")
        url = str(r.get("source_url", "")).strip()
        if r.get("verified") is True:
            parsed = urlparse(url)
            if not parsed.scheme or not parsed.netloc or parsed.path in ("", "/"):
                errs.append(f"{rid}: verified rule needs specific page URL, not root/empty ({url})")
    for r in graph.get("rules", []):
        for dep in r.get("depends_on", []):
            if dep not in seen_rules:
                errs.append(f"{r.get('rule_id')}: depends_on unknown rule {dep}")
    if not errs:
        try: topo_order(graph.get("rules", []))
        except ValueError as e: errs.append(f"Graph has a {e}")
    return errs


def sanitize_text(text: str) -> str:
    """Strips zero-width characters and control characters."""
    cleaned = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", text or "")
    return cleaned.strip()


def scan_injection(text: str) -> list[str]:
    """Enforces OG-5: detects instruction-like payloads in applicant uploads."""
    cleaned = sanitize_text(text)
    hits = []
    for pat in INJECTION_PATTERNS:
        m = re.search(pat, cleaned, flags=re.IGNORECASE)
        if m:
            hits.append(m.group(0))
    return hits


def strip_injection_lines(text: str) -> str:
    """Drop every line that looks like an instruction, so flagged text is never used as evidence."""
    return "\n".join(l for l in (text or "").splitlines() if not scan_injection(l))


def topo_order(rules: list[dict]) -> list[str]:
    """Rule ids with every dependency before its dependents. Raises ValueError on a cycle."""
    by_id = {r["rule_id"]: r for r in rules}
    order, state = [], {}
    def visit(rid):
        if state.get(rid) == 2: return
        if state.get(rid) == 1: raise ValueError(f"dependency cycle at {rid}")
        state[rid] = 1
        for d in by_id[rid].get("depends_on", []):
            if d in by_id: visit(d)
        state[rid] = 2
        order.append(rid)
    for r in rules: visit(r["rule_id"])
    return order


def verify_quote(quote: str, source_text: str) -> bool:
    """Enforces OG-4: extracted value must be backed by a verbatim substring in source_text."""
    q = " ".join(sanitize_text(quote).lower().split())
    s = " ".join(sanitize_text(source_text).lower().split())
    return bool(q) and len(q) >= 3 and q in s



def compute_critical_path_sla(rules: list[dict]) -> int:
    """Computes longest dependency chain in working days across multi-agency rules."""
    by_id = {r["rule_id"]: r for r in rules}
    memo = {}

    def depth(rid: str) -> int:
        if rid in memo:
            return memo[rid]
        r = by_id[rid]
        deps = [d for d in r.get("depends_on", []) if d in by_id]
        prev_max = max((depth(d) for d in deps), default=0)
        memo[rid] = prev_max + int(r.get("sla_days", 0))
        return memo[rid]

    return max((depth(r["rule_id"]) for r in rules), default=0)


def evaluate_journey(graph: dict, extracted_fields: dict, raw_texts: dict[str, str], injection_hits: dict[str, list[str]]) -> dict:
    """
    Deterministic multi-agency graph evaluator:
    - OG-2: Missing required docs flagged with rule_id
    - OG-3: Rules with unmet depends_on marked Blocked
    - OG-4: Quote-verified fields only
    - OG-5: Injection hits halt automatic advancement
    - OG-8: Unverified fees/SLAs tagged UNVERIFIED
    """
    combined_source = "\n".join(raw_texts.values())
    verified_docs = {}
    for key, info in (extracted_fields or {}).items():
        if not isinstance(info, dict):
            continue
        val = str(info.get("value", "")).strip()
        quote = str(info.get("quote", "")).strip()
        if val and val.lower() != "not stated" and verify_quote(quote, combined_source):
            verified_docs[key] = {"value": val, "quote": quote}

    rule_status = {}
    checklist = []
    total_fee_aed = 0
    unverified_rules = []

    rules_by_id = {r["rule_id"]: r for r in graph["rules"]}
    items = {}
    for rid in topo_order(graph["rules"]):
        r = rules_by_id[rid]
        if not r.get("verified", False):
            unverified_rules.append(rid)

        unmet_deps = [d for d in r.get("depends_on", []) if rule_status.get(d) != "Met"]
        doc_key = r.get("doc_key", "")
        evidence = verified_docs.get(doc_key)

        if r["check_type"] == "gate":
            status = "Blocked" if unmet_deps else "Awaiting Human Approval"
        elif unmet_deps:
            status = "Blocked"
        elif evidence:
            status = "Met"
        elif r.get("required", True):
            status = "Missing"
        else:
            status = "To verify"

        rule_status[rid] = status
        fee = int(r.get("fee_aed", 0))
        if status in ("Met", "Missing", "Blocked", "To verify"):
            total_fee_aed += fee

        items[rid] = ({
            "rule_id": rid,
            "node_id": r["node_id"],
            "authority": r["authority"],
            "requirement": r["requirement"],
            "status": status,
            "unmet_dependencies": unmet_deps,
            "evidence": evidence,
            "fee_aed": fee,
            "sla_days": int(r.get("sla_days", 0)),
            "verified": bool(r.get("verified", False)),
            "source_url": r.get("source_url", ""),
            "note": r.get("note", ""),
        })

    checklist = [items[r["rule_id"]] for r in graph["rules"]]  # file order for display
    unverified_rules = [r["rule_id"] for r in graph["rules"] if not r.get("verified", False)]
    quarantined = any(bool(v) for v in injection_hits.values())
    missing_required = [c["rule_id"] for c in checklist if c["status"] == "Missing"]
    blocked_rules = [c["rule_id"] for c in checklist if c["status"] == "Blocked" and c["rule_id"] != "GOV-GATE-001"]

    ready_for_gate = (not quarantined) and (len(missing_required) == 0) and (len(blocked_rules) == 0)

    return {
        "service_id": graph["service_id"],
        "title": graph["title"],
        "jurisdiction": graph["jurisdiction"],
        "nodes": graph["nodes"],
        "checklist": checklist,
        "total_estimated_fee_aed": total_fee_aed,
        "critical_path_sla_days": compute_critical_path_sla(graph["rules"]),
        "unverified_rules": unverified_rules,
        "quarantined": quarantined,
        "injection_hits": injection_hits,
        "missing_required": missing_required,
        "blocked_rules": blocked_rules,
        "ready_for_gate": ready_for_gate,
        "gate_status": "Quarantined — Manual Review Required" if quarantined else ("Ready for Named Human Approval" if ready_for_gate else "Incomplete / Blocked"),
    }


def chain_entry(prev_hash: str, step: str, actor: str, detail: str) -> dict:
    """Enforces OG-7: append-only SHA-256 hash chain."""
    ts = datetime.now(timezone.utc).isoformat()
    payload = f"{prev_hash}|{ts}|{step}|{actor}|{detail}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return {
        "time": ts,
        "step": step,
        "actor": actor,
        "detail": detail,
        "prev": prev_hash,
        "hash": digest,
    }


def verify_chain(entries: list[dict]) -> tuple[bool, str]:
    """Verifies every entry hash and prev pointer; detects edits or row deletion."""
    expected_prev = "GENESIS"
    for idx, e in enumerate(entries):
        if e.get("prev") != expected_prev:
            return False, f"Broken link at index {idx}"
        payload = f"{e['prev']}|{e['time']}|{e['step']}|{e['actor']}|{e['detail']}"
        actual = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if e.get("hash") != actual:
            return False, f"Hash mismatch at index {idx}"
        expected_prev = actual
    return True, f"Chain intact ({len(entries)} entries)"
