"""
gui/session.py

GUI Phase 1 -- the cockpit's backend session core (pure Python; no FastAPI import
so the full test suite exercises it without the web stack installed).

A GuiSession wraps ONE assistant-mode hunt as a managed, observable object:
  * EVENT STREAM: reasoning/content, tool calls, live traffic, egress stats,
    findings, and approval requests are emitted as ordered events the server
    relays over a WebSocket (get_events(since) for polling fallback).
  * IN-GUI TIER-2 APPROVAL: approval_callback() is injected into the
    CommandExecutor (Gate 9). On a real-target Tier-2 action it emits an
    approval_request event and BLOCKS the worker until the operator calls
    resolve_approval() with Approve / Edit / Reject -- resolving the long-standing
    TTY-less pending_approval dead-end. Lab auto-approve is unchanged (it fires
    before this callback is ever consulted).
  * LIVE TRAFFIC: traffic_callback() is forwarded into each EgressProxy and
    re-emitted as turn-tagged events.
  * STOP NOW: stop() kills the registered active subprocess immediately.
  * VARIABLES: get/set wired DIRECTLY to EvidenceStore.session_auth +
    PENTEST_SESSION_COOKIES/HEADERS/OOB_SERVER -- the exact fields the runners
    read -- so there is no parallel store to drift out of sync.
  * RATE-LIMIT POLICY: on 429/402, "pause & ask" OR "switch to Ollama (DEGRADED
    banner)" -- never a silent downgrade.

SAFETY UNCHANGED: every action still routes through the same gated executor
(Scope + egress allowlist + sandbox); keys are never logged; nothing here relaxes
the model's reasoning or output.
"""

import collections
import os
import threading
import time
import uuid
from typing import Any, Deque, Dict, List, Optional


class GuiSession:
    def __init__(self, evidence_store: Any = None, config: Optional[Dict[str, Any]] = None):
        self.config = dict(config or {})
        self.events: Deque[Dict[str, Any]] = collections.deque(maxlen=int(self.config.get("event_ring", 5000)))
        self._evseq = 0
        self._lock = threading.Lock()
        self._approvals: Dict[str, Dict[str, Any]] = {}
        self._stop = threading.Event()
        self._proc = None
        self._evidence = evidence_store
        self.degraded = False
        # Phase 2 workbench state.
        self.target: Optional[str] = None
        self.session_id: Optional[str] = None
        self.agent = None          # bound in start() / bind(); gives executor + registry
        self.registry = None
        self._unproven_items: List[Dict[str, Any]] = []   # identified-unproven (+ runbook)
        # BUG 5: accumulate FULL traffic entries across actions (keyed by seq) so
        # the inspector never wipes history and Replay can resend the real bytes.
        self._traffic: Deque[Dict[str, Any]] = collections.deque(maxlen=int(self.config.get("traffic_ring", 2000)))

    # -- event stream -----------------------------------------------------

    def _emit(self, etype: str, **data: Any) -> Dict[str, Any]:
        with self._lock:
            # Keep identified-unproven items live in the Findings panel mid-hunt
            # (not only after loop.run() finishes via ingest_result()).
            if etype == "finding" and data.get("strength") == "identified-unproven":
                item = {
                    "vuln_class": str(data.get("vuln_class") or ""),
                    "summary": str(data.get("summary") or data.get("title") or ""),
                    "limitation": str(data.get("limitation") or data.get("evidence") or ""),
                    "manual_steps": str(data.get("manual_steps") or ""),
                    "runbook": data.get("runbook") or {},
                    "operator_confirmed": bool(data.get("operator_confirmed", False)),
                }
                if not any(
                    u.get("vuln_class") == item["vuln_class"] and u.get("summary") == item["summary"]
                    for u in self._unproven_items
                ):
                    self._unproven_items.append(item)
            self._evseq += 1
            ev = {"seq": self._evseq, "ts": time.time(), "type": etype}
            ev.update(data)
            self.events.append(ev)
        return ev

    def get_events(self, since: int = 0) -> List[Dict[str, Any]]:
        return [e for e in list(self.events) if e["seq"] > int(since)]

    def emit_reasoning(self, text: str, turn_id: Optional[str] = None) -> None:
        if text:
            self._emit("reasoning", turn_id=turn_id, text=str(text)[:8000])

    def emit_content(self, text: str, turn_id: Optional[str] = None) -> None:
        if text:
            self._emit("content", turn_id=turn_id, text=str(text)[:8000])

    def emit_finding(self, **data: Any) -> None:
        self._emit("finding", **data)

    # -- IN-GUI TIER-2 APPROVAL (the critical headless fix) ---------------

    def approval_callback(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Injected into CommandExecutor.approval_callback. Emits an approval_request
        and BLOCKS until the operator resolves it (or a timeout -> reject)."""
        req_id = uuid.uuid4().hex[:12]
        gate = threading.Event()
        with self._lock:
            self._approvals[req_id] = {"event": gate, "decision": None}
        self._emit("approval_request", req_id=req_id, request=request)
        gate.wait(timeout=float(self.config.get("approval_timeout", 600)))
        with self._lock:
            decision = self._approvals.pop(req_id, {}).get("decision")
        if not decision:
            return {"decision": "reject", "reason": "approval timed out (no operator decision)"}
        return decision

    def resolve_approval(self, req_id: str, decision: str, argv: Any = None) -> bool:
        """Operator's Approve / Edit / Reject from the modal. 'edit' may carry a
        modified argv_or_code (list of arg-lists)."""
        with self._lock:
            slot = self._approvals.get(req_id)
            if not slot:
                return False
            d: Dict[str, Any] = {"decision": str(decision).lower()}
            if argv is not None:
                d["argv"] = argv
            slot["decision"] = d
            slot["event"].set()
        self._emit("approval_resolved", req_id=req_id, decision=str(decision).lower())
        return True

    def pending_approvals(self) -> List[str]:
        with self._lock:
            return list(self._approvals.keys())

    # -- live traffic -----------------------------------------------------

    def traffic_callback(self, entry: Dict[str, Any]) -> None:
        """Forwarded into each (ephemeral, per-action) EgressProxy. Accumulate the
        FULL entry here (keyed by seq) so history survives across actions, and
        re-emit a turn-tagged summary for the live table."""
        self._traffic.append(dict(entry))
        self._emit("traffic", **{k: entry.get(k) for k in
                                 ("seq", "turn_id", "kind", "method", "url", "host", "port", "status")})

    def recent_traffic(self, limit: int = 300) -> List[Dict[str, Any]]:
        return [{k: e.get(k) for k in ("seq", "turn_id", "kind", "method", "url", "host", "port", "status")}
                for e in list(self._traffic)[-int(limit):]]

    def get_traffic_entry(self, seq: int) -> Optional[Dict[str, Any]]:
        """The FULL entry (headers/body) for Replay/Edit."""
        for e in reversed(self._traffic):
            if int(e.get("seq", -1)) == int(seq):
                return e
        return None

    # -- STOP NOW ---------------------------------------------------------

    def register_process(self, proc: Any) -> None:
        """Track the active subprocess so STOP can kill it immediately."""
        self._proc = proc

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        killed = False
        proc = self._proc
        if proc is not None:
            for meth in ("kill", "terminate"):
                fn = getattr(proc, meth, None)
                if callable(fn):
                    try:
                        fn()
                        killed = True
                        break
                    except Exception:
                        continue
        self._emit("stopped", killed_process=killed)
        return {"stopped": True, "killed_process": killed}

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    # -- VARIABLES (wired straight to session_auth + env) -----------------

    def get_variables(self) -> Dict[str, Any]:
        cookies: Dict[str, str] = {}
        headers: Dict[str, str] = {}
        if self._evidence is not None:
            try:
                cookies, headers = self._evidence.get_session_auth()
            except Exception:
                cookies, headers = {}, {}
        return {"cookies": cookies, "headers": headers,
                "oob_server": os.environ.get("PENTEST_OOB_SERVER", "")}

    def set_variable(self, name: str, value: Any) -> Dict[str, Any]:
        from agents.common.session_auth import export_env
        key = (name or "").strip().lower()
        if key in ("cookies", "session_cookies"):
            if self._evidence is not None:
                self._evidence.set_session_auth(cookies=value)
        elif key in ("headers", "session_headers"):
            if self._evidence is not None:
                self._evidence.set_session_auth(headers=value)
        elif key in ("oob_server", "oob", "pentest_oob_server"):
            os.environ["PENTEST_OOB_SERVER"] = str(value)
        else:
            raise ValueError(f"unknown variable {name!r}")
        # Re-export session_auth to the env the runners inherit (single source).
        if self._evidence is not None:
            try:
                c, h = self._evidence.get_session_auth()
                export_env(c, h)
            except Exception:
                pass
        self._emit("variables_updated", variable=key)
        return self.get_variables()

    # -- 429/402 rate-limit policy ----------------------------------------

    def rate_limit_decision(self, http_code: int) -> str:
        """On a 429 (rate limit) or 402 (payment), apply the operator's policy:
        'pause' (ask) or 'switch_ollama' (DEGRADED banner). NEVER a silent
        downgrade -- both paths emit a visible event."""
        policy = str(self.config.get("rate_limit_policy", "pause")).lower()
        if policy in ("switch_ollama", "switch", "ollama"):
            self.degraded = True
            self._emit("degraded_banner",
                       reason=f"HTTP {http_code}: switched to local Ollama (DEGRADED MODE)")
            return "switch_ollama"
        self._emit("rate_limit_pause", reason=f"HTTP {http_code}: paused -- operator decision needed")
        return "pause"

    def handle_llm_error(self, exc: Any) -> Optional[str]:
        """BUG 7: classify an LLM-call exception. A 429 (rate limit) or 402
        (payment) applies the operator's rate-limit policy (pause / switch_ollama)
        and returns its decision; any other error returns None (caller re-raises)."""
        code = getattr(exc, "code", None)
        if code in (429, 402):
            return self.rate_limit_decision(code)
        return None

    # =====================================================================
    # PHASE 2 -- research workbench
    # =====================================================================

    def bind(self, agent: Any, registry: Any = None, target: Optional[str] = None) -> None:
        """Attach the agent (its gated executor + action registry) so the tool
        palette / Test-My-Payload can dispatch through the SAME safety path."""
        self.agent = agent
        self.registry = registry if registry is not None else (
            agent.get_action_registry() if hasattr(agent, "get_action_registry") else None)
        if target:
            self.target = target

    # -- tool palette + Test My Payload (all through the gated executor) ---

    def run_tool(self, tool: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run ONE engine on the current target/endpoint via the agent's gated
        executor. SAFETY: scope-lock + egress + sandbox + (real-target) the Tier-2
        approval modal all still apply -- a palette click is NOT a bypass."""
        if self.agent is None or self.registry is None:
            return {"status": "error", "error": "no agent bound (start a session first)"}
        from core.action_contract import AIActionProposal
        p = dict(params or {})
        target = p.get("target") or self.target or getattr(self.agent.scope, "target", "")
        p.setdefault("target", target)
        proposal = AIActionProposal(decision="propose_action", action_id=tool, target=target,
                                    parameters=p, rationale="GUI tool-palette / test-my-payload")
        try:
            res = self.agent.executor.execute_action(
                proposal=proposal, registry=self.registry, scope=self.agent.scope,
                execution_history=self.agent.session_mgr.state.get("autonomous_execution_history", [])
                if getattr(self.agent, "session_mgr", None) else [],
                mode=getattr(self.agent, "mode", "automated"))
        except Exception as exc:
            res = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        self._emit("tool_result", tool=tool, status=res.get("status"),
                   rejection=res.get("rejection_reason"),
                   stdout=(res.get("results", [{}])[0].get("stdout", "")[:4000] if res.get("results") else ""))
        return res

    def test_payload(self, *, tool: Optional[str] = None, raw: Optional[str] = None,
                     params: Optional[Dict[str, Any]] = None, target: Optional[str] = None) -> Dict[str, Any]:
        """Fire a model/operator-supplied payload scope-locked through EgressProxy.
        raw=<bytes/text> -> raw_http (byte-exact); tool=<engine> -> that engine with
        params. Returns the executor result (response visible in the traffic inspector)."""
        p = dict(params or {})
        if target:
            p["target"] = target
        if raw is not None:
            p.setdefault("payload_raw", raw)
            p.setdefault("hypothesis", "operator Test-My-Payload (raw)")
            return self.run_tool("raw_http", p)
        if tool:
            return self.run_tool(tool, p)
        return {"status": "error", "error": "test_payload needs a tool or a raw request"}

    @staticmethod
    def traffic_entry_to_raw(entry: Dict[str, Any]) -> str:
        """Reconstruct a raw HTTP request string from a Traffic Inspector row, for
        Replay/Edit in Test My Payload."""
        from urllib.parse import urlsplit
        u = urlsplit(entry.get("url", ""))
        path = (u.path or "/") + (("?" + u.query) if u.query else "")
        method = entry.get("method", "GET")
        headers = entry.get("req_headers") or {}
        lines = [f"{method} {path} HTTP/1.1"]
        if "Host" not in headers and u.hostname:
            lines.append(f"Host: {u.hostname}")
        for k, v in headers.items():
            lines.append(f"{k}: {v}")
        body = entry.get("req_body") or ""
        return "\r\n".join(lines) + "\r\n\r\n" + body

    def replay_traffic(self, entry: Dict[str, Any], edited_raw: Optional[str] = None) -> Dict[str, Any]:
        """Replay (optionally edited) a request the AI already sent, scope-locked."""
        raw = edited_raw if edited_raw is not None else self.traffic_entry_to_raw(entry)
        tgt = entry.get("url") or self.target
        return self.test_payload(raw=raw, target=tgt)

    # -- findings + export -------------------------------------------------

    def ingest_result(self, result: Dict[str, Any]) -> None:
        """Pull the assistant loop's identified-unproven items (with runbooks) into
        the workbench's findings view (proven findings come from the EvidenceStore)."""
        for it in (result or {}).get("identified_unproven", []) or []:
            if not any(
                u.get("vuln_class") == it.get("vuln_class") and u.get("summary") == it.get("summary")
                for u in self._unproven_items
            ):
                self._unproven_items.append(it)

    def findings(self) -> Dict[str, Any]:
        proven, leads = [], []
        if self._evidence is not None:
            for fid, f in getattr(self._evidence, "findings", {}).items():
                rec = {
                    "id": fid, "strength": getattr(f, "strength", "proven"),
                    "title": getattr(f, "title", ""), "severity": getattr(f, "severity", ""),
                    "vuln_class": getattr(f, "vuln_class", None),
                    "evidence": getattr(f, "evidence_summary", "") or getattr(f, "description", ""),
                    "repro": getattr(f, "reproducible_steps", []) or [],
                    "affected_target": getattr(f, "affected_target", ""),
                }
                (proven if rec["strength"] == "proven" else leads if rec["strength"] == "lead" else leads).append(rec)
        return {"proven": [p for p in proven if p["strength"] == "proven"],
                "leads": leads, "identified_unproven": list(self._unproven_items)}

    def export_report(self) -> Dict[str, Any]:
        """Export the assessment as Markdown + JSON (JSON via core/risk_assessment.
        build_risk_report)."""
        f = self.findings()
        md: List[str] = [f"# Security Assessment Report", "",
                         f"**Target:** {self.target or '(unset)'}  ",
                         f"**Proven:** {len(f['proven'])} | **Identified-unproven:** {len(f['identified_unproven'])} "
                         f"| **Leads:** {len(f['leads'])}", ""]
        for p in f["proven"]:
            md += [f"## [PROVEN] {p['title'] or p['vuln_class']} ({p['severity']})",
                   f"- Affected: `{p['affected_target']}`",
                   f"- Evidence: {p['evidence']}",
                   "- Reproduction:"] + [f"  {i+1}. {s}" for i, s in enumerate(p["repro"])] + [""]
        for u in f["identified_unproven"]:
            rb = u.get("runbook") or {}
            md += [f"## [IDENTIFIED-UNPROVEN] {u.get('vuln_class', '')}: {u.get('summary', '')}",
                   f"- Limitation: {u.get('limitation', '')}"]
            if any(rb.values()):
                md += ["- **Exploitation setup runbook:**",
                       f"  1. Infrastructure: {rb.get('infrastructure', '')}",
                       f"  2. Host files: {rb.get('host_files', '')}",
                       f"  3. Send: {rb.get('request', '')}",
                       f"  4. Watch for: {rb.get('callback', '')}"]
            elif u.get("manual_steps"):
                md += [f"- Manual verification: {u.get('manual_steps')}"]
            md += [""]
        try:
            from core.risk_assessment import build_risk_report
            risk = build_risk_report(self._evidence) if self._evidence is not None else {}
        except Exception as exc:
            risk = {"error": f"risk report unavailable: {type(exc).__name__}: {exc}"}
        return {"markdown": "\n".join(md),
                "json": {"target": self.target, "findings": f, "risk_assessment": risk}}

    # -- startup preflight health pills -----------------------------------

    def preflight(self, live: bool = False) -> Dict[str, Dict[str, Any]]:
        """Green/red status for the operator BEFORE a turn is burned. Network
        liveness only when live=True (off by default so it is instant/offline)."""
        import importlib.util
        import shutil
        pills: Dict[str, Dict[str, Any]] = {}
        orkey = bool(os.environ.get("OPENROUTER_API_KEY"))
        pills["openrouter"] = {"ok": orkey, "detail": "key set" if orkey else "no key",
                               "model": os.environ.get("OPENROUTER_MODEL", "")}
        if live and orkey:
            try:
                from core.services.llm_service import get_llm_service
                svc = get_llm_service(verbose=False, role="planner")
                pills["openrouter"]["ok"] = bool(svc and getattr(svc, "mode", None) == "openrouter"
                                                 and (svc.generate("Reply OK") or "").strip())
                pills["openrouter"]["detail"] = "serving" if pills["openrouter"]["ok"] else "key set, not serving"
            except Exception as exc:
                pills["openrouter"] = {"ok": False, "detail": f"not serving: {type(exc).__name__}"}
        pills["ollama"] = {"ok": bool(os.environ.get("OLLAMA_BASE_URL")),
                           "detail": os.environ.get("OLLAMA_MODEL", "")}
        pills["playwright"] = {"ok": importlib.util.find_spec("playwright") is not None,
                               "detail": "browser engines"}
        oob = os.environ.get("PENTEST_OOB_SERVER", "oast.pro")
        pills["oob"] = {"ok": bool(oob), "detail": oob}
        for binary in ("dalfox", "nuclei", "sqlmap", "ffuf"):
            path = shutil.which(binary)
            pills[binary] = {"ok": path is not None, "detail": path or "not on PATH"}
        return pills

    # -- session persistence + resume -------------------------------------

    @staticmethod
    def _session_path(session_id: str):
        from pathlib import Path
        return Path(".assessments") / session_id / "gui_state.json"

    def save(self, session_id: str) -> str:
        """Persist chat turns, variables, findings, and the traffic index under
        .assessments/<session_id>/ so a refresh / FastAPI restart doesn't wipe a hunt."""
        import json
        from pathlib import Path
        self.session_id = session_id
        p = self._session_path(session_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        events = list(self.events)[-2000:]
        state = {
            "session_id": session_id, "target": self.target,
            "variables": self.get_variables(),
            "events": events,
            "traffic": list(self._traffic),
            "findings": self.findings(),
            "config": self.config, "degraded": self.degraded,
        }
        Path(p).write_text(json.dumps(state, default=str, indent=1), encoding="utf-8")
        self._emit("session_saved", session_id=session_id)
        return str(p)

    def load(self, session_id: str) -> Dict[str, Any]:
        import json
        p = self._session_path(session_id)
        state = json.loads(p.read_text(encoding="utf-8"))
        self.session_id = session_id
        self.target = state.get("target")
        self.config.update(state.get("config") or {})
        self.degraded = bool(state.get("degraded"))
        with self._lock:
            for e in state.get("events", []):
                self.events.append(e)
                self._evseq = max(self._evseq, int(e.get("seq", 0)))
        self._unproven_items = list((state.get("findings") or {}).get("identified_unproven", []))
        for t in state.get("traffic", []):
            self._traffic.append(t)
        # BUG 8a: restore proven findings into the EvidenceStore so the panel/export
        # and run_tool work after a resume (reconstructed as Finding objects).
        if self._evidence is not None:
            try:
                from core.investigation import Finding
                for p in (state.get("findings") or {}).get("proven", []):
                    sev = p.get("severity") if p.get("severity") in ("info", "low", "medium", "high", "critical") else "medium"
                    f = Finding(hypothesis_id="resumed", observation_ids=[], validation_ids=[],
                                title=p.get("title") or "", description=p.get("title") or "",
                                severity=sev, affected_target=p.get("affected_target", ""),
                                evidence_summary=p.get("evidence", ""),
                                reproducible_steps=p.get("repro") or [], strength="proven")
                    self._evidence.findings[f.finding_id] = f
            except Exception:
                pass
        v = state.get("variables") or {}
        if self._evidence is not None and (v.get("cookies") or v.get("headers")):
            self._evidence.set_session_auth(cookies=v.get("cookies"), headers=v.get("headers"))
        if v.get("oob_server"):
            os.environ["PENTEST_OOB_SERVER"] = v["oob_server"]
        return state

    @staticmethod
    def list_sessions() -> List[str]:
        from pathlib import Path
        base = Path(".assessments")
        if not base.exists():
            return []
        return sorted(d.name for d in base.iterdir() if (d / "gui_state.json").exists())
