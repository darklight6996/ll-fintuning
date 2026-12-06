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

    # -- event stream -----------------------------------------------------

    def _emit(self, etype: str, **data: Any) -> Dict[str, Any]:
        with self._lock:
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
        """Forwarded into each EgressProxy; re-emit a turn-tagged summary (full
        headers/body stay in the proxy ring buffer, fetched on expand)."""
        self._emit("traffic", **{k: entry.get(k) for k in
                                 ("seq", "turn_id", "kind", "method", "url", "host", "port", "status")})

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
