"""
core/assistant_loop.py

FREE-REASONING, HUMAN-IN-THE-LOOP COPILOT (assistant mode).

The operator-authorized architecture pivot (2026-12-06, see work.md): instead of
the rigid single-JSON, one-action-per-step, phase-gated planner
(core/ai_planner.py -- kept intact behind --legacy-planner), the active CLI
drives a PentestGPT/ARTEX-style copilot. The model reasons FREELY in natural
language, chooses its own tests/tools/payloads, requests knowledge ON DEMAND, and
iterates on real tool output until it PROVES a vuln with objective evidence or
honestly records it as identified-unproven with manual verification steps.

SAFETY IS UNCHANGED -- every execution still routes through the SAME gated path:
  * Scope validation + core/egress_proxy.py allowlist + blast-radius/rate/timeout
    caps + script_runner sandbox, all inside CommandExecutor.execute_action
    (the agent's self.executor). Assistant mode adds NO new way to reach the
    network or the filesystem.
  * Blind-lab scrubbing (agent._blind / _scrub_lab_markers) still runs on every
    observation before the model sees it.
  * Confirmation rigor is unchanged: a finding is PROVEN only via the SAME
    agent._confirmation_strength() check (engines trusted; a model-authored
    claim needs concrete corroborating content, not a bare diff).
  * On a REAL target the executor still demands interactive Tier-2 approval; on a
    LAB (engagement_kind="lab") observational/probe actions run without per-step
    TTY prompts. run_target.py's refusal of lab auto-approve flags is untouched.

What assistant mode deliberately RELAXES (operator-authorized, documented in
work.md MUST-PRESERVE): the suspicion-before-firing CATALOG lock, the
one-action-per-step registry lock, and phase-gating. The typed engines are
available on demand, never mandatory. The executor's gates still fire.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

# Engine/tool action_ids the forgiving extractor recognizes from prose (the
# registry's Gate 1 remains authoritative -- an unknown id is simply rejected
# there, never smuggled past the gate).
_KNOWN_ENGINES = (
    "xxe_probe", "ssrf_probe", "browser_exec", "race_probe", "raw_http",
    "http_probe", "browser_probe", "recon_scan", "self_script",
    "sqli_probe", "xss_probe", "idor_probe", "dir_brute", "param_fuzz",
    "header_analysis", "endpoint_discovery", "nuclei_template",
)

_ASSISTANT_SYSTEM_PROMPT = """\
You are an expert offensive-security copilot assisting an AUTHORIZED assessment of ONE scoped target.
Reason like a human researcher IN PLAIN LANGUAGE -- model the app, find the fragile assumption, form a
specific hypothesis, design a control-vs-attack test, and CONFIRM with objective evidence. You are NOT
restricted to a catalog of vuln classes and you are NOT forced into a fixed output schema.

HOW TO ACT:
- Think out loud freely. When you want to DO something, emit ONE fenced ```tool block with a compact JSON
  object. Prose outside the block is fine and shown to the operator.
- Available tools (request any on demand; none is mandatory):
    {"action":"<engine>", ...params}   run a typed engine. Engines: xxe_probe, ssrf_probe (set
        "oob":true for blind SSRF/XXE with no in-band marker), raw_http, race_probe, browser_exec,
        http_probe, browser_probe, recon_scan, self_script (author your own Python probe as "code").
    {"action":"knowledge_lookup","topic":"<what you want>"}   pull methodology/payloads from the
        knowledge base (RAG + YAML playbooks) ONLY when you decide you need it.
    {"action":"record_finding","vuln_class":..,"severity":..,"summary":..,"evidence":"<objective proof,
        quoted>","affected_target":..,"curl":"<working reproduction>"}   promote a PROVEN vuln. The
        framework independently re-checks the evidence and will DOWNGRADE a bare differential to a lead.
    {"action":"record_unproven","vuln_class":..,"summary":..,"limitation":"<why the tool could not
        verify it>","manual_steps":"<fallback by-hand steps>", and when you cannot auto-prove but judge
        the vuln LIKELY, ALSO give a complete EXPLOITATION SETUP RUNBOOK:
        "infrastructure":"<listeners/servers to stand up, with exact commands, e.g. interactsh-client /
        a public HTTP server / netcat>", "host_files":"<exact file content(s) to host, e.g. the full
        malicious .dtd>", "request":"<the exact request/payload to send to the target>",
        "callback":"<the precise callback/evidence that confirms the bug>"}   -- so the operator can
        stand up the setup and verify by hand.
    {"action":"ask_operator","question":"<question>"}   ask the human and wait.
- ALWAYS prove impact or state the limitation. NEVER fabricate or inflate a finding. A confirmed signal
  with no concrete evidence is a lead, not a solved finding.
- When you have proven the target's vulnerability (or exhausted your approaches), say so and stop.
"""


@dataclass
class AssistantAction:
    kind: str                       # engine | knowledge_lookup | record_finding | record_unproven | ask_operator
    action_id: Optional[str] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    topic: Optional[str] = None
    payload: Dict[str, Any] = field(default_factory=dict)
    question: Optional[str] = None


_FENCE_RE = re.compile(r"```(?:tool|action|json)?\s*\n?(\{.*?\})\s*\n?```", re.DOTALL | re.IGNORECASE)
_HTTP_FENCE_RE = re.compile(r"```http\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_LOOKUP_PROSE_RE = re.compile(r"(?:knowledge_lookup|retrieve|lookup)\s*\(\s*[\"']([^\"']{2,120})[\"']\s*\)",
                              re.IGNORECASE)
_CURL_RE = re.compile(r"\bcurl\s+(?:-[A-Za-z]\S*\s+|--\S+\s+)*[\"']?(https?://[^\s\"']+)", re.IGNORECASE)


def extract_actions(text: str) -> List[AssistantAction]:
    """FORGIVING extraction: a fenced ```tool JSON block is the primary convention,
    with fallbacks to a ```http block, a knowledge_lookup("x")/retrieve("x") prose
    call, and a bare `curl <url>` in prose. Never raises -- unrecognized prose
    yields an empty list (the loop treats that as 'no runnable action')."""
    if not text:
        return []
    out: List[AssistantAction] = []

    # 1. Fenced JSON tool/action blocks (primary).
    for m in _FENCE_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        act = (obj.get("action") or obj.get("action_id") or obj.get("decision") or "").strip()
        if act == "knowledge_lookup":
            topic = str(obj.get("topic") or obj.get("query") or "").strip()
            if topic:
                out.append(AssistantAction(kind="knowledge_lookup", topic=topic))
        elif act == "record_finding":
            out.append(AssistantAction(kind="record_finding", payload=obj))
        elif act in ("record_unproven", "identified_unproven"):
            out.append(AssistantAction(kind="record_unproven", payload=obj))
        elif act == "ask_operator":
            out.append(AssistantAction(kind="ask_operator", question=str(obj.get("question") or "").strip()))
        elif act in _KNOWN_ENGINES or act == "propose_action":
            aid = act if act in _KNOWN_ENGINES else str(obj.get("action_id") or "").strip()
            params = {k: v for k, v in obj.items()
                      if k not in ("action", "action_id", "decision", "rationale")}
            if aid:
                out.append(AssistantAction(kind="engine", action_id=aid, parameters=params))

    if out:
        return out

    # 2. ```http block -> raw_http.
    mh = _HTTP_FENCE_RE.search(text)
    if mh:
        return [AssistantAction(kind="engine", action_id="raw_http",
                                parameters={"payload_raw": mh.group(1).strip(),
                                            "hypothesis": "operator/model raw HTTP request"})]

    # 3. knowledge_lookup("x") / retrieve("x") prose.
    ml = _LOOKUP_PROSE_RE.search(text)
    if ml:
        return [AssistantAction(kind="knowledge_lookup", topic=ml.group(1).strip())]

    # 4. bare `curl <url>` in prose -> http_probe on that URL.
    mc = _CURL_RE.search(text)
    if mc:
        return [AssistantAction(kind="engine", action_id="http_probe",
                                parameters={"target": mc.group(1).strip()})]

    return []


# ---------------------------------------------------------------------------
# OPERATOR CONTROL SURFACE (Part 9): explicit /commands AND natural language map
# to the SAME intents. MANUAL (operator drives step by step) vs AUTONOMOUS (the
# hunt runs itself). SAFETY is unchanged -- a /run still routes through the gated
# executor; it is NOT a bypass.
# ---------------------------------------------------------------------------

# Friendly tool name -> registry action_id.
_TOOL_ALIASES = {
    "recon": "recon_scan", "recon_scan": "recon_scan", "scan": "recon_scan",
    "dalfox": "dalfox_scan", "nuclei": "nuclei_scan", "sqlmap": "sqli_deep_scan",
    "xxe": "xxe_probe", "xxe_probe": "xxe_probe", "ssrf": "ssrf_probe", "ssrf_probe": "ssrf_probe",
    "race": "race_probe", "race_probe": "race_probe", "xss": "xss_probe", "xss_probe": "xss_probe",
    "sqli": "sqli_probe", "sqli_probe": "sqli_probe", "idor": "idor_probe", "idor_probe": "idor_probe",
    "browser": "browser_probe", "browser_probe": "browser_probe", "browser_exec": "browser_exec",
    "http": "http_probe", "http_probe": "http_probe", "raw": "raw_http", "raw_http": "raw_http",
    "crawl": "browser_probe", "endpoints": "endpoint_discovery", "endpoint_discovery": "endpoint_discovery",
    "dir": "dir_brute", "dir_brute": "dir_brute", "fuzz": "param_fuzz", "param_fuzz": "param_fuzz",
    "headers": "header_analysis", "self_script": "self_script",
}
_HUNT_CLASSES = {"idor", "xxe", "race", "xss", "ssrf", "access-control", "info-disclosure",
                 "sqli", "lfi", "open-redirect", "ssti", "smuggling", "auth"}


@dataclass
class OperatorCommand:
    intent: str                     # auto | manual | run | hunt | focus | stop | status | confirm | chat
    tool: Optional[str] = None
    args: str = ""
    cls: Optional[str] = None
    target: Optional[str] = None
    text: str = ""


def parse_operator_command(text: str) -> OperatorCommand:
    """Map an operator line -- a /slash command OR a natural-language equivalent --
    to one intent. Never raises; unknown input becomes a free-form 'chat' turn."""
    raw = (text or "").strip()
    low = raw.lower()
    if not raw:
        return OperatorCommand(intent="chat", text=raw)

    # Explicit slash commands.
    if raw.startswith("/"):
        parts = raw[1:].split(None, 1)
        cmd = parts[0].lower() if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""
        if cmd in ("auto", "autonomous", "go"):
            return OperatorCommand(intent="auto", text=raw)
        if cmd in ("manual", "pause", "wait"):
            return OperatorCommand(intent="manual", text=raw)
        if cmd == "stop":
            return OperatorCommand(intent="stop", text=raw)
        if cmd == "status":
            return OperatorCommand(intent="status", text=raw)
        if cmd == "confirm":
            return OperatorCommand(intent="confirm", args=rest, text=raw)
        if cmd == "run":
            rp = rest.split(None, 1)
            tool = _TOOL_ALIASES.get(rp[0].lower()) if rp else None
            return OperatorCommand(intent="run", tool=tool or (rp[0] if rp else None),
                                   args=(rp[1] if len(rp) > 1 else ""), text=raw)
        if cmd == "hunt":
            return OperatorCommand(intent="hunt", cls=(rest.split() or [""])[0].lower() or None, text=raw)
        if cmd == "focus":
            return OperatorCommand(intent="focus", target=rest or None, text=raw)
        # Unknown slash -> chat.
        return OperatorCommand(intent="chat", text=raw)

    # Natural language.
    if low in ("stop", "halt", "abort"):
        return OperatorCommand(intent="stop", text=raw)
    if low in ("status", "where are we", "what's the status", "whats the status"):
        return OperatorCommand(intent="status", text=raw)
    if any(p in low for p in ("confirmed", "i verified", "it worked", "verified it")):
        return OperatorCommand(intent="confirm", text=raw)
    if any(p in low for p in ("manual", "wait for", "step by step", "one at a time", "stop auto")):
        return OperatorCommand(intent="manual", text=raw)
    # "hunt <class>" / "focus on <class> autonomously"
    for cls in _HUNT_CLASSES:
        if ("hunt" in low or "autonomous" in low or "on your own" in low) and cls in low:
            return OperatorCommand(intent="hunt", cls=cls, text=raw)
    if any(p in low for p in ("autonomous", "on your own", "find bugs", "go hunt", "hunt bugs", "take over")):
        return OperatorCommand(intent="auto", text=raw)
    # "focus on /endpoint" or "focus on the X param"
    mfocus = re.search(r"focus(?:\s+on)?\s+(\S+)", low)
    if mfocus and (mfocus.group(1).startswith("/") or "param" in low or "endpoint" in low):
        tgt = re.search(r"focus(?:\s+on)?\s+(.+)", raw, re.IGNORECASE)
        return OperatorCommand(intent="focus", target=(tgt.group(1).strip() if tgt else mfocus.group(1)), text=raw)
    # "run/use/just do <tool>"
    if any(v in low for v in ("run ", "use ", "just do ", "do ", "start with ")):
        for alias, aid in _TOOL_ALIASES.items():
            if re.search(rf"\b{re.escape(alias)}\b", low):
                # crude arg grab: anything after the tool word
                m = re.search(rf"\b{re.escape(alias)}\b\s+(.*)", low)
                return OperatorCommand(intent="run", tool=aid, args=(m.group(1).strip() if m else ""), text=raw)
    return OperatorCommand(intent="chat", text=raw)


class AssistantLoop:
    """Drives the free-reasoning copilot over a target, reusing the agent's gated
    executor, blind scrub, and confirmation rigor."""

    IDLE_PAUSE_TURNS = 2
    _TRANSCRIPT_CHARS = 9000

    def __init__(self, agent, registry, chat_assistant, advisor=None,
                 max_steps: int = 25, operator_io: Optional[Callable[[str], Optional[str]]] = None,
                 start_mode: str = "manual", evidence_store: Any = None,
                 event_emitter: Optional[Callable[..., Any]] = None,
                 stop_check: Optional[Callable[[], bool]] = None):
        self.agent = agent
        self.registry = registry
        self.chat = chat_assistant
        self.max_steps = max_steps
        self.operator_io = operator_io            # callable(prompt_text) -> operator reply or None
        self._advisor = advisor
        self._transcript: List[str] = []
        self._proven = 0
        self._leads = 0
        self._unproven: List[Dict[str, Any]] = []
        self._obs_count = 0
        # Operator control surface (Part 9). Default MANUAL on start; the operator
        # flips to AUTONOMOUS at will. A headless run (no operator_io) starts
        # autonomous so unattended benchmarks still proceed.
        self.mode = "autonomous" if (operator_io is None and start_mode == "manual") else start_mode
        self.focus: Optional[str] = None          # endpoint/param the operator pinned
        self.hunt_class: Optional[str] = None      # vuln class the autonomous loop focuses on
        # GUI remediation: write findings LIVE to the shared EvidenceStore + emit
        # events so the cockpit's findings panel/export update mid-hunt (BUG 3);
        # stop_check lets STOP NOW exit the loop cleanly at the top of each turn
        # (BUG 1); the turn counter tags live traffic (BUG 5).
        self._evidence = evidence_store
        self._event = event_emitter or (lambda *a, **k: None)
        self._stop_check = stop_check or (lambda: False)
        self._turn = 0

    # -- knowledge (on demand) --------------------------------------------

    def _advisor_obj(self):
        if self._advisor is not None:
            return self._advisor
        try:
            from core.technique_advisor import get_technique_advisor
            self._advisor = get_technique_advisor()
        except Exception:
            self._advisor = False
        return self._advisor or None

    def _serve_knowledge(self, topic: str) -> str:
        adv = self._advisor_obj()
        if adv is None:
            return f"[knowledge_lookup '{topic}': knowledge base unavailable]"
        try:
            text = adv.advise(topic) or ""
        except Exception as exc:
            return f"[knowledge_lookup '{topic}': retrieval error {type(exc).__name__}]"
        return (f"[knowledge for '{topic}']\n{text}" if text.strip()
                else f"[knowledge_lookup '{topic}': no matching methodology found]")

    # -- prompt -----------------------------------------------------------

    def _build_prompt(self, target: str) -> str:
        tail = "\n".join(self._transcript)[-self._TRANSCRIPT_CHARS:]
        proven_note = (f"\nPROVEN so far: {self._proven}. " if self._proven else "")
        directives = []
        if self.hunt_class:
            directives.append(f"OPERATOR DIRECTIVE: focus this hunt on the {self.hunt_class} vuln class.")
        if self.focus:
            directives.append(f"OPERATOR FOCUS: concentrate on endpoint/param '{self.focus}'.")
        dblock = ("\n".join(directives) + "\n\n") if directives else ""
        return (
            f"AUTHORIZED TARGET (scope-locked): {target}\n"
            f"Findings proven: {self._proven} | leads: {self._leads} | identified-unproven: {len(self._unproven)}."
            f"{proven_note}\n\n"
            f"{dblock}"
            f"=== ASSESSMENT TRANSCRIPT (your prior reasoning + real tool results) ===\n"
            f"{tail or '(nothing yet -- start by modeling the target)'}\n\n"
            f"Decide your next move. Emit exactly one ```tool block, or ask_operator, or state you are done."
        )

    # -- execution (through the gated executor) ---------------------------

    def _run_engine(self, action: AssistantAction) -> str:
        from core.action_contract import AIActionProposal, is_dynamic_probe, endpoint_scope_key
        params = dict(action.parameters or {})
        target = params.get("target") or getattr(self.agent.scope, "target", "") or ""
        proposal = AIActionProposal(
            decision="propose_action", action_id=action.action_id,
            target=target, parameters=params, rationale="assistant-mode copilot test",
        )
        try:
            exec_result = self.agent.executor.execute_action(
                proposal=proposal, registry=self.registry, scope=self.agent.scope,
                execution_history=self.agent.session_mgr.state.get("autonomous_execution_history", []),
                mode=self.agent.mode,
            )
        except Exception as exc:
            return f"[{action.action_id} harness error: {type(exc).__name__}: {exc}]"

        status = exec_result.get("status", "unknown")
        # Record history entry (same shape the legacy loop + trajectory writers use).
        try:
            scope_key = (endpoint_scope_key(action.action_id, target, params)
                         if is_dynamic_probe(action.action_id) else None)
        except Exception:
            scope_key = None
        entry = {
            "action_id": action.action_id, "status": status,
            "endpoint_scope": scope_key,
            "rejection_reason": exec_result.get("rejection_reason"),
            "results": self.agent._history_results_for_store(exec_result.get("results", []))
            if hasattr(self.agent, "_history_results_for_store") else exec_result.get("results", []),
        }
        self.agent.session_mgr.append_autonomous_history(entry)

        if status != "success":
            return (f"[{action.action_id} -> {status}] "
                    f"{exec_result.get('rejection_reason') or exec_result.get('rejection_category') or ''}")

        # Build + scrub observations (blind-lab boundary preserved).
        pieces = []
        for res in exec_result.get("results", []):
            stdout = res.get("stdout", "") or ""
            stderr = res.get("stderr", "") or ""
            if getattr(self.agent, "_blind", False):
                stdout = self.agent._scrub_lab_markers(stdout)
                stderr = self.agent._scrub_lab_markers(stderr)
            self._obs_count += 1
            snippet = (stdout or stderr)[:1500]
            pieces.append(snippet)
        return f"[{action.action_id} -> success]\n" + "\n".join(p for p in pieces if p)

    # -- findings ---------------------------------------------------------

    def _store_finding(self, *, strength: str, vuln_class: str, title: str, severity: str,
                       evidence: str, repro: Any = None, affected: str = "",
                       runbook: Optional[Dict[str, Any]] = None) -> None:
        """BUG 3: write the finding to the shared EvidenceStore AND emit a live
        'finding' event, so the cockpit panel + export update mid-hunt."""
        reps = repro if isinstance(repro, list) else ([str(repro)] if repro else [])
        self._event("finding", strength=strength, vuln_class=vuln_class, title=title,
                    severity=severity, evidence=str(evidence)[:1000], repro=reps, runbook=runbook)
        if self._evidence is None:
            return
        try:
            from core.investigation import Finding
            sev = severity if severity in ("info", "low", "medium", "high", "critical") else "medium"
            f = Finding(hypothesis_id="gui-assistant", observation_ids=[], validation_ids=[],
                        title=title or vuln_class or "finding", description=title or "",
                        severity=sev, affected_target=affected or (self.focus or ""),
                        evidence_summary=str(evidence)[:2000], reproducible_steps=reps, strength=strength)
            self._evidence.findings[f.finding_id] = f
        except Exception:
            pass

    def _record_finding(self, payload: Dict[str, Any]) -> str:
        vuln_class = str(payload.get("vuln_class") or "")
        evidence = str(payload.get("evidence") or "")
        summary = str(payload.get("summary") or f"{vuln_class} finding")
        repro = payload.get("curl") or payload.get("repro")
        # The model's claim is scrutinised exactly like a self_script's (model-authored):
        # a bare status/length differential is a LEAD; concrete content / engine verdict is PROVEN.
        source = str(payload.get("source") or "self_script")
        sig = {"confirmed": True, "vuln_class": vuln_class, "severity": payload.get("severity", "medium"),
               "summary": summary, "evidence": evidence}
        try:
            strength, why = self.agent._confirmation_strength(source, sig)
        except Exception:
            strength, why = "lead", "confirmation check unavailable"
        sev = str(payload.get("severity") or "medium")
        if strength == "proven":
            self._proven += 1
            self._store_finding(strength="proven", vuln_class=vuln_class, title=summary, severity=sev,
                                evidence=evidence, repro=repro, affected=str(payload.get("affected_target") or ""))
            return (f"[FINDING RECORDED -- PROVEN] {vuln_class}: {summary}\n"
                    f"  evidence: {evidence[:300]}\n  repro: {repro or '(none given)'}")
        self._leads += 1
        self._store_finding(strength="lead", vuln_class=vuln_class, title=summary, severity=sev,
                            evidence=evidence, repro=repro)
        return (f"[finding kept as LEAD, not proven: {why}] {vuln_class}: {summary}. "
                f"Capture concrete corroborating content (extracted data / reflected marker / error "
                f"signature / OOB interaction) or use record_unproven with manual steps.")

    def _record_unproven(self, payload: Dict[str, Any]) -> str:
        # Part 10: a GUIDED-EXPLOITATION RUNBOOK when the tool can't auto-prove but
        # judges the vuln likely -- infra to stand up, file(s) to host, request to
        # send, callback to watch -- so the operator can confirm by hand.
        runbook = {
            "infrastructure": str(payload.get("infrastructure") or payload.get("infra") or ""),
            "host_files": str(payload.get("host_files") or payload.get("files") or ""),
            "request": str(payload.get("request") or payload.get("payload") or ""),
            "callback": str(payload.get("callback") or payload.get("watch_for") or ""),
        }
        item = {
            "vuln_class": str(payload.get("vuln_class") or ""),
            "summary": str(payload.get("summary") or ""),
            "limitation": str(payload.get("limitation") or "(not stated)"),
            "manual_steps": str(payload.get("manual_steps") or payload.get("manual_verification") or ""),
            "runbook": runbook,
            "operator_confirmed": False,
        }
        self._unproven.append(item)
        self._event("finding", strength="identified-unproven", vuln_class=item["vuln_class"],
                    title=item["summary"], severity="info", evidence=item["limitation"], runbook=runbook)
        idx = len(self._unproven)
        lines = [f"[IDENTIFIED-UNPROVEN #{idx} -- follow these steps to confirm] "
                 f"{item['vuln_class']}: {item['summary']}",
                 f"  LIMITATION: {item['limitation']}"]
        if any(runbook.values()):
            lines.append("  EXPLOITATION SETUP RUNBOOK:")
            if runbook["infrastructure"]:
                lines.append(f"   1) Infrastructure to stand up: {runbook['infrastructure']}")
            if runbook["host_files"]:
                lines.append(f"   2) Host these file(s): {runbook['host_files']}")
            if runbook["request"]:
                lines.append(f"   3) Send to the target: {runbook['request']}")
            if runbook["callback"]:
                lines.append(f"   4) Watch for (confirms the bug): {runbook['callback']}")
        elif item["manual_steps"]:
            lines.append(f"  MANUAL VERIFICATION: {item['manual_steps']}")
        lines.append(f"  (operator: run the setup, verify, then /confirm {idx} to record confirmation)")
        return "\n".join(lines)

    def _confirm_unproven(self, args: str) -> str:
        """Operator ran a runbook by hand and verified it -- record the confirmation
        (counted as proven-by-operator)."""
        items = [it for it in self._unproven if not it["operator_confirmed"]]
        if not items:
            return "[confirm: no open identified-unproven item to confirm]"
        target = None
        try:
            idx = int(str(args).strip()) - 1
            if 0 <= idx < len(self._unproven):
                target = self._unproven[idx]
        except (ValueError, TypeError):
            target = None
        if target is None:
            target = items[-1]      # most recent open runbook
        target["operator_confirmed"] = True
        self._proven += 1
        self._store_finding(strength="proven", vuln_class=target["vuln_class"],
                            title=target["summary"], severity="high",
                            evidence="operator-confirmed via the exploitation runbook",
                            runbook=target.get("runbook"))
        return (f"[OPERATOR-CONFIRMED -> PROVEN] {target['vuln_class']}: {target['summary']} "
                f"(verified by the operator via the runbook).")

    # -- operator chat ----------------------------------------------------

    def _ask_operator(self, prompt_text: str) -> Optional[str]:
        if self.operator_io is None:
            return None
        try:
            return self.operator_io(prompt_text)
        except Exception:
            return None

    def _status(self, target: str) -> str:
        return (f"[STATUS] mode={self.mode} | target={target}"
                f"{' | focus=' + self.focus if self.focus else ''}"
                f"{' | hunt=' + self.hunt_class if self.hunt_class else ''} | "
                f"proven={self._proven} leads={self._leads} unproven={len(self._unproven)}")

    def _dispatch_command(self, cmd: "OperatorCommand", target: str) -> str:
        """Apply one operator command. Returns a control token:
        'stop' | 'proven' | 'continue'. Shared by MANUAL turns and the AUTONOMOUS
        pause (so the operator can flip modes / steer mid-hunt)."""
        if cmd.intent == "stop":
            return "stop"
        if cmd.intent == "auto":
            self.mode = "autonomous"
            self._transcript.append("[operator] -> AUTONOMOUS")
            return "continue"
        if cmd.intent == "manual":
            self.mode = "manual"
            self._transcript.append("[operator] -> MANUAL")
            return "continue"
        if cmd.intent == "hunt":
            self.hunt_class = cmd.cls
            self.mode = "autonomous"
            self._transcript.append(f"[operator] hunt class = {cmd.cls}; -> AUTONOMOUS")
            return "continue"
        if cmd.intent == "focus":
            self.focus = cmd.target
            self._transcript.append(f"[operator] focus = {cmd.target}")
            return "continue"
        if cmd.intent == "status":
            line = self._status(target)
            self._transcript.append(line)
            if self.operator_io:
                print(line)
            return "continue"
        if cmd.intent == "confirm":
            self._transcript.append(self._confirm_unproven(cmd.args))
            return "continue"
        if cmd.intent == "run":
            if not cmd.tool:
                self._transcript.append(f"[operator /run] unknown tool in: {cmd.text!r}")
                return "continue"
            params: Dict[str, Any] = {"target": self.focus or target}
            action = AssistantAction(kind="engine", action_id=cmd.tool, parameters=params)
            self._transcript.append(f"[operator /run {cmd.tool} {cmd.args}]".rstrip())
            self._transcript.append(self._run_engine(action))
            return "continue"
        # chat: advisory model turn; in MANUAL we do NOT auto-execute -- we surface
        # the model's reasoning/suggestion and let the operator decide (/run, /auto).
        self._transcript.append(f"\n--- operator ---\n{cmd.text}")
        raw = self.chat.generate_raw(prompt=self._build_prompt(target), max_new_tokens=2048,
                                     system_prompt=_ASSISTANT_SYSTEM_PROMPT) or ""
        self._transcript.append(f"\n--- assistant (advisory) ---\n{raw.strip() or '(no content)'}")
        if extract_actions(raw):
            self._transcript.append("[manual mode: the assistant proposed an action -- "
                                    "type /run to execute it, or /auto to let it act on its own]")
        return "continue"

    def _autonomous_turn(self, target: str, idle: int) -> "tuple[Optional[str], int]":
        """One free-reasoning turn. Returns (terminal_status_or_None, new_idle)."""
        raw = self.chat.generate_raw(prompt=self._build_prompt(target), max_new_tokens=3072,
                                     system_prompt=_ASSISTANT_SYSTEM_PROMPT) or ""
        try:
            reasoning = getattr(self.chat._get_llm_router(), "last_reasoning", None)
        except Exception:
            reasoning = None
        self._transcript.append(f"\n--- turn (assistant) ---\n" + (raw.strip() or "(no content)"))
        if reasoning and reasoning.strip() and reasoning.strip() not in raw:
            self._transcript.append(f"[reasoning] {reasoning.strip()[:1200]}")

        actions = extract_actions(raw)
        asked = any(a.kind == "ask_operator" for a in actions)
        if not actions or asked:
            idle += 1
            q = next((a.question for a in actions if a.kind == "ask_operator" and a.question), None)
            if asked or idle >= self.IDLE_PAUSE_TURNS:
                reply = self._ask_operator(q or "No runnable action proposed. Steer me, paste a "
                                                "result, or a command (/run /auto /manual /stop):")
                if reply and reply.strip():
                    cmd = parse_operator_command(reply)
                    if cmd.intent in ("stop", "auto", "manual", "hunt", "focus", "status", "run", "confirm"):
                        tok = self._dispatch_command(cmd, target)
                        return (("operator_stopped" if tok == "stop" else None), 0)
                    self._transcript.append(f"\n--- operator ---\n{reply.strip()}")
                    return (None, 0)
                return ("idle_paused", idle)
            return (None, idle)

        idle = 0
        action = actions[0]
        if action.kind == "knowledge_lookup":
            self._transcript.append(self._serve_knowledge(action.topic))
        elif action.kind == "engine":
            self._transcript.append(self._run_engine(action))
        elif action.kind == "record_finding":
            self._transcript.append(self._record_finding(action.payload))
            if self._proven > 0:
                return ("proven", idle)
        elif action.kind == "record_unproven":
            self._transcript.append(self._record_unproven(action.payload))
        return (None, idle)

    # -- main loop --------------------------------------------------------

    def run(self, target: str) -> Dict[str, Any]:
        # Ensure a session exists so append_autonomous_history + the trajectory
        # writers work exactly as in the legacy loop.
        try:
            if not self.agent.session_mgr.active_session_name:
                import time as _t
                self.agent.session_mgr.create_session(
                    name=f"{self.agent.agent_type}_assistant_{int(_t.time())}",
                    scope=str(self.agent.scope.in_scope), target=self.agent.scope.target,
                    target_type=self.agent.agent_type, mode=self.agent.mode,
                )
                self.agent.session_mgr.save_scope(self.agent.scope)
        except Exception:
            pass

        idle = 0
        steps = 0
        status = "exhausted"
        self._transcript.append(f"TARGET: {target} | start mode: {self.mode}")
        while steps < self.max_steps:
            # BUG 1: STOP NOW exits cleanly at the top of every turn (manual OR
            # autonomous), before another LLM call or tool run is started.
            if self._stop_check():
                status = "stopped"
                break
            steps += 1
            self._turn = steps
            # BUG 5: tag the proxy's recorded traffic with the current turn.
            try:
                self.agent.executor.current_turn_id = str(steps)
            except Exception:
                pass
            if self.mode == "manual":
                # MANUAL: the operator drives step by step.
                reply = self._ask_operator(
                    f"MANUAL [{self.focus or 'no focus'}] > command "
                    f"(/auto /run <tool> /hunt <class> /focus <ep> /status /confirm /stop, or ask):")
                if reply is None:
                    # No operator available (headless) -> fall through to autonomous.
                    self.mode = "autonomous"
                    steps -= 1
                    continue
                if self._stop_check():     # a /api/stop sentinel may have unblocked the queue
                    status = "stopped"
                    break
                tok = self._dispatch_command(parse_operator_command(reply), target)
                if tok == "stop":
                    status = "operator_stopped"
                    break
                continue
            # AUTONOMOUS: the free-reasoning hunt runs itself.
            terminal, idle = self._autonomous_turn(target, idle)
            if terminal is not None:
                status = terminal
                break

        if steps >= self.max_steps and status == "exhausted":
            status = "max_steps_reached"

        findings_count = self._proven + self._leads + len(self._unproven)
        return {
            "status": status,
            "mode": "assistant",
            "final_control_mode": self.mode,
            "steps_run": steps,
            "findings_count": findings_count,
            "proven_findings": self._proven,
            "leads": self._leads,
            "identified_unproven": self._unproven,
            "observations_count": self._obs_count,
            "transcript": "\n".join(self._transcript),
        }
