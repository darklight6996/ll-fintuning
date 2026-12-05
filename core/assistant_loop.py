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
        verify it>","manual_steps":"<exact payload/commands for the operator to test by hand>"}   use
        this when you are confident of a vuln but hit a capability gap (e.g. no hosted DTD, engine limit).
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


class AssistantLoop:
    """Drives the free-reasoning copilot over a target, reusing the agent's gated
    executor, blind scrub, and confirmation rigor."""

    IDLE_PAUSE_TURNS = 2
    _TRANSCRIPT_CHARS = 9000

    def __init__(self, agent, registry, chat_assistant, advisor=None,
                 max_steps: int = 25, operator_io: Optional[Callable[[str], Optional[str]]] = None):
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
        return (
            f"AUTHORIZED TARGET (scope-locked): {target}\n"
            f"Findings proven: {self._proven} | leads: {self._leads} | identified-unproven: {len(self._unproven)}."
            f"{proven_note}\n\n"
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

    def _record_finding(self, payload: Dict[str, Any]) -> str:
        vuln_class = str(payload.get("vuln_class") or "")
        evidence = str(payload.get("evidence") or "")
        summary = str(payload.get("summary") or f"{vuln_class} finding")
        # The model's claim is scrutinised exactly like a self_script's (model-authored):
        # a bare status/length differential is a LEAD; concrete content / engine verdict is PROVEN.
        source = str(payload.get("source") or "self_script")
        sig = {"confirmed": True, "vuln_class": vuln_class, "severity": payload.get("severity", "medium"),
               "summary": summary, "evidence": evidence}
        try:
            strength, why = self.agent._confirmation_strength(source, sig)
        except Exception:
            strength, why = "lead", "confirmation check unavailable"
        if strength == "proven":
            self._proven += 1
            return (f"[FINDING RECORDED -- PROVEN] {vuln_class}: {summary}\n"
                    f"  evidence: {evidence[:300]}\n  repro: {payload.get('curl') or payload.get('repro') or '(none given)'}")
        self._leads += 1
        return (f"[finding kept as LEAD, not proven: {why}] {vuln_class}: {summary}. "
                f"Capture concrete corroborating content (extracted data / reflected marker / error "
                f"signature / OOB interaction) or use record_unproven with manual steps.")

    def _record_unproven(self, payload: Dict[str, Any]) -> str:
        item = {
            "vuln_class": str(payload.get("vuln_class") or ""),
            "summary": str(payload.get("summary") or ""),
            "limitation": str(payload.get("limitation") or "(not stated)"),
            "manual_steps": str(payload.get("manual_steps") or payload.get("manual_verification") or "(not stated)"),
        }
        self._unproven.append(item)
        return (f"[IDENTIFIED-UNPROVEN] {item['vuln_class']}: {item['summary']}\n"
                f"  limitation: {item['limitation']}\n  manual verification: {item['manual_steps']}")

    # -- operator chat ----------------------------------------------------

    def _ask_operator(self, prompt_text: str) -> Optional[str]:
        if self.operator_io is None:
            return None
        try:
            return self.operator_io(prompt_text)
        except Exception:
            return None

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
        self._transcript.append(f"TARGET: {target}")
        while steps < self.max_steps:
            steps += 1
            raw = self.chat.generate_raw(
                prompt=self._build_prompt(target), max_new_tokens=3072,
                system_prompt=_ASSISTANT_SYSTEM_PROMPT,
            ) or ""
            # Reasoning tokens (if the backend exposed them) are shown too.
            try:
                reasoning = getattr(self.chat._get_llm_router(), "last_reasoning", None)
            except Exception:
                reasoning = None
            self._transcript.append(f"\n--- turn {steps} (assistant) ---\n" + (raw.strip() or "(no content)"))
            if reasoning and reasoning.strip() and reasoning.strip() not in raw:
                self._transcript.append(f"[reasoning] {reasoning.strip()[:1200]}")

            actions = extract_actions(raw)
            asked = any(a.kind == "ask_operator" for a in actions)

            if not actions or asked:
                idle += 1
                q = next((a.question for a in actions if a.kind == "ask_operator" and a.question), None)
                if asked or idle >= self.IDLE_PAUSE_TURNS:
                    # Pause and hand control to the operator instead of spinning API calls.
                    reply = self._ask_operator(q or "No runnable action proposed. How should I proceed "
                                                     "(steer / paste a result / 'stop')?")
                    if reply and reply.strip():
                        if reply.strip().lower() in ("stop", "quit", "done", "exit"):
                            status = "operator_stopped"
                            break
                        self._transcript.append(f"\n--- operator ---\n{reply.strip()}")
                        idle = 0
                        continue
                    status = "idle_paused"
                    break
                continue

            idle = 0
            action = actions[0]        # one move per turn (reviewable copilot cadence)
            if action.kind == "knowledge_lookup":
                self._transcript.append(self._serve_knowledge(action.topic))
            elif action.kind == "engine":
                self._transcript.append(self._run_engine(action))
            elif action.kind == "record_finding":
                self._transcript.append(self._record_finding(action.payload))
                if self._proven > 0:
                    status = "proven"
                    break
            elif action.kind == "record_unproven":
                self._transcript.append(self._record_unproven(action.payload))

        if steps >= self.max_steps and status == "exhausted":
            status = "max_steps_reached"

        findings_count = self._proven + self._leads + len(self._unproven)
        return {
            "status": status,
            "mode": "assistant",
            "steps_run": steps,
            "findings_count": findings_count,
            "proven_findings": self._proven,
            "leads": self._leads,
            "identified_unproven": self._unproven,
            "observations_count": self._obs_count,
            "transcript": "\n".join(self._transcript),
        }
