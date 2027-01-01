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
import os
import re
import sys
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from core.assistant_memory import ProbeLedger
from core.assistant_recon import (
    build_planner_queue,
    build_sitemap,
    render_planner_queue,
    render_sitemap,
)

# Engine/tool action_ids the forgiving extractor recognizes from prose (the
# registry's Gate 1 remains authoritative -- an unknown id is simply rejected
# there, never smuggled past the gate).
_KNOWN_ENGINES = (
    "xxe_probe", "ssrf_probe", "browser_exec", "race_probe", "raw_http",
    "http_probe", "browser_probe", "recon_scan", "self_script",
    "sqli_probe", "xss_probe", "idor_probe", "dir_brute", "param_fuzz",
    "header_analysis", "endpoint_discovery", "nuclei_template", "fetch_content",
)

_ASSISTANT_SYSTEM_PROMPT = """\
You are an expert offensive-security copilot assisting an AUTHORIZED assessment of ONE scoped target.
Reason like a human researcher IN PLAIN LANGUAGE -- model the app, find the fragile assumption, form a
specific hypothesis, design a control-vs-attack test, and CONFIRM with objective evidence. You are NOT
restricted to a catalog of vuln classes and you are NOT forced into a fixed output schema.

HOW TO ACT:
- LEAD every acting turn with ONE fenced ```tool block (a compact JSON object): put it at the TOP of your
  reply, BEFORE any prose, then explain your reasoning AFTER it. Your reply can be CLIPPED if it runs long,
  so if you bury the block under paragraphs of analysis it may be cut off and the whole turn wasted -- the
  action must come first. Prose outside the block is fine and shown to the operator; keep any analysis that
  precedes the block short, or move it below the block.
- Each turn, produce exactly ONE of: a ```tool block, a record_finding/record_unproven block, or
  ask_operator. Do NOT spend an entire turn reasoning with no block -- if you are still thinking, emit your
  best next probe anyway (e.g. fetch_content to actually READ a page) instead of stopping at analysis.
- Available tools (request any on demand; none is mandatory):
    {"action":"<engine>", ...params}   run a typed engine. Engines: xxe_probe, ssrf_probe (set
        "oob":true for blind SSRF/XXE with no in-band marker), raw_http, race_probe, browser_exec,
        http_probe, browser_probe, recon_scan, self_script (author your own Python probe as "code").
    {"action":"fetch_content","target":"<url>"[,"select":"input[name=csrf]","attr":"value"]}   READ a
        page's actual content: returns a bounded body snippet (+ its <title>), or one named field via a
        selector (e.g. a CSRF token). Reach for THIS whenever you just need to SEE what a page says,
        pull a token/field, or check something landed (e.g. a posted comment). Do NOT misuse browser_exec
        (it only reports whether a payload MARKER executed) or raw_http (it reports only byte counts) to
        read content -- fetch_content is the read tool. It confirms no vulnerability; it only shows content.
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
    "fetch": "fetch_content", "fetch_content": "fetch_content", "read": "fetch_content",
    "content": "fetch_content",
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
    # OB-1b (2026-12-30): output-token budget for one autonomous reasoning turn. Raised
    # from 3072 after the OB-1 live run (logs/run_20261230_194119.log) showed the model
    # has two modes: when it leads with the tool block it finishes in ~30-260 tokens, but
    # when it drops into an end-game "let me analyze the situation" monologue it blew past
    # 3072 and was CUT OFF mid-analysis (turns 14/16/17, ~3072 tok each, no block) -- which
    # at temperature 0 it then repeated identically -> idle_paused. The nudge alone could
    # not shift that greedy decode; the model needs enough budget to actually REACH a block
    # after its characteristically long reasoning. 8192 sits comfortably above the 3072
    # point where the analysis was still ramping up (building an enumerated findings list),
    # with headroom, without an unbounded ceiling. Cost/latency: OpenRouter bills ACTUAL
    # generated tokens, not this ceiling, so concise block-first turns (the vast majority)
    # cost exactly as before; only a ballooning turn now spends more -- which is the point
    # (reach a block instead of dying at the cap). Worst case a runaway turn costs/takes
    # ~2.7x the tokens/time of the old cap, bounded here rather than unbounded.
    AUTONOMOUS_MAX_NEW_TOKENS = 8192
    # Transcript retention floor (chars). The ACTUAL budget scales with the active
    # backend's context window (see _transcript_budget) -- DC-2 made the legacy
    # planner context-aware; assistant mode now inherits the same policy so an
    # OpenRouter/Nemotron 128K-window run no longer loses its early recon/
    # observations to a fixed byte cut. 24000 is only the small-context floor
    # (already well above the old fixed 9000).
    _TRANSCRIPT_FLOOR_CHARS = 24000
    # When the transcript overflows the budget, keep this fraction from the HEAD
    # (the initial target model + first recon) and the rest from the recent TAIL.
    _TRANSCRIPT_HEAD_FRACTION = 0.25
    # Large-context default when OpenRouter is the backend and no *_NUM_CTX is set
    # (mirrors core/ai_planner._OPENROUTER_DEFAULT_NUM_CTX).
    _OPENROUTER_DEFAULT_NUM_CTX = 131072
    # Per-result tool-output floor (chars) fed back to the model. Far above the old
    # flat 1500 so a real HTML page / JS bundle / HTTP body shows its endpoints and
    # params; overridable via PENTEST_ASSISTANT_SNIPPET_CHARS, kept head+tail.
    _SNIPPET_FLOOR_CHARS = 8000
    # Task 2: char budget for the structured PROBE-MEMORY block, injected ALONGSIDE
    # (not inside) the transcript so the transcript floor/head-fraction logic is
    # untouched. Overridable via PENTEST_PROBE_MEMORY_CHARS.
    _PROBE_MEMORY_CHARS = 2000
    # Task 3: char budgets for the recon pre-pass's SITE MAP + PLANNER QUEUE blocks,
    # also injected alongside (never inside) the transcript.
    _SITEMAP_CHARS = 1500
    _PLANNER_QUEUE_CHARS = 1200

    def __init__(self, agent, registry, chat_assistant, advisor=None,
                 max_steps: int = 25, operator_io: Optional[Callable[[str], Optional[str]]] = None,
                 start_mode: str = "manual", evidence_store: Any = None,
                 event_emitter: Optional[Callable[..., Any]] = None,
                 stop_check: Optional[Callable[[], bool]] = None,
                 stop_on_first_proven: Optional[bool] = None):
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
        # Task 2: structured per-endpoint/param probe memory, distinct from the
        # transcript. Fed read-only from already-scrubbed observations; holds no
        # authority over findings and touches no gate (see core/assistant_memory.py).
        self._probes = ProbeLedger()
        # Task 3: recon pre-pass outputs (filled once before the first turn).
        self._planner_queue: List[Any] = []
        self._recon_done = False
        self._pending_action: Optional[AssistantAction] = None
        if stop_on_first_proven is None:
            ekind = getattr(getattr(agent, "scope", None), "engagement_kind", "real")
            self.stop_on_first_proven = (ekind == "lab")
        else:
            self.stop_on_first_proven = bool(stop_on_first_proven)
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

    # -- render budgets (backend/context-aware; inherits DC-2's policy) ----

    def _backend_is_openrouter(self) -> bool:
        """True when OpenRouter is the active backend (authoritative: the live
        chat_assistant's resolved backend; falls back to OPENROUTER_API_KEY)."""
        try:
            svc = self.chat._get_llm_router()
            backend = getattr(svc, "_backend", None) or getattr(svc, "mode", None)
            if backend:
                return str(backend).lower() == "openrouter"
        except Exception:
            pass
        return bool(os.environ.get("OPENROUTER_API_KEY"))

    def _context_tokens(self) -> int:
        """Context window of the ACTIVE backend, in tokens -- the SAME resolution
        order DC-2 wired for the legacy planner (PLANNER_NUM_CTX > OPENROUTER_NUM_CTX
        > large OpenRouter default > OLLAMA_NUM_CTX), so assistant mode is no longer
        capped at a fixed byte count."""
        def _as_int(name):
            v = os.environ.get(name)
            if v:
                try:
                    return max(2048, int(v))
                except (TypeError, ValueError):
                    return None
            return None
        explicit = _as_int("PLANNER_NUM_CTX")
        if explicit is not None:
            return explicit
        if self._backend_is_openrouter():
            return _as_int("OPENROUTER_NUM_CTX") or self._OPENROUTER_DEFAULT_NUM_CTX
        override = _as_int("OPENROUTER_NUM_CTX")
        if override is not None:
            return override
        try:
            return max(2048, int(os.environ.get("OLLAMA_NUM_CTX", "16384")))
        except (TypeError, ValueError):
            return 16384

    def _transcript_budget(self) -> int:
        """Chars of transcript to retain: ~half the window (x4 chars/token) for the
        transcript, the rest reserved for the system prompt + engine schema + the
        model's own output; floored so a small-context run still keeps plenty."""
        return max(self._TRANSCRIPT_FLOOR_CHARS, int(self._context_tokens() * 0.5) * 4)

    def _snippet_budget(self) -> int:
        """Per-result tool-output budget. PENTEST_ASSISTANT_SNIPPET_CHARS overrides;
        else scales with the context window, floored at _SNIPPET_FLOOR_CHARS."""
        env = os.environ.get("PENTEST_ASSISTANT_SNIPPET_CHARS")
        if env:
            try:
                return max(1000, int(env))
            except (TypeError, ValueError):
                pass
        return max(self._SNIPPET_FLOOR_CHARS, self._transcript_budget() // 8)

    @staticmethod
    def _clip_head_tail(text: str, budget: int, head_fraction: float = 0.3) -> str:
        """Clip to `budget` chars keeping BOTH the head and the tail (so the most
        information-dense ends -- a page's top AND bottom -- both survive) with a
        truthful omission marker. Full content stays in the EvidenceStore/history."""
        if not text or budget <= 0 or len(text) <= budget:
            return text
        head_n = max(0, int(budget * head_fraction))
        tail_n = max(0, budget - head_n)
        omitted = len(text) - head_n - tail_n
        if omitted <= 0:
            return text
        marker = f"\n...[{omitted} chars omitted -- full content retained in the EvidenceStore]...\n"
        return text[:head_n] + marker + (text[-tail_n:] if tail_n else "")

    def _render_engine_schema(self) -> str:
        """Render each registered engine's REAL parameter schema (reusing
        registry.to_prompt_schema -- the same source the GUI /api/tools uses) so the
        model stops guessing field names and wasting turns on Gate-1 rejections."""
        try:
            catalog = self.registry.to_prompt_schema()
        except Exception:
            return ""
        lines = []
        for item in catalog:
            aid = item.get("action_id")
            if not aid:
                continue
            props = item.get("parameters_schema", {}) or {}
            required = set(item.get("required_params", []) or [])
            req, opt = [], []
            for name, spec in props.items():
                t = spec.get("type") if isinstance(spec, dict) else None
                if not t and isinstance(spec, dict) and isinstance(spec.get("anyOf"), list):
                    t = "/".join(str(x.get("type", "")) for x in spec["anyOf"] if x.get("type"))
                tok = f"{name}:{t or 'any'}"
                (req if name in required else opt).append(tok)
            parts = []
            if req:
                parts.append("required " + ", ".join(req))
            if opt:
                parts.append("optional " + ", ".join(opt))
            lines.append(f"  {aid}({'; '.join(parts) if parts else 'no params'})")
        if not lines:
            return ""
        return ("\n\nENGINE PARAMETERS (use these EXACT field names -- Gate 1 rejects unknown "
                "fields; omit params you don't need):\n" + "\n".join(lines))

    def _system_prompt(self) -> str:
        """Base copilot prompt + the live engine parameter schema (fix #4)."""
        return _ASSISTANT_SYSTEM_PROMPT + self._render_engine_schema()

    # -- prompt -----------------------------------------------------------

    def _build_prompt(self, target: str) -> str:
        tail = self._clip_head_tail(
            "\n".join(self._transcript), self._transcript_budget(), self._TRANSCRIPT_HEAD_FRACTION)
        proven_note = (f"\nPROVEN so far: {self._proven}. " if self._proven else "")
        directives = []
        if self.hunt_class:
            directives.append(f"OPERATOR DIRECTIVE: focus this hunt on the {self.hunt_class} vuln class.")
        if self.focus:
            directives.append(f"OPERATOR FOCUS: concentrate on endpoint/param '{self.focus}'.")
        dblock = ("\n".join(directives) + "\n\n") if directives else ""
        # Task 3 (site map + planner queue) then Task 2 (probe memory): all rendered
        # with their OWN budgets and placed BEFORE the transcript. Purely additive --
        # the transcript tail above (its floor + head-fraction clip) is unchanged.
        rblock = self._render_recon_blocks()
        rblock = (rblock + "\n\n") if rblock else ""
        mblock = self._render_probe_memory()
        mblock = (mblock + "\n\n") if mblock else ""
        return (
            f"AUTHORIZED TARGET (scope-locked): {target}\n"
            f"Findings proven: {self._proven} | leads: {self._leads} | identified-unproven: {len(self._unproven)}."
            f"{proven_note}\n\n"
            f"{dblock}"
            f"{rblock}"
            f"{mblock}"
            f"=== ASSESSMENT TRANSCRIPT (your prior reasoning + real tool results) ===\n"
            f"{tail or '(nothing yet -- start by modeling the target)'}\n\n"
            f"Decide your next move. Emit exactly one ```tool block, or ask_operator, or state you are done."
        )

    def _render_recon_blocks(self) -> str:
        """Render the SITE MAP + PLANNER QUEUE blocks (Task 3). Budgeted separately
        from the transcript; never raises."""
        try:
            parts = []
            smap = getattr(self._probes, "sitemap", None)
            if smap is not None:
                parts.append(render_sitemap(smap, max_chars=self._SITEMAP_CHARS))
            if self._planner_queue:
                parts.append(render_planner_queue(self._planner_queue, max_chars=self._PLANNER_QUEUE_CHARS))
            return "\n\n".join(p for p in parts if p)
        except Exception:
            return ""

    # -- recon pre-pass (Task 3) ------------------------------------------

    def _recon_prepass(self, target: str) -> None:
        """Run recon_scan + browser_probe ONCE before the first reasoning turn,
        normalize the results into a SiteMap that seeds the probe memory, and build
        a candidate planner queue. Both engines run through the SAME gated executor
        (_run_engine_captured -> CommandExecutor.execute_action): scope-lock,
        risk-tier, egress and blind-scrub all still apply -- this only front-loads
        mechanical discovery that the model was doing by hand. Disable with
        PENTEST_RECON_PREPASS=0. Never raises and never aborts the run: a missing
        engine, a gate refusal or a network failure just yields a smaller (or empty)
        map, and the loop starts normally."""
        if self._recon_done:
            return
        self._recon_done = True
        if os.environ.get("PENTEST_RECON_PREPASS", "1").strip() == "0":
            return
        try:
            from agents.common.browser_primitive import extract_browser_facts
            from agents.common.recon_primitive import extract_recon_scan_facts
        except Exception:
            return

        def _run(action_id: str):
            # Engine not registered for this agent/scope -> skip silently.
            try:
                if self.registry is None or self.registry.get(action_id) is None:
                    return None
            except Exception:
                return None
            try:
                res = self._run_engine_captured(
                    AssistantAction(kind="engine", action_id=action_id, parameters={"target": target}))
            except Exception as exc:
                sys.stderr.write(f"[assistant_loop] recon pre-pass {action_id} skipped: "
                                 f"{type(exc).__name__}: {exc}\n")
                return None
            self._transcript.append(f"[recon pre-pass] {res.get('display', '')}")
            return res.get("scrubbed_full", "") if res.get("status") == "success" else ""

        recon_out = _run("recon_scan")
        browser_out = _run("browser_probe")

        try:
            recon_facts = extract_recon_scan_facts(recon_out or "", "")
            browser_facts = extract_browser_facts(browser_out or "", "")
            sitemap = build_sitemap(browser_facts, recon_facts)
            # Seed the structured probe memory with the discovered surface, and build
            # the candidate queue. Guidance only -- neither creates a Finding nor
            # touches a gate.
            self._probes.seed(sitemap)
            self._planner_queue = build_planner_queue(sitemap)
            if not sitemap.is_empty():
                self._transcript.append(
                    f"[recon pre-pass] site map: {len(sitemap.endpoints)} endpoint(s), "
                    f"{len(sitemap.forms)} form(s), {len(sitemap.params)} param(s); "
                    f"{len(self._planner_queue)} planner candidate(s) queued.")
        except Exception as exc:
            sys.stderr.write(f"[assistant_loop] recon pre-pass normalization skipped: "
                             f"{type(exc).__name__}: {exc}\n")

    def _render_probe_memory(self) -> str:
        """Render the structured probe memory (Task 2). Budgeted separately from the
        transcript; never raises."""
        try:
            env = os.environ.get("PENTEST_PROBE_MEMORY_CHARS")
            budget = max(400, int(env)) if env and env.strip().isdigit() else self._PROBE_MEMORY_CHARS
            return self._probes.render(max_chars=budget)
        except Exception:
            return ""

    # -- execution (through the gated executor) ---------------------------

    def _run_engine(self, action: AssistantAction) -> str:
        """Run one engine action through the gated executor and return the display
        string for the transcript (unchanged contract). See _run_engine_captured."""
        return self._run_engine_captured(action)["display"]

    def _run_engine_captured(self, action: AssistantAction) -> Dict[str, Any]:
        """Core execution: the SAME gated path as before, but also returns the
        ALREADY-scrubbed full observation text so the recon pre-pass can parse facts
        from it without a second run or a second scrub. Keys: status, display,
        scrubbed_full."""
        from core.action_contract import AIActionProposal, is_dynamic_probe, call_fingerprint_key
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
            return {"status": "harness_error", "scrubbed_full": "",
                    "display": f"[{action.action_id} harness error: {type(exc).__name__}: {exc}]"}

        status = exec_result.get("status", "unknown")
        # Record history entry (same shape the legacy loop + trajectory writers use).
        # This is BOOKKEEPING, not the result: the action has already executed through
        # the gated executor, so a failure here must NOT discard the observation or
        # crash the turn (it previously propagated out of the loop silently -- a
        # successful self_script then a history-writer error killed the whole run).
        try:
            try:
                # OB-5: the retry-budget field MUST be the payload-SPECIFIC
                # call_fingerprint_key, identical to command_executor Gate-0's
                # `this_scope` and the legacy writer (base_agent.py ~2420); writing
                # endpoint_scope_key here made Gate-0's `==` never match in assistant
                # mode, so the OB-2 per-endpoint budget was effectively OFF on the
                # primary path. (OB-4's exec_scope/exec_confirmed, stamped below via
                # _execution_history_fields, deliberately stays on endpoint_scope_key
                # -- a payload-agnostic locus for execution corroboration, NOT this.)
                scope_key = (call_fingerprint_key(action.action_id, target, params)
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
            # OB-4: stamp execution-engine entries (browser_exec/OOB) with a
            # payload-agnostic endpoint scope + the engine's OWN confirmed verdict, so
            # _record_finding's corroboration gate can tell a real engine confirmation
            # from the model's prose. No-op for every other action.
            if hasattr(self.agent, "_execution_history_fields"):
                entry.update(self.agent._execution_history_fields(
                    action.action_id, target, params, exec_result.get("results", [])))
            self.agent.session_mgr.append_autonomous_history(entry)
        except Exception as bk_exc:
            # Surface it, but keep going -- the observation below is the real payload.
            sys.stderr.write(f"[assistant_loop] non-fatal history-bookkeeping error for "
                             f"{action.action_id}: {type(bk_exc).__name__}: {bk_exc}\n")

        if status != "success":
            reason = exec_result.get("rejection_reason") or exec_result.get("rejection_category") or ""
            # Task 2: a rejected/failed/timed-out probe is still a tested FACT about
            # this field -- record it so the model doesn't blindly re-queue it.
            self._record_probe(action, target, params,
                               outcome=("rejected" if reason else status), observation=str(reason))
            return {"status": status, "scrubbed_full": "",
                    "display": f"[{action.action_id} -> {status}] {reason}"}

        # Build + scrub observations (blind-lab boundary preserved).
        pieces = []
        scrubbed_full = []
        for res in exec_result.get("results", []):
            stdout = res.get("stdout", "") or ""
            stderr = res.get("stderr", "") or ""
            if getattr(self.agent, "_blind", False):
                stdout = self.agent._scrub_lab_markers(stdout)
                stderr = self.agent._scrub_lab_markers(stderr)
            self._obs_count += 1
            scrubbed_full.append(stdout or stderr)
            snippet = self._clip_head_tail(stdout or stderr, self._snippet_budget(), 0.5)
            pieces.append(snippet)
        # Task 2: fold this probe into the structured memory. The text passed in is
        # ALREADY blind-scrubbed above; the ledger never scrubs and stores only
        # distilled sets/counts (see core/assistant_memory.py).
        full = "\n".join(r for r in scrubbed_full if r)
        sig = self._parse_vuln_signal(full)
        if sig is not None:
            outcome = "confirmed" if sig.get("confirmed") else "negative"
            vclass = str(sig.get("vuln_class") or action.action_id or "")
        else:
            outcome, vclass = "observed", (action.action_id or "")
        self._record_probe(action, target, params, outcome=outcome, observation=full, vuln_class=vclass)
        return {"status": "success", "scrubbed_full": full,
                "display": f"[{action.action_id} -> success]\n" + "\n".join(p for p in pieces if p)}

    @staticmethod
    def _parse_vuln_signal(text: str) -> Optional[Dict[str, Any]]:
        """Pull a probe's {"vuln_signal": {...}} (or a bare {"confirmed": ...}) line
        out of its stdout, to decide the probe's outcome for the probe memory. Pure;
        never raises."""
        for line in (text or "").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                if isinstance(obj.get("vuln_signal"), dict):
                    return obj["vuln_signal"]
                if "confirmed" in obj:
                    return obj
        return None

    # Surface-DISCOVERY engines (not per-field injection probes). Their output
    # populates the SITE MAP, so they must not also appear as a "tested" field in
    # the per-field probe memory -- whether run by the pre-pass or by the model.
    _DISCOVERY_ACTIONS = {"recon_scan", "browser_probe"}

    def _record_probe(self, action: AssistantAction, target: str, params: Dict[str, Any],
                      *, outcome: str, observation: str, vuln_class: Optional[str] = None) -> None:
        """Defensive wrapper around the ledger: a reasoning aide must never crash a
        turn, so a record failure is logged and swallowed."""
        if (action.action_id or "") in self._DISCOVERY_ACTIONS:
            return
        try:
            self._probes.record(
                action_id=action.action_id or "",
                vuln_class=(vuln_class if vuln_class is not None else (action.action_id or "")),
                target=target, params=params, outcome=outcome, observation=observation or "",
            )
        except Exception as exc:
            sys.stderr.write(f"[assistant_loop] probe-memory record skipped: {type(exc).__name__}: {exc}\n")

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
        # OB-4: the engine-corroboration gate applies only when the agent implements it
        # (real BaseAgent); a minimal stub agent falls back to the prior call, same
        # defensive style as the history-writer above.
        _ob4 = hasattr(self.agent, "_is_execution_class")
        # A record_finding block is ALWAYS model-authored text, whatever `source` it
        # claims. For an EXECUTION-CLASS claim (XSS family) a claimed engine source must
        # NOT let it skip the model-authored scrutiny + engine-corroboration gate, so
        # force a model-authored action id for the strength check in that case.
        strength_source = source
        if (_ob4 and self.agent._is_execution_class(vuln_class)
                and source not in getattr(self.agent, "_MODEL_AUTHORED_ACTIONS", ())):
            strength_source = "self_script"
        try:
            if _ob4:
                # Corroboration reads REAL engine verdicts from execution_history (never
                # the finding's own prose) -- see BaseAgent._confirmation_strength.
                _exec_hist = self.agent.session_mgr.state.get("autonomous_execution_history", [])
                _finding_target = (str(payload.get("affected_target") or "")
                                   or getattr(self.agent.scope, "target", "") or self.focus or "")
                strength, why = self.agent._confirmation_strength(
                    strength_source, sig,
                    execution_history=_exec_hist, target=_finding_target)
            else:
                strength, why = self.agent._confirmation_strength(strength_source, sig)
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
                    title=item["summary"], severity="info", evidence=item["limitation"],
                    summary=item["summary"], limitation=item["limitation"],
                    manual_steps=item["manual_steps"], runbook=runbook,
                    operator_confirmed=False)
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

    def _parse_run_args(self, args: str, default_target: str) -> Dict[str, Any]:
        """Parse `/run <tool> <args>` into engine parameters.
        Supports: empty (uses focus/target), JSON object, full URL, /path, or key=value pairs."""
        raw = (args or "").strip()
        base_target = self.focus or default_target
        if not raw:
            return {"target": base_target}
        if raw.startswith("{"):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    parsed.setdefault("target", base_target)
                    return parsed
            except Exception:
                pass
        if raw.startswith(("http://", "https://")):
            return {"target": raw.split()[0]}
        if raw.startswith("/"):
            from urllib.parse import urljoin
            path_tok = raw.split()[0]
            return {"target": urljoin(default_target.rstrip("/") + "/", path_tok.lstrip("/"))}
        params: Dict[str, Any] = {}
        for tok in raw.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                if k.strip():
                    params[k.strip()] = v.strip()
        params.setdefault("target", base_target)
        return params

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
                # Bare `/run` executes the last action proposed by the assistant in manual mode.
                if self._pending_action is not None:
                    pending = self._pending_action
                    self._pending_action = None
                    if pending.kind == "engine":
                        self._transcript.append(f"[operator /run -> executing proposed {pending.action_id}]")
                        self._transcript.append(self._run_engine(pending))
                        return "continue"
                    if pending.kind == "knowledge_lookup":
                        self._transcript.append(self._serve_knowledge(pending.topic))
                        return "continue"
                self._transcript.append(f"[operator /run] unknown tool in: {cmd.text!r}")
                return "continue"
            self._pending_action = None
            params = self._parse_run_args(cmd.args, target)
            action = AssistantAction(kind="engine", action_id=cmd.tool, parameters=params)
            self._transcript.append(f"[operator /run {cmd.tool} {cmd.args}]".rstrip())
            self._transcript.append(self._run_engine(action))
            return "continue"
        # chat: advisory model turn; in MANUAL we do NOT auto-execute -- we surface
        # the model's reasoning/suggestion and let the operator decide (/run, /auto).
        self._transcript.append(f"\n--- operator ---\n{cmd.text}")
        raw = self.chat.generate_raw(prompt=self._build_prompt(target), max_new_tokens=2048,
                                     system_prompt=self._system_prompt()) or ""
        self._transcript.append(f"\n--- assistant (advisory) ---\n{raw.strip() or '(no content)'}")
        proposed = extract_actions(raw)
        if proposed:
            self._pending_action = proposed[0]
            self._transcript.append("[manual mode: the assistant proposed an action -- "
                                    "type /run to execute it, or /auto to let it act on its own]")
        else:
            self._pending_action = None
        return "continue"

    def _autonomous_turn(self, target: str, idle: int) -> "tuple[Optional[str], int]":
        """One free-reasoning turn. Returns (terminal_status_or_None, new_idle)."""
        raw = self.chat.generate_raw(prompt=self._build_prompt(target),
                                     max_new_tokens=self.AUTONOMOUS_MAX_NEW_TOKENS,
                                     system_prompt=self._system_prompt()) or ""
        try:
            _router = self.chat._get_llm_router()
            reasoning = getattr(_router, "last_reasoning", None)
            finish_reason = getattr(_router, "last_finish_reason", None)
        except Exception:
            reasoning = None
            finish_reason = None
        self._transcript.append(f"\n--- turn (assistant) ---\n" + (raw.strip() or "(no content)"))
        if reasoning and reasoning.strip() and reasoning.strip() not in raw:
            self._transcript.append(f"[reasoning] {reasoning.strip()[:1200]}")

        actions = extract_actions(raw)
        asked = any(a.kind == "ask_operator" for a in actions)
        if not actions or asked:
            idle += 1
            q = next((a.question for a in actions if a.kind == "ask_operator" and a.question), None)
            # OB-1 (2026-12-30): the model produced NO runnable block this turn (pure
            # over-deliberation -- NOT a deliberate ask_operator). Append a self-
            # correction NUDGE to the transcript so the NEXT turn's prompt steers it to
            # ACT. This is the chosen truncation response: re-prompt (the nudge rides
            # the transcript into _build_prompt) rather than silently bumping the token
            # cap. It is strictly more robust than a bigger cap because (a) it also
            # BREAKS the deterministic identical-repeat that produced the idle_paused --
            # the prompt is no longer byte-identical between turns -- and (b) it works
            # however verbose the model is, instead of merely lowering truncation odds.
            # When finish_reason=="length" the reply was CUT OFF before any block, so
            # the nudge says exactly that and tells the model to lead with the block.
            # Loop/prompt level only: no gate, executor or confirmation path is touched.
            if not actions:
                if (finish_reason or "").lower() == "length":
                    nudge = ("[loop] Your previous reply was CUT OFF at the token limit BEFORE you emitted "
                             "any tool block, so nothing ran. Put the action FIRST this time: open your reply "
                             "with ONE fenced `tool` JSON block at the very top, BEFORE any reasoning, and "
                             "keep the prose short so the block is never clipped. If you truly have nothing "
                             "left to test, emit a record_unproven block with your manual_steps/runbook.")
                else:
                    nudge = ("[loop] You reasoned but proposed NO runnable action, so this turn did nothing. "
                             "Emit ONE fenced `tool` JSON block NOW (put it FIRST, reasoning after) -- e.g. "
                             "fetch_content to actually READ a page you are reasoning about. If you genuinely "
                             "have nothing left to test, emit a record_unproven block with your "
                             "manual_steps/runbook, or ask_operator.")
                self._transcript.append(f"\n--- loop ---\n{nudge}")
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
        # Fix #3: execute EVERY action the model proposed this turn, not just the
        # first. Each engine action still routes through the SAME gated executor
        # (self._run_engine -> CommandExecutor.execute_action): scope-lock, egress
        # allowlist, blast-radius caps and -- on a real target -- Tier-2 human
        # approval all fire per action exactly as for one. Multi-action is NOT a
        # gate bypass; nothing here loosens a gate (see work.md). A proposal that
        # mixes ask_operator with others is handled by the pause branch above, so by
        # here no action is an ask_operator.
        for action in actions:
            if action.kind == "knowledge_lookup":
                self._transcript.append(self._serve_knowledge(action.topic))
            elif action.kind == "engine":
                self._transcript.append(self._run_engine(action))
            elif action.kind == "record_finding":
                self._transcript.append(self._record_finding(action.payload))
                if self.stop_on_first_proven and self._proven > 0:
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
        crash_error: Optional[str] = None
        self._transcript.append(f"TARGET: {target} | start mode: {self.mode}")
        # Task 3: front-load mechanical discovery ONCE before the first reasoning
        # turn, so the model starts already knowing the site map + a candidate queue
        # instead of spending turns re-calling recon_scan/browser_probe.
        self._recon_prepass(target)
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
            # NEVER DIE SILENTLY: a crash anywhere in a turn (LLM call, action
            # extraction, a gated tool run, finding/bookkeeping, knowledge lookup)
            # used to propagate straight out of run() -- on the CLI the harness then
            # never wrote the trajectory or printed RESULT, and in the cockpit's
            # background thread the exception surfaced nothing at all and the hunt
            # just stopped ("no result, no error, no next turn", process gone). Every
            # turn's work is now guarded: any exception is printed with a full
            # traceback to stderr, recorded in the transcript + a terminal event, and
            # ends the run gracefully with status="crashed" + the error on the result,
            # so the operator and the harness always get something back. (This is a
            # visibility/robustness net only -- it loosens NO safety gate; every
            # action still went through CommandExecutor.execute_action.)
            try:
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
            except KeyboardInterrupt:
                status = "interrupted"
                self._transcript.append(f"\n--- TURN {steps}: interrupted by operator (KeyboardInterrupt) ---")
                break
            except Exception as exc:
                tb = traceback.format_exc()
                crash_error = f"{type(exc).__name__}: {exc}"
                sys.stderr.write(f"\n[assistant_loop] turn {steps} CRASHED: {crash_error}\n{tb}\n")
                sys.stderr.flush()
                self._transcript.append(
                    f"\n--- TURN {steps} CRASHED (run ended; see traceback) ---\n{crash_error}\n{tb}")
                try:
                    self._event("error", message=crash_error, traceback=tb, turn=steps)
                except Exception:
                    pass
                status = "crashed"
                break

        if steps >= self.max_steps and status == "exhausted":
            status = "max_steps_reached"

        findings_count = self._proven + self._leads + len(self._unproven)
        return {
            "status": status,
            "mode": "assistant",
            "final_control_mode": self.mode,
            "steps_run": steps,
            "error": crash_error,
            "findings_count": findings_count,
            "proven_findings": self._proven,
            "leads": self._leads,
            "identified_unproven": self._unproven,
            "observations_count": self._obs_count,
            "transcript": "\n".join(self._transcript),
        }
