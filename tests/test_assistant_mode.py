"""
tests/test_assistant_mode.py

Assistant-mode pivot (2026-12-06): the free-reasoning, human-in-the-loop copilot
(core/assistant_loop.py). Verifies forgiving action extraction, reasoning-token
handling in llm_service, proven vs identified-unproven output, the 2-turn idle
pause -> operator prompt, interactive operator steering, on-demand knowledge, and
that every execution still routes through the gated executor (scope enforced).
"""

import json
import sys

import pytest
from pydantic import BaseModel, Field

from core.scope import Scope
from core.action_contract import ActionDefinition, ActionRegistry, endpoint_scope_key as _esk
from agents.base_agent import BaseAgent
from core.assistant_loop import extract_actions, AssistantLoop


# ---------------------------------------------------------------------------
# forgiving extraction
# ---------------------------------------------------------------------------

def test_extract_fenced_tool_engine_with_params():
    a = extract_actions('reasoning...\n```tool\n{"action":"ssrf_probe","target":"http://h/x","oob":true}\n```')
    assert a[0].kind == "engine" and a[0].action_id == "ssrf_probe" and a[0].parameters["oob"] is True


def test_extract_knowledge_lookup_prose():
    a = extract_actions('I should knowledge_lookup("xxe out-of-band local dtd") first.')
    assert a[0].kind == "knowledge_lookup" and "xxe" in a[0].topic


def test_extract_http_block_maps_to_raw_http():
    a = extract_actions('```http\nGET / HTTP/1.1\nHost: h\n\n```')
    assert a[0].kind == "engine" and a[0].action_id == "raw_http"


def test_extract_prose_only_is_no_action():
    assert extract_actions("Let me think about the attack surface here.") == []


def test_extract_never_crashes_on_bad_json():
    assert extract_actions("```tool\n{not valid json}\n```") == []


# ---------------------------------------------------------------------------
# Part 2: reasoning tokens exposed / returned when content empty
# ---------------------------------------------------------------------------

def test_llm_service_exposes_reasoning_and_returns_it_when_content_empty(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-x")
    monkeypatch.setenv("OPENROUTER_MODEL", "deepseek/x")
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    from core.services.llm_service import LLMService
    svc = LLMService(verbose=False)

    class _Resp:
        def read(self):
            return json.dumps({"choices": [{"message": {"content": "",
                               "reasoning": "the model thought hard about XXE"}}]}).encode()
        def __enter__(self): return self
        def __exit__(self, *a): return False

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _Resp())
    out = svc.generate("p")
    assert out == "the model thought hard about XXE"          # returned because content empty
    assert svc.last_reasoning == "the model thought hard about XXE"


# ---------------------------------------------------------------------------
# loop harness
# ---------------------------------------------------------------------------

class _FakeSession:
    def __init__(self):
        self.active_session_name = "test-assistant"
        self.state = {"autonomous_execution_history": []}
    def create_session(self, **k): pass
    def save_scope(self, *a, **k): pass
    def append_autonomous_history(self, entry):
        self.state["autonomous_execution_history"].append(entry)


class _MinimalAgent(BaseAgent):
    agent_type = "ctf"
    def _load_phases(self):
        self.phase_modules = []


def _agent(**scope_kw):
    kw = dict(target="http://h.example/", in_scope=["h.example"], active_testing_allowed=True,
              active_network_allowed=True, engagement_kind="lab")
    kw.update(scope_kw)
    agent = _MinimalAgent(scope=Scope(**kw), mode="automated")
    agent.session_mgr = _FakeSession()
    return agent


class _Chat:
    def __init__(self, responses, reasoning=None):
        self._responses = list(responses)
        self.calls = []
        self._reasoning = reasoning
    def generate_raw(self, prompt, max_new_tokens=None, system_prompt=None, **k):
        self.calls.append(prompt)
        return self._responses.pop(0) if self._responses else "nothing more to do."
    def _get_llm_router(self):
        r = type("R", (), {})()
        r.last_reasoning = self._reasoning
        return r


class _Advisor:
    def __init__(self):
        self.queries = []
    def advise(self, query, **k):
        self.queries.append(query)
        return f"METHODOLOGY for {query}: use an external DTD and poll OOB."


def _benign_registry():
    reg = ActionRegistry(agent_name="t")

    class _P(BaseModel):
        model_config = {"extra": "forbid"}
        target: str = Field("")

    reg.register(ActionDefinition(
        action_id="http_probe", phase="vuln_validation", description="benign probe",
        params_model=_P, allowed_target_kinds=["url", "domain", "ip"], command_builder="b",
        requires_active_testing=True, network_effect="read_only", state_change="none",
        risk_level="low"),
        lambda p: [[sys.executable, "-c", "print('probe-ran')"]])
    return reg


# ---------------------------------------------------------------------------
# proven vs identified-unproven
# ---------------------------------------------------------------------------

def test_assistant_records_proven_finding_with_concrete_evidence():
    chat = _Chat(['```tool\n{"action":"record_finding","vuln_class":"xxe","severity":"high",'
                  '"summary":"XXE file read","evidence":"attack response echoed the contents of '
                  '/etc/hostname: \'ip-10-0-0-5\'","curl":"curl -d @x.xml http://h.example/product/stock"}\n```'])
    loop = AssistantLoop(_agent(), _benign_registry(), chat, advisor=_Advisor(), max_steps=5)
    res = loop.run("http://h.example/")
    assert res["proven_findings"] == 1 and res["status"] == "proven"


def test_assistant_bare_diff_finding_kept_as_lead_not_proven():
    chat = _Chat(['```tool\n{"action":"record_finding","vuln_class":"sqli","severity":"high",'
                  '"summary":"maybe sqli","evidence":"Status: 400 Length: 20 Diff: 4814"}\n```',
                  "I could not prove it; stopping."])
    loop = AssistantLoop(_agent(), _benign_registry(), chat, advisor=_Advisor(), max_steps=5)
    res = loop.run("http://h.example/")
    assert res["proven_findings"] == 0 and res["leads"] == 1


def test_assistant_identified_unproven_outputs_limitation_and_manual_steps():
    chat = _Chat(['```tool\n{"action":"record_unproven","vuln_class":"xxe","summary":"blind XXE suspected",'
                  '"limitation":"no hosted DTD reachable from the sandbox",'
                  '"manual_steps":"host evil.dtd with a parameter entity and resend the payload"}\n```',
                  "done."])
    loop = AssistantLoop(_agent(), _benign_registry(), chat, advisor=_Advisor(), max_steps=5)
    res = loop.run("http://h.example/")
    assert len(res["identified_unproven"]) == 1
    item = res["identified_unproven"][0]
    assert "no hosted DTD" in item["limitation"] and "evil.dtd" in item["manual_steps"]


# ---------------------------------------------------------------------------
# 2-turn idle pause + operator steering
# ---------------------------------------------------------------------------

def test_two_turn_idle_pause_prompts_operator_and_stops_if_no_reply():
    chat = _Chat(["just thinking out loud, no action", "still musing, no action"])
    prompts = []
    loop = AssistantLoop(_agent(), _benign_registry(), chat, advisor=_Advisor(), max_steps=10,
                         operator_io=lambda p: prompts.append(p) or None, start_mode="autonomous")
    res = loop.run("http://h.example/")
    assert res["status"] == "idle_paused"
    assert len(prompts) == 1                      # paused and asked the operator once (after 2 idle turns)


def test_operator_steering_resumes_the_loop():
    chat = _Chat(["musing, no action", "musing again, no action",
                  '```tool\n{"action":"record_unproven","vuln_class":"xxe","summary":"s",'
                  '"limitation":"l","manual_steps":"m"}\n```'])
    steers = ["focus on /product/stock and try an external entity"]
    loop = AssistantLoop(_agent(), _benign_registry(), chat, advisor=_Advisor(), max_steps=10,
                         operator_io=lambda p: steers.pop(0) if steers else None, start_mode="autonomous")
    res = loop.run("http://h.example/")
    assert len(res["identified_unproven"]) == 1   # steer was incorporated, loop continued to a result
    assert any("/product/stock" in t for t in loop._transcript)


def test_ask_operator_pauses_immediately():
    chat = _Chat(['```tool\n{"action":"ask_operator","question":"which parameter should I focus on?"}\n```'])
    asked = []
    loop = AssistantLoop(_agent(), _benign_registry(), chat, advisor=_Advisor(), max_steps=5,
                         operator_io=lambda p: asked.append(p) or "stop", start_mode="autonomous")
    res = loop.run("http://h.example/")
    assert asked and "which parameter" in asked[0]
    assert res["status"] == "operator_stopped"


# ---------------------------------------------------------------------------
# on-demand knowledge
# ---------------------------------------------------------------------------

def test_knowledge_lookup_is_served_on_demand():
    adv = _Advisor()
    chat = _Chat(['```tool\n{"action":"knowledge_lookup","topic":"xxe oob exfiltration"}\n```',
                  "thanks, now I know; stopping."])
    loop = AssistantLoop(_agent(), _benign_registry(), chat, advisor=adv, max_steps=5)
    loop.run("http://h.example/")
    assert adv.queries == ["xxe oob exfiltration"]
    assert any("METHODOLOGY for xxe oob exfiltration" in t for t in loop._transcript)


# ---------------------------------------------------------------------------
# safety: execution routes through the gated executor (scope enforced)
# ---------------------------------------------------------------------------

def test_engine_runs_through_executor_on_in_scope_target():
    chat = _Chat(['```tool\n{"action":"http_probe","target":"http://h.example/x"}\n```', "done."])
    loop = AssistantLoop(_agent(), _benign_registry(), chat, advisor=_Advisor(), max_steps=5)
    loop.run("http://h.example/")
    assert any("probe-ran" in t for t in loop._transcript)          # it actually executed
    assert any(e.get("status") == "success"
               for e in loop.agent.session_mgr.state["autonomous_execution_history"])


def test_out_of_scope_engine_target_is_rejected_by_the_gate_not_crashed():
    chat = _Chat(['```tool\n{"action":"http_probe","target":"http://evil.example/"}\n```', "done."])
    loop = AssistantLoop(_agent(), _benign_registry(), chat, advisor=_Advisor(), max_steps=5)
    res = loop.run("http://h.example/")
    # The scope gate rejects it; the loop surfaces it and keeps going, never crashes.
    assert any("probe-ran" not in t for t in loop._transcript)
    assert not any(e.get("status") == "success"
                   for e in loop.agent.session_mgr.state["autonomous_execution_history"])
    assert res["observations_count"] == 0


# ---------------------------------------------------------------------------
# Part 9: operator control surface (command parser + manual/autonomous)
# ---------------------------------------------------------------------------

from core.assistant_loop import parse_operator_command


def test_parse_slash_commands():
    assert parse_operator_command("/auto").intent == "auto"
    assert parse_operator_command("/manual").intent == "manual"
    assert parse_operator_command("/stop").intent == "stop"
    assert parse_operator_command("/status").intent == "status"
    c = parse_operator_command("/run dalfox /search")
    assert c.intent == "run" and c.tool == "dalfox_scan" and "/search" in c.args
    h = parse_operator_command("/hunt idor")
    assert h.intent == "hunt" and h.cls == "idor"
    f = parse_operator_command("/focus /product/stock")
    assert f.intent == "focus" and f.target == "/product/stock"
    assert parse_operator_command("/confirm 1").intent == "confirm"


def test_parse_natural_language():
    assert parse_operator_command("just do recon").intent == "run"
    assert parse_operator_command("run dalfox on the search param").tool == "dalfox_scan"
    assert parse_operator_command("use nuclei first").tool == "nuclei_scan"
    assert parse_operator_command("now hunt IDOR autonomously").intent == "hunt"
    assert parse_operator_command("now hunt IDOR autonomously").cls == "idor"
    assert parse_operator_command("focus on /product/stock").intent == "focus"
    assert parse_operator_command("go find bugs on your own").intent == "auto"
    assert parse_operator_command("stop").intent == "stop"
    assert parse_operator_command("what do you think about the stock endpoint?").intent == "chat"


def test_default_mode_is_manual_when_operator_present():
    loop = AssistantLoop(_agent(), _benign_registry(), _Chat([]), operator_io=lambda p: "/stop")
    assert loop.mode == "manual"


def test_headless_run_defaults_to_autonomous():
    loop = AssistantLoop(_agent(), _benign_registry(), _Chat([]), operator_io=None)
    assert loop.mode == "autonomous"


def test_manual_run_command_executes_one_tool_then_stop():
    cmds = ["/run http_probe", "/stop"]
    loop = AssistantLoop(_agent(), _benign_registry(), _Chat([]), advisor=_Advisor(), max_steps=10,
                         operator_io=lambda p: cmds.pop(0) if cmds else "/stop")
    res = loop.run("http://h.example/")
    assert res["status"] == "operator_stopped"
    assert any("probe-ran" in t for t in loop._transcript)    # the /run actually executed


def test_manual_auto_flips_to_autonomous_hunt():
    cmds = ["/auto"]
    chat = _Chat(['```tool\n{"action":"record_unproven","vuln_class":"xxe","summary":"s",'
                  '"limitation":"l"}\n```'])
    loop = AssistantLoop(_agent(), _benign_registry(), chat, advisor=_Advisor(), max_steps=4,
                         operator_io=lambda p: cmds.pop(0) if cmds else None)
    res = loop.run("http://h.example/")
    assert res["final_control_mode"] == "autonomous"
    assert len(res["identified_unproven"]) == 1               # autonomous turn ran after /auto


def test_hunt_command_sets_class_and_goes_autonomous():
    cmds = ["/hunt xxe"]
    chat = _Chat(["musing", "musing"])     # no action -> idle pause -> operator_io None -> stop
    loop = AssistantLoop(_agent(), _benign_registry(), chat, advisor=_Advisor(), max_steps=5,
                         operator_io=lambda p: cmds.pop(0) if cmds else None)
    loop.run("http://h.example/")
    assert loop.hunt_class == "xxe" and loop.mode == "autonomous"


# ---------------------------------------------------------------------------
# Part 10: guided-exploitation runbook + operator confirmation
# ---------------------------------------------------------------------------

def test_record_unproven_emits_full_runbook():
    chat = _Chat(['```tool\n{"action":"record_unproven","vuln_class":"xxe","summary":"blind xxe",'
                  '"limitation":"no hosted DTD from sandbox",'
                  '"infrastructure":"python3 -m http.server 80 on an attacker box",'
                  '"host_files":"evil.dtd with a parameter entity that exfiltrates /etc/passwd",'
                  '"request":"POST /product/stock with a DOCTYPE referencing http://ATTACKER/evil.dtd",'
                  '"callback":"an inbound HTTP GET for evil.dtd, then the file contents in the error"}\n```',
                  "done."])
    loop = AssistantLoop(_agent(), _benign_registry(), chat, advisor=_Advisor(), max_steps=4)
    res = loop.run("http://h.example/")
    item = res["identified_unproven"][0]
    assert item["runbook"]["infrastructure"] and item["runbook"]["host_files"]
    assert item["runbook"]["request"] and item["runbook"]["callback"]
    assert any("EXPLOITATION SETUP RUNBOOK" in t for t in loop._transcript)
    assert any("follow these steps to confirm" in t for t in loop._transcript)


def test_operator_confirm_promotes_unproven_to_proven():
    # autonomous records an unproven runbook, then (idle pause) the operator confirms it.
    chat = _Chat(['```tool\n{"action":"record_unproven","vuln_class":"xxe","summary":"blind xxe",'
                  '"limitation":"no DTD","infrastructure":"interactsh-client","request":"...",'
                  '"callback":"OOB DNS hit"}\n```',
                  "nothing more"])
    replies = ["/confirm 1", "/stop"]
    loop = AssistantLoop(_agent(), _benign_registry(), chat, advisor=_Advisor(), max_steps=6,
                         operator_io=lambda p: replies.pop(0) if replies else "/stop",
                         start_mode="autonomous")
    res = loop.run("http://h.example/")
    assert res["proven_findings"] == 1
    assert res["identified_unproven"][0]["operator_confirmed"] is True


# ---------------------------------------------------------------------------
# Task 1: the autonomous turn loop must NEVER die silently.
# Regression for a --blind run where a self_script was approved + executed, then
# the process exited with no result / no error / no next turn (the crash
# propagated straight out of run()). A turn crash must now be surfaced (traceback
# + transcript + error event) and the run must return a result, not vanish.
# ---------------------------------------------------------------------------

class _CrashChat:
    """LLM backend that drops mid-turn (e.g. the real run's network/backend error)."""
    def generate_raw(self, prompt, max_new_tokens=None, system_prompt=None, **k):
        raise ConnectionResetError("LLM backend dropped mid-turn")
    def _get_llm_router(self):
        r = type("R", (), {})()
        r.last_reasoning = None
        return r


def test_turn_crash_is_surfaced_not_silent(capsys):
    events = []
    loop = AssistantLoop(_agent(), _benign_registry(), _CrashChat(), max_steps=3,
                         event_emitter=lambda *a, **k: events.append((a, k)))
    res = loop.run("http://h.example/")              # must NOT raise
    assert res["status"] == "crashed"
    assert "ConnectionResetError" in (res.get("error") or "")
    assert "CRASHED" in res["transcript"]            # surfaced to the operator transcript
    assert any(a and a[0] == "error" for a, k in events)   # cockpit gets a terminal event
    assert "Traceback" in capsys.readouterr().err    # a real traceback hit stderr


class _BookkeepingCrashSession(_FakeSession):
    """append_autonomous_history blows up AFTER the action already executed."""
    def append_autonomous_history(self, entry):
        raise RuntimeError("history writer blew up after the probe executed")


def test_bookkeeping_error_after_success_is_nonfatal(capsys):
    # The probe ran through the gated executor; a bookkeeping failure must not
    # discard its observation nor crash the run.
    agent = _agent()
    agent.session_mgr = _BookkeepingCrashSession()
    chat = _Chat(['```tool\n{"action":"http_probe","target":"http://h.example/"}\n```', "done."])
    loop = AssistantLoop(agent, _benign_registry(), chat, advisor=_Advisor(), max_steps=3)
    res = loop.run("http://h.example/")              # must NOT raise
    assert res["status"] != "crashed"
    assert res.get("error") is None
    # The successful probe's observation still reached the transcript.
    assert any("http_probe -> success" in t for t in loop._transcript)
    assert "non-fatal history-bookkeeping error" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Task 2: structured probe memory is populated from runs and injected into the
# prompt ALONGSIDE (not inside) the transcript.
# ---------------------------------------------------------------------------

def test_probe_memory_populated_and_injected_into_prompt():
    from core.assistant_loop import AssistantAction
    loop = AssistantLoop(_agent(), _benign_registry(), _Chat([]), advisor=_Advisor(), max_steps=5)
    # Run one http_probe whose target carries an injected payload on 'comment'.
    action = AssistantAction(kind="engine", action_id="http_probe",
                             parameters={"target": "http://h.example/post/comment?comment='\"<script>"})
    loop._run_engine(action)
    mem = loop._probes.get("/post/comment", "comment")
    assert mem is not None and mem.probe_count == 1
    assert {"single-quote", "double-quote", "angle-brackets"} <= mem.char_classes

    prompt = loop._build_prompt("http://h.example/")
    assert "PROBE MEMORY" in prompt                      # the structured block is present
    assert "/post/comment" in prompt and "comment" in prompt
    assert "single-quote" in prompt
    # Injected ALONGSIDE the transcript -- the transcript section is still there.
    assert "ASSESSMENT TRANSCRIPT" in prompt
    # Block sits BEFORE the transcript section (additive placement).
    assert prompt.index("PROBE MEMORY") < prompt.index("ASSESSMENT TRANSCRIPT")


def test_probe_memory_merges_repeat_probes_on_same_field():
    from core.assistant_loop import AssistantAction
    loop = AssistantLoop(_agent(), _benign_registry(), _Chat([]), advisor=_Advisor(), max_steps=5)
    a = AssistantAction(kind="engine", action_id="http_probe",
                        parameters={"target": "http://h.example/post/comment?comment='"})
    loop._run_engine(a)
    loop._run_engine(a)
    mem = loop._probes.get("/post/comment", "comment")
    assert mem.probe_count == 2 and len(loop._probes) == 1      # merged, not duplicated


def test_probe_memory_absent_when_no_probes_run():
    loop = AssistantLoop(_agent(), _benign_registry(), _Chat([]), advisor=_Advisor(), max_steps=5)
    assert "PROBE MEMORY" not in loop._build_prompt("http://h.example/")


# ---------------------------------------------------------------------------
# Task 3: recon pre-pass + lightweight planner queue.
# ---------------------------------------------------------------------------

def _recon_registry():
    """Registry whose recon_scan + browser_probe emit fixture coverage JSON (no
    network), routed through the same low-risk auto-run path the real engines use."""
    reg = ActionRegistry(agent_name="t")

    class _P(BaseModel):
        model_config = {"extra": "forbid"}
        target: str = Field("")

    def _emit_action(action_id, phase, fixture):
        code = "import json; print(json.dumps(%r))" % fixture
        reg.register(ActionDefinition(
            action_id=action_id, phase=phase, description="recon fixture",
            params_model=_P, allowed_target_kinds=["url", "domain", "ip"], command_builder="b",
            requires_active_testing=False, network_effect="read_only", state_change="none",
            risk_level="low"),
            lambda p, _c=code: [[sys.executable, "-c", _c]])

    _emit_action("recon_scan", "recon", {"recon": {
        "tech": [{"name": "Apache"}], "tls": {"hsts": False, "missing_security_headers": ["X-Frame-Options"]},
        "auth_pages": ["/login"], "js_recon": {"routes": ["/my-account"], "forms": []}}})
    _emit_action("browser_probe", "endpoint_discovery", {
        "discovered_endpoints": ["http://h.example/post?postId=3"],
        "forms": [{"action": "http://h.example/post/comment", "method": "post",
                   "inputs": ["comment", "website", "csrf"]}],
        "parameters": ["postId", "comment", "website", "csrf"],
        "session_cookies": {"session": "x"}})
    return reg


def test_recon_prepass_seeds_sitemap_and_queue():
    loop = AssistantLoop(_agent(), _recon_registry(), _Chat([]), advisor=_Advisor(), max_steps=5)
    loop._recon_prepass("http://h.example/")
    sm = loop._probes.sitemap
    assert sm is not None and not sm.is_empty()
    assert {"comment", "website", "postId"} <= set(sm.params)
    # Planner queue ranked the website field first.
    assert loop._planner_queue and loop._planner_queue[0].param == "website"
    assert loop._planner_queue[0].vuln_classes[0] == "ssrf"
    # The discovered surface seeded the probe memory as known-but-untested.
    assert loop._probes.get("/post/comment", "website") is not None


def test_recon_prepass_blocks_injected_before_transcript():
    loop = AssistantLoop(_agent(), _recon_registry(), _Chat([]), advisor=_Advisor(), max_steps=5)
    loop._recon_prepass("http://h.example/")
    prompt = loop._build_prompt("http://h.example/")
    assert "SITE MAP" in prompt and "PLANNER QUEUE" in prompt
    assert prompt.index("SITE MAP") < prompt.index("PLANNER QUEUE") < prompt.index("ASSESSMENT TRANSCRIPT")
    # Seeded-but-untested surface does NOT appear as "already tested".
    assert "PROBE MEMORY" not in prompt


def test_recon_prepass_is_idempotent():
    loop = AssistantLoop(_agent(), _recon_registry(), _Chat([]), advisor=_Advisor(), max_steps=5)
    loop._recon_prepass("http://h.example/")
    n = len(loop._planner_queue)
    loop._recon_prepass("http://h.example/")      # second call is a no-op
    assert len(loop._planner_queue) == n and loop._recon_done is True


def test_recon_prepass_disabled_by_env(monkeypatch):
    monkeypatch.setenv("PENTEST_RECON_PREPASS", "0")
    loop = AssistantLoop(_agent(), _recon_registry(), _Chat([]), advisor=_Advisor(), max_steps=5)
    loop._recon_prepass("http://h.example/")
    assert loop._probes.sitemap is None and not loop._planner_queue


def test_recon_prepass_graceful_when_engines_absent():
    # _benign_registry has no recon_scan/browser_probe -> empty map, no crash, no blocks.
    loop = AssistantLoop(_agent(), _benign_registry(), _Chat([]), advisor=_Advisor(), max_steps=5)
    loop._recon_prepass("http://h.example/")
    assert (loop._probes.sitemap is None) or loop._probes.sitemap.is_empty()
    assert "SITE MAP" not in loop._build_prompt("http://h.example/")


# ---------------------------------------------------------------------------
# OB-1 (2026-12-30): over-deliberation idle_paused. Reproduces turns 8-9 of
# logs/run_20261230_190658.log -- the model burned its whole token budget on prose
# and was TRUNCATED (finish_reason="length") BEFORE emitting any tool block, so
# extract_actions() found nothing; the loop re-prompted IDENTICALLY, the model
# repeated the same truncated monologue, and two empty turns -> idle_paused. The fix
# (prompt/loop level only) is: capture finish_reason, and on an empty turn append a
# truncation-aware self-correction NUDGE to the transcript so the NEXT turn's prompt
# steers the model to lead with the tool block AND is no longer byte-identical.
# ---------------------------------------------------------------------------

class _TruncChat:
    """Always returns the SAME long reasoning with NO tool block, reporting it was
    cut off at the token cap (finish_reason='length') -- the exact failure shape."""
    PROSE = ("The search param reflects into an AngularJS template, so I must escape the "
             "sandbox without using any string literal. The controller binds `value` via "
             "$parse, which means ... the key is 'search', not the user input. Unless... the")
    def __init__(self, finish_reason="length"):
        self.calls = []
        self._fr = finish_reason
    def generate_raw(self, prompt, max_new_tokens=None, system_prompt=None, **k):
        self.calls.append(prompt)
        return self.PROSE
    def _get_llm_router(self):
        r = type("R", (), {})()
        r.last_reasoning = None
        r.last_finish_reason = self._fr
        return r


def test_ob1_truncated_no_block_turn_emits_truncation_aware_nudge():
    loop = AssistantLoop(_agent(), _benign_registry(), _TruncChat(), advisor=_Advisor(),
                         max_steps=5, operator_io=None)
    status, idle = loop._autonomous_turn("http://h.example/", 0)
    assert status is None and idle == 1                        # first empty turn: not paused yet
    tail = loop._transcript[-1]
    assert "--- loop ---" in tail and "CUT OFF" in tail        # truncation-aware nudge was emitted
    assert "FIRST" in tail                                     # tells the model to lead with the block


def test_ob1_non_truncated_empty_turn_emits_generic_act_nudge():
    # finish_reason != "length": the model chose to stop at analysis (not cut off).
    loop = AssistantLoop(_agent(), _benign_registry(), _TruncChat(finish_reason="stop"),
                         advisor=_Advisor(), max_steps=5, operator_io=None)
    loop._autonomous_turn("http://h.example/", 0)
    tail = loop._transcript[-1]
    assert "--- loop ---" in tail and "NO runnable action" in tail
    assert "CUT OFF" not in tail                               # not the truncation variant


def test_ob1_second_identical_truncation_does_not_silently_repeat():
    chat = _TruncChat()
    loop = AssistantLoop(_agent(), _benign_registry(), chat, advisor=_Advisor(),
                         max_steps=5, operator_io=None)
    s1, i1 = loop._autonomous_turn("http://h.example/", 0)     # idle->1, nudge #1
    s2, i2 = loop._autonomous_turn("http://h.example/", i1)    # idle->2 >= IDLE_PAUSE_TURNS
    assert s1 is None and s2 == "idle_paused"
    # a nudge is emitted for EACH empty turn (visible, not silent) ...
    nudges = [t for t in loop._transcript if t.startswith("\n--- loop ---")]
    assert len(nudges) == 2
    # ... and the 2nd turn's prompt is NOT byte-identical to the 1st -- the nudge rode
    # the transcript into _build_prompt, breaking the deterministic repeat that caused
    # the original idle_paused.
    assert chat.calls[1] != chat.calls[0]
    assert "CUT OFF" in chat.calls[1]                          # the nudge reached the next prompt


def test_ob1_end_to_end_run_pauses_visibly_with_nudge_not_silent():
    # Equivalent to the live failure: headless run, model only ever over-deliberates.
    chat = _TruncChat()
    loop = AssistantLoop(_agent(), _benign_registry(), chat, advisor=_Advisor(),
                         max_steps=6, operator_io=None)
    res = loop.run("http://h.example/")
    assert res["status"] == "idle_paused"
    assert any(t.startswith("\n--- loop ---") for t in loop._transcript)   # nudge present in the run


def test_ob1_llm_service_exposes_finish_reason_length_on_truncation(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-x")
    monkeypatch.setenv("OPENROUTER_MODEL", "deepseek/x")
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    from core.services.llm_service import LLMService
    svc = LLMService(verbose=False)

    class _Resp:
        def read(self):
            return json.dumps({"choices": [{"finish_reason": "length",
                               "message": {"content": "partial reasoning, no tool block yet"}}]}).encode()
        def __enter__(self): return self
        def __exit__(self, *a): return False

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _Resp())
    out = svc.generate("p")
    assert out == "partial reasoning, no tool block yet"
    assert svc.last_finish_reason == "length"


# ---------------------------------------------------------------------------
# OB-4: a MODEL-AUTHORED EXECUTION-CLASS (XSS) record_finding must be corroborated
# by a REAL engine execution verdict (browser_exec), read from execution_history --
# never from the finding's own prose (which a fabricated result object lives in).
# ---------------------------------------------------------------------------
_OB4_URL = "https://host.web-security-academy.net/"
_OB4_BXURL = "https://host.web-security-academy.net/?search=test';alert(1)//"


def _bexec_entry(confirmed):
    """A stored browser_exec history entry the way the real writers stamp it."""
    return {"action_id": "browser_exec",
            "exec_scope": _esk("browser_exec", _OB4_BXURL, {}),
            "exec_confirmed": confirmed}


def _ob4_loop(history=None):
    loop = AssistantLoop(_agent(), _benign_registry(), _Chat([]), advisor=_Advisor(), max_steps=5)
    loop.agent.session_mgr.state["autonomous_execution_history"] = list(history or [])
    return loop


_XSS_PAYLOAD = {
    "vuln_class": "xss", "severity": "high",
    "summary": "Reflected XSS in search parameter via JS string-literal breakout",
    "evidence": ("The search parameter is reflected unsanitised in an inline script; "
                 "test';alert(1)// breaks out of the string literal and executes alert(1)."),
    "affected_target": _OB4_URL,
}


def test_ob4_a_engine_authored_xss_still_proven():
    """(a) An ENGINE's own confirmed XSS verdict is trusted -> proven, unchanged."""
    ag = _agent()
    sig = {"confirmed": True, "vuln_class": "xss", "summary": "x", "evidence": "canary executed"}
    strength, _ = ag._confirmation_strength("browser_exec", sig,
                                            execution_history=[_bexec_entry(True)], target=_OB4_URL)
    assert strength == "proven"


def test_ob4_b_model_xss_with_engine_confirmed_true_is_proven():
    """(b) Model-authored XSS WITH a matching browser_exec confirmed:true -> proven."""
    loop = _ob4_loop([_bexec_entry(True)])
    out = loop._record_finding(dict(_XSS_PAYLOAD))
    assert "PROVEN" in out
    assert loop._proven == 1


def test_ob4_c_non_execution_model_finding_unchanged():
    """(c) A non-execution model finding (IDOR w/ extracted data) is UNCHANGED (proven),
    even with NO engine verdict -- the corroboration gate is XSS-family only."""
    loop = _ob4_loop([])
    out = loop._record_finding({
        "vuln_class": "idor", "severity": "medium",
        "summary": "IDOR on account id",
        "evidence": "extracted another user's email victim@acme.test from /account?id=2",
        "affected_target": _OB4_URL,
    })
    assert "PROVEN" in out
    assert loop._proven == 1


def test_ob4_d_model_xss_no_engine_verdict_is_lead():
    """(d) Model-authored XSS with NO engine verdict for the scope -> lead."""
    loop = _ob4_loop([])
    out = loop._record_finding(dict(_XSS_PAYLOAD))
    assert "LEAD" in out and "PROVEN" not in out
    assert loop._proven == 0 and loop._leads == 1


def test_ob4_e_model_xss_contradicted_by_engine_is_lead():
    """(e) Model-authored XSS CONTRADICTED by browser_exec confirmed:false same scope -> lead."""
    loop = _ob4_loop([_bexec_entry(False)])
    out = loop._record_finding(dict(_XSS_PAYLOAD))
    assert "LEAD" in out and "PROVEN" not in out
    assert loop._proven == 0


def test_ob4_f_replays_the_fabricated_proven_from_the_live_log():
    """(f) The exact fabricated-XSS evidence from run_20261230_202145.log, where the
    real browser_exec returned confirmed:false, is NO LONGER proven."""
    log_url = "https://0a6f004b04d78994896115f900f9007b.web-security-academy.net/"
    log_bx = "https://0a6f004b04d78994896115f900f9007b.web-security-academy.net/?search=x"
    loop = _ob4_loop([{"action_id": "browser_exec",
                       "exec_scope": _esk("browser_exec", log_bx, {}),
                       "exec_confirmed": False}])
    out = loop._record_finding({
        "vuln_class": "xss", "severity": "high",
        "summary": "Reflected XSS in search parameter via JavaScript string literal injection in inline script tag",
        "evidence": ("The search parameter is reflected unsanitized inside a JavaScript string literal... "
                     "Payload test';alert(1)// breaks out ... which executes arbitrary JavaScript."),
        "affected_target": log_url,
    })
    assert "LEAD" in out and "PROVEN" not in out


def test_ob4_model_cannot_self_certify_as_engine_to_bypass_the_gate():
    """A record_finding is always model-authored text: claiming source='browser_exec'
    on an XSS claim must NOT skip the engine-corroboration gate."""
    loop = _ob4_loop([])  # no real engine verdict on record
    payload = dict(_XSS_PAYLOAD)
    payload["source"] = "browser_exec"
    out = loop._record_finding(payload)
    assert "LEAD" in out and "PROVEN" not in out


def test_ob4_execution_history_fields_reads_real_browser_exec_verdict():
    """The writer helper distils the ENGINE's own confirmed verdict from its stdout
    and stamps a payload-agnostic scope; it is a no-op for non-execution actions."""
    res_false = [{"stdout": '{"vuln_signal": {"confirmed": false, "summary": "did not execute"}}'}]
    res_true = [{"stdout": '{"vuln_signal": {"confirmed": true, "summary": "canary EXECUTED"}}'}]
    f = BaseAgent._execution_history_fields("browser_exec", _OB4_BXURL, {}, res_false)
    assert f["exec_confirmed"] is False and "search" in f["exec_scope"]
    assert BaseAgent._execution_history_fields("browser_exec", _OB4_BXURL, {}, res_true)["exec_confirmed"] is True
    assert BaseAgent._execution_history_fields("fetch_content", _OB4_URL, {}, res_true) == {}


# ---------------------------------------------------------------------------
# OB-5: the assistant-mode history writer must key the per-endpoint retry budget
# (the `endpoint_scope` field) on call_fingerprint_key -- the SAME value
# command_executor Gate-0 computes as `this_scope` and the legacy writer stores.
# Before the fix it wrote endpoint_scope_key (payload-AGNOSTIC), so Gate-0's
# `h["endpoint_scope"] == call_fingerprint_key(...)` never matched and the OB-2
# per-endpoint budget was effectively OFF in assistant mode -- the primary path
# (lab harness / run_target / GUI). Gate-6 (keyed on action_identity) cannot cover
# for it here: the assistant writer stores no action_identity, so Gate-6 counts 0
# and never fires in assistant mode either. These tests therefore drive the REAL
# AssistantLoop._run_engine history-writer + the real gated executor (NOT the
# _hist_entry bypass that gave OB-2's tests false confidence): on the buggy writer
# the cap never trips, so they fail; on the fix they pass.
# ---------------------------------------------------------------------------

def _budget_loop():
    return AssistantLoop(_agent(), _benign_registry(), _Chat([]), advisor=_Advisor(), max_steps=50)


def _budget_cap(loop):
    from core.action_contract import PER_ENDPOINT_RETRY_CAP
    return max(PER_ENDPOINT_RETRY_CAP, loop.registry.get("http_probe").max_retries)


def test_ob5_assistant_budget_rejects_byte_identical_repeat_after_cap():
    from core.action_contract import call_fingerprint_key
    from core.assistant_loop import AssistantAction
    loop = _budget_loop()
    cap = _budget_cap(loop)
    tgt = "http://h.example/search?q=PAYLOAD_A"
    act = AssistantAction(kind="engine", action_id="http_probe", parameters={"target": tgt})

    # The first `cap` byte-identical calls all run through the gated executor.
    for _ in range(cap):
        assert loop._run_engine_captured(act)["status"] == "success"

    # Each wrote a history entry whose retry-budget field is the PAYLOAD-SPECIFIC
    # call_fingerprint_key -- exactly the value Gate-0 compares against (the fix).
    hist = loop.agent.session_mgr.state["autonomous_execution_history"]
    want = call_fingerprint_key("http_probe", tgt, {"target": tgt})
    assert [h["endpoint_scope"] for h in hist] == [want] * cap

    # The (cap+1)-th byte-identical repeat now trips the per-endpoint budget.
    out = loop._run_engine_captured(act)
    assert out["status"] == "rejected"
    assert "retry budget exhausted" in out["display"].lower()
    assert "budget" in (hist[-1]["rejection_reason"] or "").lower()


def test_ob5_distinct_payload_on_same_param_gets_fresh_budget():
    from core.assistant_loop import AssistantAction
    loop = _budget_loop()
    cap = _budget_cap(loop)
    base = "http://h.example/search?q="
    a = AssistantAction(kind="engine", action_id="http_probe", parameters={"target": base + "AAAA"})

    # Exhaust the budget for payload A on ?q=.
    for _ in range(cap):
        assert loop._run_engine_captured(a)["status"] == "success"
    assert loop._run_engine_captured(a)["status"] == "rejected"

    # A genuinely DIFFERENT payload on the SAME endpoint+param mints a fresh
    # bucket and is ADMITTED -- legitimate single-param iteration is not starved.
    b = AssistantAction(kind="engine", action_id="http_probe", parameters={"target": base + "BBBB"})
    assert loop._run_engine_captured(b)["status"] == "success"


def test_ob5_retry_key_is_payload_specific_and_distinct_from_ob4_locus_key():
    """The two keys are deliberately different and must not be conflated: the retry
    budget is payload-SPECIFIC (call_fingerprint_key), while OB-4's execution-
    corroboration locus is payload-AGNOSTIC (endpoint_scope_key). Two distinct
    payloads on ONE endpoint+param collapse under the locus key (so OB-4 still
    corroborates the endpoint) yet split under the retry key (so the budget does not
    starve iteration). The real writer stores the retry key in `endpoint_scope`; it
    leaves OB-4's separate exec_scope field (endpoint_scope_key) untouched."""
    from core.action_contract import call_fingerprint_key
    from core.assistant_loop import AssistantAction
    tA, tB = "http://h.example/search?q=AAAA", "http://h.example/search?q=BBBB"
    pA, pB = {"target": tA}, {"target": tB}

    assert _esk("http_probe", tA, pA) == _esk("http_probe", tB, pB)        # same locus (OB-4)
    assert call_fingerprint_key("http_probe", tA, pA) != \
        call_fingerprint_key("http_probe", tB, pB)                         # distinct buckets (budget)

    loop = _budget_loop()
    loop._run_engine(AssistantAction(kind="engine", action_id="http_probe", parameters=pA))
    entry = loop.agent.session_mgr.state["autonomous_execution_history"][-1]
    assert entry["endpoint_scope"] == call_fingerprint_key("http_probe", tA, pA)   # the fix
    assert entry["endpoint_scope"] != _esk("http_probe", tA, pA)                   # not the locus key


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
