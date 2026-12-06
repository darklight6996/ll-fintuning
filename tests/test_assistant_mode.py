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
from core.action_contract import ActionDefinition, ActionRegistry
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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
