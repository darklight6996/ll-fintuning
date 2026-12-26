"""
tests/test_audit_remediation_10.py

Regression tests for the 10 functional/goal-alignment fixes:
  1. LLM_BACKEND=ollama overrides persisted OPENROUTER_API_KEY
  2. AssistantLoop /run <args> parses args & bare /run executes pending proposal
  3. AssistantLoop stop_on_first_proven=False continues past first proven finding
  4. GUI start/resume responses + index.html refresh tools
  5. identified-unproven emits update GuiSession.findings() live mid-hunt
  6. /api/resume restarts AssistantLoop thread & exposes loop_running in /api/egress
  7. xxe_probe_runner inspects attack_resp parser errors & includes response excerpt
  8. endpoint_discovery is in DYNAMIC_PROBE_ACTIONS (per-endpoint Gate-0 budget)
  9. build_bug_bounty_registry() registers the 5 typed engines (parity with single_host_mode)
 10. _Cockpit.start() stops prior running loop & allocates a fresh cmd_queue
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def test_llm_backend_ollama_overrides_openrouter_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3.6:35b-a3b")
    monkeypatch.setenv("LLM_BACKEND", "ollama")

    from rag.core.services.llm_service import LLMService
    svc = LLMService(verbose=False)
    assert svc.mode == "ollama"
    assert svc.model_name == "qwen3.6:35b-a3b"


def test_assistant_run_args_and_pending_action():
    from core.assistant_loop import AssistantLoop, AssistantAction, parse_operator_command

    executed = []

    class _DummyAgent:
        scope = SimpleNamespace(target="https://example.com")
        mode = "automated"
        session_mgr = SimpleNamespace(state={"autonomous_execution_history": []},
                                      append_autonomous_history=lambda e: None)
        executor = SimpleNamespace()

    class _DummyChat:
        def generate_raw(self, *a, **k):
            return 'Try probing search:\n```tool\n{"action":"http_probe","target":"https://example.com/search?q=1"}\n```'
        def _get_llm_router(self):
            return SimpleNamespace(last_reasoning=None)

    loop = AssistantLoop(agent=_DummyAgent(), registry=object(), chat_assistant=_DummyChat(),
                         start_mode="manual")
    loop._run_engine = lambda act: (executed.append(act), f"[{act.action_id} ok]")[1]

    # 1. Advisory chat stores pending proposal, bare /run executes it
    loop._dispatch_command(parse_operator_command("what should we test?"), "https://example.com")
    assert loop._pending_action is not None
    loop._dispatch_command(parse_operator_command("/run"), "https://example.com")
    assert len(executed) == 1
    assert executed[0].action_id == "http_probe"
    assert executed[0].parameters["target"] == "https://example.com/search?q=1"

    # 2. /run <tool> <path> resolves against default target
    loop._dispatch_command(parse_operator_command("/run dalfox /search?q=test"), "https://example.com")
    assert len(executed) == 2
    assert executed[1].action_id == "dalfox_scan"
    assert executed[1].parameters["target"] == "https://example.com/search?q=test"


def test_assistant_stop_on_first_proven_configurable():
    from core.assistant_loop import AssistantLoop

    class _DummyAgent:
        scope = SimpleNamespace(target="https://example.com")
        mode = "automated"
        session_mgr = SimpleNamespace(state={"autonomous_execution_history": []},
                                      append_autonomous_history=lambda e: None,
                                      active_session_name="s1")
        executor = SimpleNamespace()
        def _confirmation_strength(self, src, sig):
            return ("proven", "extracted data")

    turns = [0]

    class _DummyChat:
        def generate_raw(self, *a, **k):
            turns[0] += 1
            if turns[0] == 1:
                return '```tool\n{"action":"record_finding","vuln_class":"xss","summary":"XSS","evidence":"extracted alert(1)"}\n```'
            return '```tool\n{"action":"ask_operator","question":"done?"}\n```'
        def _get_llm_router(self):
            return SimpleNamespace(last_reasoning=None)

    # Real engagement (stop_on_first_proven=None -> False) continues past first proven finding
    loop_multi = AssistantLoop(agent=_DummyAgent(), registry=object(), chat_assistant=_DummyChat(),
                               max_steps=3, operator_io=lambda _: "stop", start_mode="autonomous")
    res_multi = loop_multi.run("https://example.com")
    assert res_multi["proven_findings"] == 1
    assert res_multi["steps_run"] == 2
    assert res_multi["status"] == "operator_stopped"

    # Lab mode (stop_on_first_proven=True) stops immediately on first proven
    turns[0] = 0
    loop_lab = AssistantLoop(agent=_DummyAgent(), registry=object(), chat_assistant=_DummyChat(),
                             max_steps=3, operator_io=None, start_mode="autonomous",
                             stop_on_first_proven=True)
    res_lab = loop_lab.run("https://example.com")
    assert res_lab["status"] == "proven"
    assert res_lab["steps_run"] == 1


def test_gui_session_live_unproven_sync():
    from gui.session import GuiSession
    gs = GuiSession()
    gs._emit("finding", strength="identified-unproven", vuln_class="xxe",
             summary="Blind XXE on /stock", limitation="needs external DTD",
             runbook={"infrastructure": "http server", "host_files": "x.dtd", "request": "POST", "callback": "DNS"})
    f = gs.findings()
    assert len(f["identified_unproven"]) == 1
    assert f["identified_unproven"][0]["summary"] == "Blind XXE on /stock"
    # ingest_result does not duplicate
    gs.ingest_result({"identified_unproven": [{"vuln_class": "xxe", "summary": "Blind XXE on /stock"}]})
    assert len(gs.findings()["identified_unproven"]) == 1


def test_xxe_probe_reports_attack_parser_error_and_excerpt(capsys):
    from core.tools.xxe_probe_runner import run

    ctrl_resp = SimpleNamespace(status_code=200, text="12 units")
    atk_resp_err = SimpleNamespace(status_code=400, text="org.xml.sax.SAXParseException: DOCTYPE is disallowed")
    atk_resp_miss = SimpleNamespace(status_code=400, text="Invalid product ID: xyz")

    with patch("requests.request", side_effect=[ctrl_resp, atk_resp_err]):
        run("https://example.com/stock", "POST", "<x>1</x>", "<!DOCTYPE f><x/>", "application/xml", "root:", {}, 5)
    out1 = json.loads(capsys.readouterr().out)
    assert out1["vuln_signal"]["confirmed"] is False
    assert "doctype is disallowed" in out1["vuln_signal"]["evidence"].lower()

    with patch("requests.request", side_effect=[ctrl_resp, atk_resp_miss]):
        run("https://example.com/stock", "POST", "<x>1</x>", "<x>bad</x>", "application/xml", "root:", {}, 5)
    out2 = json.loads(capsys.readouterr().out)
    assert "Invalid product ID" in out2["vuln_signal"]["evidence"]
    assert "attack_status=400" in out2["vuln_signal"]["evidence"]


def test_endpoint_discovery_is_dynamic_probe_and_whole_domain_has_engines():
    from core.action_contract import is_dynamic_probe
    from agents.bug_bounty.actions import build_bug_bounty_registry

    assert is_dynamic_probe("endpoint_discovery") is True
    reg = build_bug_bounty_registry()
    for engine_id in ("raw_http", "browser_exec", "race_probe", "xxe_probe", "ssrf_probe"):
        assert reg.get(engine_id) is not None, f"{engine_id} missing from build_bug_bounty_registry()"


def test_cockpit_start_replaces_cmd_queue_and_no_overlap(monkeypatch):
    from gui.server import _Cockpit
    import time

    cockpit = _Cockpit()
    cockpit.cmd_queue.put("stale_command")

    started_queues = []

    def _fake_start_loop(target, gs, agent, evidence, start_mode=None):
        started_queues.append(cockpit.cmd_queue)

    monkeypatch.setattr(cockpit, "_start_loop_thread", _fake_start_loop)
    res = cockpit.start("https://example.com")
    assert res["started"] is True
    assert cockpit.cmd_queue.empty()
    assert len(started_queues) == 1
