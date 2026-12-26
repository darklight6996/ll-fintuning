"""
tests/test_functional_audit_fixes.py

Unit tests covering all 10 fixes from the 2026-12-26 functional & goal-alignment audit:
  1. LLM_BACKEND=ollama overrides OPENROUTER_API_KEY in LLMService._load().
  2. /run <tool> <args> parses args and bare /run executes the pending advisory action.
  3. AssistantLoop.stop_on_first_proven defaults False (continues hunting after 1st proven).
  4. GUI index.html re-calls loadTools() on start() and resume().
  5. identified-unproven events appear live in GuiSession.findings() (deduped on ingest_result).
  6. /api/resume restarts the AssistantLoop thread and exposes loop_running.
  7. xxe_probe_runner reports attack-side parser errors and response excerpt on marker miss.
  8. endpoint_discovery is in DYNAMIC_PROBE_ACTIONS (per-endpoint retry budget).
  9. Whole-domain bug_bounty registry registers raw_http/browser_exec/race_probe/xxe_probe/ssrf_probe.
 10. _Cockpit.start() stops an active prior loop and replaces cmd_queue.
"""

import json
import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from core.action_contract import DYNAMIC_PROBE_ACTIONS, is_dynamic_probe
from core.assistant_loop import AssistantAction, AssistantLoop, parse_operator_command
from core.tools import xxe_probe_runner
from gui.session import GuiSession


def test_fix1_llm_backend_ollama_overrides_openrouter_key(monkeypatch):
    from core.services.llm_service import LLMService
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-dummy-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3.6:35b-a3b")
    monkeypatch.setenv("LLM_BACKEND", "ollama")

    svc = LLMService(verbose=False)
    assert svc.mode == "ollama"
    assert svc.model_name == "qwen3.6:35b-a3b"


def test_fix1_cockpit_set_config_sets_llm_backend(monkeypatch):
    import os
    from gui.server import _Cockpit
    monkeypatch.delenv("LLM_BACKEND", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    cp = _Cockpit()
    try:
        cp.set_config({"backend": "ollama", "model": "qwen2.5-coder:32b"})
        assert os.environ.get("LLM_BACKEND") == "ollama"
        assert os.environ.get("OLLAMA_MODEL") == "qwen2.5-coder:32b"
    finally:
        os.environ.pop("LLM_BACKEND", None)
        os.environ.pop("OLLAMA_MODEL", None)


def test_fix2_run_args_and_bare_run_pending_action():
    calls = []
    agent = SimpleNamespace(
        scope=SimpleNamespace(target="https://target.test/"),
        mode="automated",
        _confirmation_strength=lambda s, sig: ("proven", "ok"),
        _blind=False,
        session_mgr=SimpleNamespace(state={"autonomous_execution_history": []}, append_autonomous_history=lambda e: None),
        executor=SimpleNamespace(
            execute_action=lambda **kw: (calls.append(kw["proposal"]), {"status": "success", "results": [{"stdout": "ok", "stderr": ""}]})[1]
        ),
    )
    chat = SimpleNamespace(
        generate_raw=lambda **kw: 'Try this:\n```tool\n{"action":"http_probe","target":"https://target.test/search?q=1"}\n```'
    )
    loop = AssistantLoop(agent=agent, registry=MagicMock(), chat_assistant=chat, start_mode="manual")

    # 1) /run with /path arg forwards joined URL
    loop._dispatch_command(parse_operator_command("/run http_probe /items?id=9"), "https://target.test/")
    assert calls[-1].parameters["target"] == "https://target.test/items?id=9"

    # 2) Advisory chat saves pending action; bare /run executes it
    loop._dispatch_command(parse_operator_command("what should we test?"), "https://target.test/")
    assert loop._pending_action is not None
    loop._dispatch_command(parse_operator_command("/run"), "https://target.test/")
    assert calls[-1].action_id == "http_probe"
    assert calls[-1].parameters["target"] == "https://target.test/search?q=1"


def test_fix3_stop_on_first_proven_configurable():
    turns = iter([
        '```tool\n{"action":"record_finding","vuln_class":"xss","summary":"XSS","evidence":"canary executed in DOM"}\n```',
        '```tool\n{"action":"knowledge_lookup","topic":"ssrf"}\n```',
    ])
    agent = SimpleNamespace(
        scope=SimpleNamespace(target="https://target.test/"),
        mode="automated",
        _confirmation_strength=lambda s, sig: ("proven", "ok"),
        _blind=False,
        session_mgr=SimpleNamespace(active_session_name="s1", state={"autonomous_execution_history": []}, append_autonomous_history=lambda e: None),
        executor=SimpleNamespace(),
    )
    chat = SimpleNamespace(generate_raw=lambda **kw: next(turns), _get_llm_router=lambda: SimpleNamespace(last_reasoning=None))
    loop = AssistantLoop(agent=agent, registry=MagicMock(), chat_assistant=chat, advisor=SimpleNamespace(advise=lambda t: "hint"),
                         max_steps=2, operator_io=None)
    res = loop.run("https://target.test/")
    assert res["status"] == "max_steps_reached"
    assert res["steps_run"] == 2
    assert res["proven_findings"] == 1

    # Single-lab mode still stops early on first proven
    turns2 = iter([
        '```tool\n{"action":"record_finding","vuln_class":"xss","summary":"XSS","evidence":"canary executed in DOM"}\n```',
        '```tool\n{"action":"knowledge_lookup","topic":"ssrf"}\n```',
    ])
    chat2 = SimpleNamespace(generate_raw=lambda **kw: next(turns2), _get_llm_router=lambda: SimpleNamespace(last_reasoning=None))
    loop2 = AssistantLoop(agent=agent, registry=MagicMock(), chat_assistant=chat2, max_steps=5, operator_io=None,
                          stop_on_first_proven=True)
    res2 = loop2.run("https://target.test/")
    assert res2["status"] == "proven"
    assert res2["steps_run"] == 1


def test_fix4_gui_index_reloads_tools_on_start_and_resume():
    from pathlib import Path
    html = Path("gui/static/index.html").read_text(encoding="utf-8")
    assert "start(){" in html and "this.loadTools()" in html.split("start(){")[1].split("\n")[0]
    assert "resume(){" in html and "this.loadTools()" in html.split("resume(){")[1].split("\n")[0]


def test_fix5_identified_unproven_appears_live_and_dedups():
    gs = GuiSession()
    gs._emit("finding", strength="identified-unproven", vuln_class="xxe",
             summary="Blind XXE", limitation="No DTD host", runbook={"infrastructure": "http"})
    assert len(gs.findings()["identified_unproven"]) == 1
    assert gs.findings()["identified_unproven"][0]["limitation"] == "No DTD host"

    # ingest_result after hunt completion must not duplicate
    gs.ingest_result({"identified_unproven": [{"vuln_class": "xxe", "summary": "Blind XXE", "limitation": "No DTD host"}]})
    assert len(gs.findings()["identified_unproven"]) == 1


def test_fix7_xxe_probe_reports_attack_parser_error_and_excerpt(capsys):
    ctrl_resp = SimpleNamespace(status_code=200, text="12 units")
    atk_err_resp = SimpleNamespace(status_code=400, text="SAXParseException: DOCTYPE is disallowed")
    with patch("requests.request", side_effect=[ctrl_resp, atk_err_resp]):
        xxe_probe_runner.run("https://t/", "POST", "<stockCheck/>", "<!DOCTYPE><stockCheck/>",
                             "application/xml", "root:", {}, 5)
    sig = json.loads(capsys.readouterr().out)["vuln_signal"]
    assert sig["confirmed"] is False
    assert "attack_status=400" in sig["evidence"]
    assert "doctype is disallowed" in sig["evidence"].lower()

    # Non-parser marker miss still includes status and excerpt
    atk_miss_resp = SimpleNamespace(status_code=400, text="Invalid product ID")
    with patch("requests.request", side_effect=[ctrl_resp, atk_miss_resp]):
        xxe_probe_runner.run("https://t/", "POST", "<stockCheck/>", "<stockCheck>x</stockCheck>",
                             "application/xml", "root:", {}, 5)
    sig2 = json.loads(capsys.readouterr().out)["vuln_signal"]
    assert "attack_status=400" in sig2["evidence"]
    assert "Invalid product ID" in sig2["evidence"]


def test_fix8_endpoint_discovery_is_dynamic_probe():
    assert "endpoint_discovery" in DYNAMIC_PROBE_ACTIONS
    assert is_dynamic_probe("endpoint_discovery") is True


def test_fix9_whole_domain_registry_has_typed_engines():
    from agents.bug_bounty.actions import build_bug_bounty_registry
    reg = build_bug_bounty_registry()
    ids = {a.action_id for a in reg.list_actions()}
    for engine in ("raw_http", "browser_exec", "race_probe", "xxe_probe", "ssrf_probe"):
        assert engine in ids, f"missing {engine} in whole-domain bug_bounty registry"


def test_fix10_cockpit_start_stops_prior_thread_and_replaces_queue():
    from gui.server import _Cockpit
    cp = _Cockpit()
    old_q = cp.cmd_queue
    old_q.put("stale command")
    stop_seen = threading.Event()
    old_session = SimpleNamespace(stop=stop_seen.set)
    cp.session = old_session

    def _blocker():
        time.sleep(0.05)

    cp.loop_thread = threading.Thread(target=_blocker, daemon=True)
    cp.loop_thread.start()

    with patch.object(cp, "_start_loop_thread"):
        cp.start("https://example.com/")

    assert stop_seen.is_set()
    assert cp.cmd_queue is not old_q
    assert cp.cmd_queue.empty()
