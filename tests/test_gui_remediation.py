"""
tests/test_gui_remediation.py

GUI cockpit remediation -- the 8 wiring bugs. Pure-Python (no FastAPI). Each test
maps to a bug: 8b scope safety, 2 non-blocking (session stays responsive while an
approval blocks), 1 stop (loop exit + killable proc + manual unblock), 3 live
findings, 6 config (cache reset + key reload + usage), 7 429/402 policy, 8a resume
restore, 4 Gate-1 forms, 5 traffic accumulation + real replay.
"""

import sys
import threading
import time

import pytest
from pydantic import BaseModel, Field

from core.scope import Scope
from core.action_contract import ActionDefinition, AIActionProposal, ActionRegistry
from core.command_executor import CommandExecutor
from core.investigation import EvidenceStore
from agents.base_agent import BaseAgent
from gui.session import GuiSession
from gui.server import build_scope
from core.assistant_loop import AssistantLoop


# === BUG 8b: real-target scope safety defaults ===

def test_real_target_scope_is_stealthy_and_scanners_off():
    s = build_scope("https://real.example/", "real")
    assert s.engagement_kind == "real"
    assert getattr(s, "stealth", None) is True
    assert getattr(s, "allow_scanners", None) is False


def test_lab_scope_may_run_loud():
    s = build_scope("https://lab.example/", "lab")
    assert s.engagement_kind == "lab"
    assert getattr(s, "allow_scanners", None) is True


# === BUG 2: an approval that blocks one thread must not freeze the session ===

def test_session_stays_responsive_while_approval_blocks():
    gs = GuiSession(config={"approval_timeout": 5})
    th = threading.Thread(target=lambda: gs.approval_callback({"action_id": "x"}))
    th.start()
    for _ in range(50):
        if gs.pending_approvals():
            break
        time.sleep(0.02)
    # While the worker is blocked, the (event-loop-equivalent) caller can still read
    # events and resolve -- the deadlock fix routes blocking work off the loop.
    assert any(e["type"] == "approval_request" for e in gs.get_events())
    assert gs.resolve_approval(gs.pending_approvals()[0], "approve") is True
    th.join(timeout=3)


# === BUG 1: STOP ===

class _MinimalAgent(BaseAgent):
    agent_type = "ctf"
    def _load_phases(self):
        self.phase_modules = []


class _FakeSess:
    def __init__(self):
        self.active_session_name = "t"
        self.state = {"autonomous_execution_history": []}
    def create_session(self, **k): pass
    def save_scope(self, *a, **k): pass
    def append_autonomous_history(self, e): self.state["autonomous_execution_history"].append(e)


def _agent():
    a = _MinimalAgent(scope=Scope(target="http://h.example/", in_scope=["h.example"],
                                  active_testing_allowed=True, active_network_allowed=True,
                                  engagement_kind="lab"), mode="automated")
    a.session_mgr = _FakeSess()
    return a


class _Chat:
    def __init__(self, responses=None):
        self._r = list(responses or [])
    def generate_raw(self, *a, **k):
        return self._r.pop(0) if self._r else "nothing"
    def _get_llm_router(self):
        r = type("R", (), {})(); r.last_reasoning = None; return r


def test_stop_check_exits_loop_immediately():
    gs = GuiSession(evidence_store=EvidenceStore())
    gs.stop()                                   # stopped BEFORE the loop starts
    loop = AssistantLoop(_agent(), ActionRegistry(agent_name="t"), _Chat(["musing"]),
                         max_steps=25, stop_check=lambda: gs.stopped, start_mode="autonomous")
    res = loop.run("http://h.example/")
    assert res["status"] == "stopped" and res["steps_run"] == 0


def test_executor_registers_and_clears_process_for_kill():
    seen = []
    ex = CommandExecutor(read_only=False)
    ex.process_callback = lambda p: seen.append(p)
    reg = ActionRegistry(agent_name="t")

    class _P(BaseModel):
        model_config = {"extra": "forbid"}
        target: str = Field("")

    reg.register(ActionDefinition(action_id="http_probe", phase="vuln_validation", description="d",
                 params_model=_P, allowed_target_kinds=["url", "domain", "ip"], command_builder="b",
                 requires_active_testing=True, network_effect="read_only", state_change="none",
                 risk_level="low"),
                 lambda p: [[sys.executable, "-c", "print('ok')"]])
    scope = Scope(target="http://h.example/", in_scope=["h.example"], active_testing_allowed=True,
                  active_network_allowed=True, engagement_kind="lab")
    ex.execute_action(proposal=AIActionProposal(decision="propose_action", action_id="http_probe",
                      target="http://h.example/", parameters={"target": "http://h.example/"}),
                      registry=reg, scope=scope, execution_history=[], mode="automated")
    assert any(p is not None for p in seen) and seen[-1] is None   # proc registered then cleared


# === BUG 3: findings written to EvidenceStore + emitted live ===

def test_record_finding_writes_to_evidence_store_and_emits():
    es = EvidenceStore()
    events = []
    chat = _Chat(['```tool\n{"action":"record_finding","vuln_class":"xxe","severity":"high",'
                  '"summary":"XXE read","evidence":"echoed the contents of /etc/hostname: ip-10-0-0-5"}\n```'])
    loop = AssistantLoop(_agent(), ActionRegistry(agent_name="t"), chat, max_steps=3,
                         start_mode="autonomous", evidence_store=es,
                         event_emitter=lambda et, **d: events.append((et, d)))
    res = loop.run("http://h.example/")
    assert res["proven_findings"] == 1
    assert any(f.strength == "proven" for f in es.findings.values())          # written live
    assert any(et == "finding" and d.get("strength") == "proven" for et, d in events)  # emitted


# === BUG 6: config cache reset + key reload + usage field ===

def test_reset_llm_service_clears_cache():
    from core.services import llm_service as L
    L._INSTANCES["default"] = object()
    L.reset_llm_service()
    assert L._INSTANCES == {}


def test_load_persisted_key_from_env_file(monkeypatch, tmp_path):
    from pathlib import Path
    import gui.server as srv
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    envp = srv._STATIC.parent / ".env"
    existed = envp.exists()
    backup = envp.read_text() if existed else None
    try:
        envp.write_text("OPENROUTER_API_KEY=sk-or-persisted\n", encoding="utf-8")
        cp = srv._Cockpit()      # __init__ calls _load_persisted_key
        import os
        assert os.environ.get("OPENROUTER_API_KEY") == "sk-or-persisted"
    finally:
        import os as _os
        _os.environ.pop("OPENROUTER_API_KEY", None)   # _Cockpit set it directly; clean it
        if backup is not None:
            envp.write_text(backup)
        elif envp.exists():
            envp.unlink()


# === BUG 7: 429/402 policy instead of crash ===

class _HTTPErr(Exception):
    def __init__(self, code): self.code = code


def test_handle_llm_error_pause_policy():
    gs = GuiSession(config={"rate_limit_policy": "pause"})
    assert gs.handle_llm_error(_HTTPErr(429)) == "pause"
    assert any(e["type"] == "rate_limit_pause" for e in gs.get_events())


def test_handle_llm_error_switch_policy():
    gs = GuiSession(config={"rate_limit_policy": "switch_ollama"})
    assert gs.handle_llm_error(_HTTPErr(402)) == "switch_ollama" and gs.degraded is True


def test_handle_llm_error_other_returns_none():
    gs = GuiSession()
    assert gs.handle_llm_error(_HTTPErr(500)) is None     # caller re-raises non-429/402


# === BUG 8a: resume restores findings into the EvidenceStore ===

def test_resume_restores_proven_finding_into_evidence_store():
    sid = f"gui_rem_{abs(hash('8a')) % 100000}"
    try:
        es1 = EvidenceStore()
        from core.investigation import Finding
        f = Finding(hypothesis_id="h", observation_ids=[], validation_ids=[], title="SSRF",
                    description="d", severity="high", affected_target="/x", evidence_summary="ami-id",
                    reproducible_steps=["POST /x"], strength="proven")
        es1.findings[f.finding_id] = f
        gs1 = GuiSession(evidence_store=es1); gs1.target = "http://h.example/"
        gs1.save(sid)
        es2 = EvidenceStore()
        gs2 = GuiSession(evidence_store=es2)
        gs2.load(sid)
        assert any(fn.strength == "proven" and fn.title == "SSRF" for fn in es2.findings.values())
        assert len(gs2.findings()["proven"]) == 1
    finally:
        import shutil
        from pathlib import Path
        shutil.rmtree(Path(".assessments") / sid, ignore_errors=True)


# === BUG 4: required params pass Gate 1 (forms) ===

def test_run_tool_missing_required_rejected_present_passes():
    agent = _agent()
    reg = ActionRegistry(agent_name="t")

    class _P(BaseModel):
        model_config = {"extra": "forbid"}
        target: str = Field("")
        hypothesis: str = Field(...)       # required

    reg.register(ActionDefinition(action_id="ssrf_probe", phase="vuln_validation", description="d",
                 params_model=_P, allowed_target_kinds=["url", "domain", "ip"], command_builder="b",
                 requires_active_testing=True, network_effect="read_only", state_change="none",
                 risk_level="low", requires_suspicion=False),
                 lambda p: [[sys.executable, "-c", "print('ok')"]])
    gs = GuiSession(evidence_store=EvidenceStore())
    gs.bind(agent, reg, target="http://h.example/")
    missing = gs.run_tool("ssrf_probe", {"target": "http://h.example/"})     # no hypothesis
    assert missing["status"] != "success"
    present = gs.run_tool("ssrf_probe", {"target": "http://h.example/", "hypothesis": "ssrf on fetch param"})
    assert present["status"] == "success"


# === BUG 5: traffic accumulates + replay uses real bytes ===

def test_traffic_accumulates_and_full_entry_recoverable():
    gs = GuiSession()
    gs.traffic_callback({"seq": 1, "turn_id": "1", "method": "GET", "url": "http://h/a",
                         "req_headers": {"X": "1"}, "req_body": ""})
    gs.traffic_callback({"seq": 2, "turn_id": "2", "method": "POST", "url": "http://h/b",
                         "req_headers": {"Content-Type": "application/json"}, "req_body": '{"a":1}'})
    rt = gs.recent_traffic()
    assert len(rt) == 2 and {e["seq"] for e in rt} == {1, 2}      # accumulated, not overwritten
    full = gs.get_traffic_entry(2)
    raw = GuiSession.traffic_entry_to_raw(full)
    assert raw.startswith("POST /b HTTP/1.1") and '{"a":1}' in raw   # real bytes for replay


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
