"""
tests/test_gui_phase2.py

GUI Phase 2 research workbench (gui/session.py additions): tool palette, Test My
Payload + replay, findings export (MD/JSON via core/risk_assessment), startup
preflight health pills, and session persistence + resume. Pure-Python -- no
FastAPI needed.

Spec's required cases: tool-palette run routes through safety, test-my-payload
fires + replays from a traffic row, findings export produces valid MD/JSON,
preflight pills reflect real tool state, session survives a backend restart.
"""

import json
import shutil
import sys

import pytest
from pydantic import BaseModel, Field

from core.scope import Scope
from core.action_contract import ActionDefinition, ActionRegistry
from core.investigation import EvidenceStore, Observation, Hypothesis, Validation
from agents.base_agent import BaseAgent
from gui.session import GuiSession


class _MinimalAgent(BaseAgent):
    agent_type = "ctf"
    def _load_phases(self):
        self.phase_modules = []


class _FakeSession:
    def __init__(self):
        self.active_session_name = "t"
        self.state = {"autonomous_execution_history": []}
    def create_session(self, **k): pass
    def save_scope(self, *a, **k): pass
    def append_autonomous_history(self, e): self.state["autonomous_execution_history"].append(e)


class _FakeExecutor:
    def __init__(self):
        self.calls = []
    def execute_action(self, proposal=None, registry=None, scope=None, execution_history=None, mode=None):
        self.calls.append(proposal)
        return {"status": "success", "results": [{"stdout": f"ran {proposal.action_id}", "argv": []}]}


def _agent(fake_exec=True, **scope_kw):
    kw = dict(target="http://h.example/", in_scope=["h.example"], active_testing_allowed=True,
              active_network_allowed=True, engagement_kind="lab")
    kw.update(scope_kw)
    a = _MinimalAgent(scope=Scope(**kw), mode="automated")
    a.session_mgr = _FakeSession()
    if fake_exec:
        a.executor = _FakeExecutor()
    return a


def _benign_registry():
    reg = ActionRegistry(agent_name="t")

    class _P(BaseModel):
        model_config = {"extra": "forbid"}
        target: str = Field("")
        payload_raw: str = Field("")
        hypothesis: str = Field("")

    for aid in ("http_probe", "raw_http"):
        reg.register(ActionDefinition(
            action_id=aid, phase="vuln_validation", description=aid, params_model=_P,
            allowed_target_kinds=["url", "domain", "ip"], command_builder="b",
            requires_active_testing=True, network_effect="read_only", state_change="none",
            risk_level="low"),
            lambda p: [[sys.executable, "-c", "print('probe-ran')"]])
    return reg


# ---------------------------------------------------------------------------
# tool palette routes through the gated executor
# ---------------------------------------------------------------------------

def test_run_tool_routes_through_executor():
    agent = _agent()
    gs = GuiSession(evidence_store=EvidenceStore())
    gs.bind(agent, _benign_registry(), target="http://h.example/")
    res = gs.run_tool("http_probe", {"target": "http://h.example/x"})
    assert res["status"] == "success"
    assert agent.executor.calls[-1].action_id == "http_probe"      # dispatched through the executor
    assert any(e["type"] == "tool_result" and e["tool"] == "http_probe" for e in gs.get_events())


def test_run_tool_out_of_scope_rejected_by_gate():
    # REAL executor: the scope gate rejects an out-of-scope target offline.
    agent = _agent(fake_exec=False)
    gs = GuiSession(evidence_store=EvidenceStore())
    gs.bind(agent, _benign_registry(), target="http://h.example/")
    res = gs.run_tool("http_probe", {"target": "http://evil.example/"})
    assert res["status"] != "success"


def test_run_tool_without_agent_is_safe_error():
    gs = GuiSession(evidence_store=EvidenceStore())
    assert gs.run_tool("http_probe", {})["status"] == "error"


# ---------------------------------------------------------------------------
# Test My Payload + replay from a traffic row
# ---------------------------------------------------------------------------

def test_test_payload_raw_dispatches_raw_http():
    agent = _agent()
    gs = GuiSession(evidence_store=EvidenceStore())
    gs.bind(agent, _benign_registry(), target="http://h.example/")
    gs.test_payload(raw="GET /x HTTP/1.1\r\nHost: h.example\r\n\r\n", target="http://h.example/x")
    prop = agent.executor.calls[-1]
    assert prop.action_id == "raw_http" and "payload_raw" in prop.parameters


def test_traffic_row_to_raw_and_replay():
    entry = {"url": "http://h.example/api?q=1", "method": "POST",
             "req_headers": {"Content-Type": "application/json"}, "req_body": '{"a":1}'}
    raw = GuiSession.traffic_entry_to_raw(entry)
    assert raw.startswith("POST /api?q=1 HTTP/1.1") and "Host: h.example" in raw and '{"a":1}' in raw
    agent = _agent()
    gs = GuiSession(evidence_store=EvidenceStore())
    gs.bind(agent, _benign_registry(), target="http://h.example/")
    gs.replay_traffic(entry)
    assert agent.executor.calls[-1].action_id == "raw_http"        # replayed through the gate


# ---------------------------------------------------------------------------
# findings export -> MD + JSON
# ---------------------------------------------------------------------------

def _proven_finding(store):
    obs = Observation(action_id="ssrf_probe", argv=["x"], raw_stdout="ok")
    store.add_observation(obs)
    hyp = Hypothesis(observation_ids=[obs.obs_id], description="SSRF via stockApi on /product/stock",
                     validation_test="ssrf_probe", vuln_class="ssrf", confidence="likely")
    store.add_hypothesis(hyp)
    store.add_validation(Validation(hypothesis_id=hyp.hyp_id, action_id="ssrf_probe", observation=obs,
                                    verdict="supports", reasoning="internal metadata returned"))
    store.record_finding(hypothesis_id=hyp.hyp_id, title="SSRF via stockApi", description="d",
                         severity="high", affected_target="/product/stock", evidence_summary="ami-id returned",
                         reproducible_steps=["POST /product/stock stockApi=http://169.254.169.254/"],
                         impact="cloud metadata", confidence=0.9)


def test_export_report_produces_valid_md_and_json():
    store = EvidenceStore()
    _proven_finding(store)
    gs = GuiSession(evidence_store=store)
    gs.target = "http://h.example/"
    gs._unproven_items.append({
        "vuln_class": "xxe", "summary": "blind XXE", "limitation": "no hosted DTD",
        "runbook": {"infrastructure": "interactsh-client", "host_files": "evil.dtd",
                    "request": "POST /stock with DOCTYPE", "callback": "OOB DNS hit"}})
    out = gs.export_report()
    assert "[PROVEN]" in out["markdown"] and "[IDENTIFIED-UNPROVEN]" in out["markdown"]
    assert "interactsh-client" in out["markdown"] and "evil.dtd" in out["markdown"]
    # JSON must be serializable and carry the findings + risk assessment.
    blob = json.dumps(out["json"], default=str)
    assert '"findings"' in blob and "risk_assessment" in out["json"]
    assert len(out["json"]["findings"]["proven"]) == 1
    assert len(out["json"]["findings"]["identified_unproven"]) == 1


# ---------------------------------------------------------------------------
# preflight health pills
# ---------------------------------------------------------------------------

def test_preflight_pills_reflect_tool_state(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-x")
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.setattr(shutil, "which", lambda b: "/usr/bin/" + b if b == "nuclei" else None)
    pills = GuiSession().preflight(live=False)
    for k in ("openrouter", "ollama", "playwright", "oob", "dalfox", "nuclei", "sqlmap", "ffuf"):
        assert k in pills and "ok" in pills[k]
    assert pills["openrouter"]["ok"] is True          # key present
    assert pills["ollama"]["ok"] is False             # no base url
    assert pills["nuclei"]["ok"] is True              # on PATH (mocked)
    assert pills["dalfox"]["ok"] is False             # not on PATH


# ---------------------------------------------------------------------------
# session persistence + resume (survives a backend restart)
# ---------------------------------------------------------------------------

def test_session_persist_and_resume(monkeypatch):
    sid = f"gui_test_{abs(hash('phase2')) % 100000}"
    try:
        es1 = EvidenceStore()
        gs1 = GuiSession(evidence_store=es1)
        gs1.target = "http://h.example/"
        gs1.set_variable("cookies", {"session": "abc"})
        gs1.set_variable("oob_server", "oast.pro")
        gs1._unproven_items.append({"vuln_class": "xxe", "summary": "s", "runbook": {}})
        gs1._emit("content", text="turn 1 reasoning")
        path = gs1.save(sid)
        assert path.endswith("gui_state.json")

        # Simulate a fresh backend: a brand-new GuiSession + EvidenceStore.
        es2 = EvidenceStore()
        gs2 = GuiSession(evidence_store=es2)
        state = gs2.load(sid)
        assert state["target"] == "http://h.example/"
        assert gs2.target == "http://h.example/"
        assert es2.get_session_auth()[0] == {"session": "abc"}       # variables restored to session_auth
        assert len(gs2._unproven_items) == 1                          # findings restored
        assert any(e.get("text") == "turn 1 reasoning" for e in gs2.get_events())   # chat restored
        assert sid in GuiSession.list_sessions()
    finally:
        from pathlib import Path
        d = Path(".assessments") / sid
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
