"""
tests/test_gui_backend.py

GUI Phase 1 backend core (gui/session.py) + the pluggable Tier-2 approval hook in
CommandExecutor (Gate 9) + the in-proxy turn-tagged traffic recorder. All
pure-Python -- no FastAPI needed, so the full suite stays green without the web
stack installed.

Covers the spec's required cases: approval-callback resume (approve/edit/reject),
egress traffic callback emits turn-tagged rows, STOP kills the PID, variables
round-trip to EvidenceStore.session_auth, and the 429/402 policy switch.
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
from core.egress_proxy import EgressPolicy, EgressProxy
from gui.session import GuiSession


# ---------------------------------------------------------------------------
# CRITICAL FIX: pluggable Tier-2 approval callback in CommandExecutor Gate 9
# ---------------------------------------------------------------------------

class _CredParams(BaseModel):
    model_config = {"extra": "forbid"}
    target: str = Field(...)


def _tier1_real_registry(stdout="ran-original"):
    reg = ActionRegistry(agent_name="t")
    reg.register(ActionDefinition(
        action_id="cred_read", phase="vuln_validation", description="sensitive read (Tier 1)",
        params_model=_CredParams, allowed_target_kinds=["ip", "domain", "url"],
        command_builder="b", requires_active_testing=False, network_effect="read_only",
        state_change="credential_access", risk_level="high", requires_suspicion=False),
        lambda p: [[sys.executable, "-c", f"print('{stdout}')"]])
    return reg


def _real_scope():
    return Scope(target="10.0.0.5", in_scope=["10.0.0.5"], active_testing_allowed=True,
                 active_network_allowed=True, state_changes_allowed=True)   # no engagement_kind -> real


def _exec(callback):
    ex = CommandExecutor(read_only=False)
    ex.approval_callback = callback
    return ex.execute_action(
        proposal=AIActionProposal(decision="propose_action", action_id="cred_read",
                                  target="10.0.0.5", parameters={"target": "10.0.0.5"}),
        registry=_tier1_real_registry(), scope=_real_scope(), execution_history=[], mode="automated")


def test_gate9_approval_callback_approve_runs():
    res = _exec(lambda req: {"decision": "approve"})
    assert res["status"] == "success"
    assert res["approval_record"]["approved_by"] == "operator_gui"


def test_gate9_approval_callback_reject_declines():
    res = _exec(lambda req: {"decision": "reject"})
    assert res["status"] == "declined" and res["rejection_category"] == "approval_denied"


def test_gate9_approval_callback_edit_runs_modified_argv():
    edited = [[sys.executable, "-c", "print('ran-EDITED')"]]
    res = _exec(lambda req: {"decision": "edit", "argv": edited})
    assert res["status"] == "success"
    assert res["approval_record"]["approved_by"] == "operator_gui_edited"
    assert any("ran-EDITED" in (r.get("stdout") or "") for r in res.get("results", []))


def test_gate9_callback_receives_request_context():
    seen = {}
    _exec(lambda req: seen.update(req) or {"decision": "reject"})
    assert seen.get("action_id") == "cred_read" and seen.get("risk_tier") == 1
    assert seen.get("target") != "lab" and isinstance(seen.get("argv_or_code"), list)


def test_lab_still_auto_approves_without_consulting_callback():
    # A lab Tier-2 with the opt-in must NOT reach the callback (auto-approve fires first).
    import os
    reg = ActionRegistry(agent_name="t")
    reg.register(ActionDefinition(
        action_id="self_script", phase="vuln_validation", description="model probe",
        params_model=_CredParams, allowed_target_kinds=["ip"], command_builder="b",
        requires_active_testing=True, network_effect="active", state_change="none",
        risk_level="high"),
        lambda p: [[sys.executable, "-c", "print('lab-auto')"]])
    lab = Scope(target="10.0.0.5", in_scope=["10.0.0.5"], active_testing_allowed=True,
                active_network_allowed=True, engagement_kind="lab")
    os.environ["PENTEST_LAB_AUTO_APPROVE"] = "1"
    try:
        ex = CommandExecutor(read_only=False)
        ex.approval_callback = lambda req: (_ for _ in ()).throw(AssertionError("callback must not fire on lab auto-approve"))
        res = ex.execute_action(
            proposal=AIActionProposal(decision="propose_action", action_id="self_script",
                                      target="10.0.0.5", parameters={"target": "10.0.0.5"}),
            registry=reg, scope=lab, execution_history=[], mode="automated")
    finally:
        os.environ.pop("PENTEST_LAB_AUTO_APPROVE", None)
    assert res["status"] == "success" and res["approval_record"]["approved_by"] in ("lab_auto_approve", "lab_dangerous_auto")


# ---------------------------------------------------------------------------
# GuiSession approval (blocking) resume
# ---------------------------------------------------------------------------

def test_gui_session_approval_blocks_then_resolves():
    gs = GuiSession(config={"approval_timeout": 5})
    result = {}

    def worker():
        result["decision"] = gs.approval_callback({"action_id": "cred_read", "risk_tier": 1})

    th = threading.Thread(target=worker)
    th.start()
    # wait for the pending approval to register, then resolve it
    for _ in range(50):
        if gs.pending_approvals():
            break
        time.sleep(0.02)
    req_id = gs.pending_approvals()[0]
    assert gs.resolve_approval(req_id, "approve") is True
    th.join(timeout=3)
    assert result["decision"]["decision"] == "approve"


def test_gui_session_approval_edit_carries_argv():
    gs = GuiSession(config={"approval_timeout": 5})
    out = {}
    th = threading.Thread(target=lambda: out.update(decision=gs.approval_callback({"a": 1})))
    th.start()
    for _ in range(50):
        if gs.pending_approvals():
            break
        time.sleep(0.02)
    gs.resolve_approval(gs.pending_approvals()[0], "edit", argv=[["x"]])
    th.join(timeout=3)
    assert out["decision"]["decision"] == "edit" and out["decision"]["argv"] == [["x"]]


# ---------------------------------------------------------------------------
# in-proxy turn-tagged traffic recorder
# ---------------------------------------------------------------------------

def test_proxy_records_turn_tagged_traffic_and_calls_back():
    scope = Scope(target="http://h.example/", in_scope=["h.example"], active_testing_allowed=True)
    px = EgressProxy(EgressPolicy.from_scope(scope, target_kind="lab"))
    captured = []
    px.traffic_callback = captured.append
    px.set_turn("turn-7")
    px._record_traffic(kind="http", method="GET", url="http://h.example/x", host="h.example", status=200)
    assert captured and captured[0]["turn_id"] == "turn-7" and captured[0]["method"] == "GET"
    assert px.recent_traffic()[-1]["url"] == "http://h.example/x"


def test_gui_session_traffic_callback_emits_event():
    gs = GuiSession()
    gs.traffic_callback({"seq": 1, "turn_id": "t3", "kind": "http", "method": "POST",
                         "url": "http://h/x", "status": 201})
    evs = [e for e in gs.get_events() if e["type"] == "traffic"]
    assert evs and evs[-1]["turn_id"] == "t3" and evs[-1]["method"] == "POST"


# ---------------------------------------------------------------------------
# STOP kills the PID
# ---------------------------------------------------------------------------

def test_stop_kills_registered_process():
    gs = GuiSession()

    class _Proc:
        def __init__(self): self.killed = False
        def kill(self): self.killed = True

    p = _Proc()
    gs.register_process(p)
    res = gs.stop()
    assert p.killed is True and res["killed_process"] is True and gs.stopped is True


# ---------------------------------------------------------------------------
# variables round-trip to EvidenceStore.session_auth (no parallel store)
# ---------------------------------------------------------------------------

def test_variables_round_trip_to_session_auth(monkeypatch):
    for v in ("PENTEST_SESSION_COOKIES", "PENTEST_SESSION_HEADERS", "PENTEST_OOB_SERVER"):
        monkeypatch.delenv(v, raising=False)
    es = EvidenceStore()
    gs = GuiSession(evidence_store=es)
    gs.set_variable("cookies", {"session": "abc123"})
    gs.set_variable("headers", {"Authorization": "Bearer T"})
    gs.set_variable("oob_server", "oast.pro")
    cookies, headers = es.get_session_auth()
    assert cookies == {"session": "abc123"} and headers == {"Authorization": "Bearer T"}
    import os
    assert os.environ.get("PENTEST_SESSION_COOKIES")           # exported for the runners
    assert os.environ.get("PENTEST_OOB_SERVER") == "oast.pro"
    v = gs.get_variables()
    assert v["cookies"]["session"] == "abc123" and v["oob_server"] == "oast.pro"


def test_set_unknown_variable_raises():
    gs = GuiSession(evidence_store=EvidenceStore())
    with pytest.raises(ValueError):
        gs.set_variable("nonsense", "x")


# ---------------------------------------------------------------------------
# 429/402 policy switch (never a silent downgrade)
# ---------------------------------------------------------------------------

def test_rate_limit_policy_pause():
    gs = GuiSession(config={"rate_limit_policy": "pause"})
    assert gs.rate_limit_decision(429) == "pause"
    assert gs.degraded is False
    assert any(e["type"] == "rate_limit_pause" for e in gs.get_events())


def test_rate_limit_policy_switch_ollama_sets_degraded_banner():
    gs = GuiSession(config={"rate_limit_policy": "switch_ollama"})
    assert gs.rate_limit_decision(402) == "switch_ollama"
    assert gs.degraded is True
    assert any(e["type"] == "degraded_banner" for e in gs.get_events())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
