"""
tests/test_d2_oob.py

BUILD SPEC v1 workstream D2 -- out-of-band (OOB) interaction capability to CONFIRM
blind/OOB vulnerabilities the in-band typed engines cannot (the ssrf_probe blind
gap, blind XXE->SSRF).

D2 is a CLIENT to an existing OOB service (interactsh by default), NOT a
self-hosted listener -- so there is no listener of ours to stand up or secure.
These tests MOCK the OOB client's service seam (_fetch_interactions) and never
touch a real server or the network.

Covered (the spec's required cases):
  * a probe injects a UNIQUE token, the mock reports an interaction for it, the
    engine's verdict is confirmed -> PROVEN via the trusted-engine strength path;
  * NO interaction within the timeout -> stays a LEAD (not a false negative);
  * two CONCURRENT tokens never cross-attribute;
  * an OOB-confirmed Tier-1 action on a REAL target STILL PAUSES at the gate
    (D2 respects E1/E3; it does not open a bypass);
  * the channel-unavailable path is a VISIBLE lead, not a silent no-callback.
"""

import json
import sys

import pytest
from pydantic import BaseModel, Field

from core.scope import Scope
from core.action_contract import ActionDefinition, AIActionProposal, ActionRegistry
from core.command_executor import CommandExecutor
from core.tools import ssrf_probe_runner as ssrf
from core.tools import xxe_probe_runner as xxe
from core.tools.oob_client import (
    InteractshClient, OOBInteraction, OOBToken, OOBUnavailable, get_oob_client, reset_oob_client,
)
from agents.base_agent import BaseAgent


# ---------------------------------------------------------------------------
# A mocked-service client: registration is faked, _fetch_interactions is the
# single seam the "server" feeds through -- no network, no crypto.
# ---------------------------------------------------------------------------

def _preregistered_client(interactions=None):
    c = InteractshClient(server="oast.example", poll_timeout=1, poll_interval=0)
    c._registered = True
    c._correlation_id = "c" * 20
    c._secret = "secret"
    c._feed = list(interactions or [])
    c._fetch_interactions = lambda: c._feed            # the mocked service seam
    return c


def _raw(full_id, protocol="http", source="10.1.2.3", ts="2026-11-30T00:00:00Z"):
    return {"full-id": full_id, "unique-id": full_id, "protocol": protocol,
            "remote-address": source, "timestamp": ts}


# ===========================================================================
# OOB client: mint uniqueness, strict correlation, no cross-attribution
# ===========================================================================

def test_mint_produces_unique_hosts_on_the_configured_server():
    c = _preregistered_client()
    a, b = c.mint(), c.mint()
    assert a.token != b.token                       # unique correlation handles
    assert a.host.endswith(".oast.example") and b.host.endswith(".oast.example")
    assert a.host.startswith(c._correlation_id)     # routable to this session
    assert a.url == f"http://{a.host}/"


def test_poll_returns_only_this_tokens_interaction():
    c = _preregistered_client()
    tok = c.mint()
    c._feed = [_raw(tok.token)]
    hits = c.poll(tok.token, timeout=0)
    assert len(hits) == 1
    assert isinstance(hits[0], OOBInteraction)
    assert hits[0].token == tok.token and hits[0].protocol == "http"


def test_no_interaction_within_timeout_is_empty():
    c = _preregistered_client()
    tok = c.mint()
    c._feed = []                                    # service saw nothing
    assert c.poll(tok.token, timeout=0) == []


def test_two_concurrent_tokens_do_not_cross_attribute():
    c = _preregistered_client()
    tok_a, tok_b = c.mint(), c.mint()
    # The service has an interaction for BOTH tokens in the same poll payload.
    c._feed = [_raw(tok_a.token, source="10.0.0.1"), _raw(tok_b.token, source="10.0.0.2")]
    a_hits = c.poll(tok_a.token, timeout=0)
    b_hits = c.poll(tok_b.token, timeout=0)
    assert [h.token for h in a_hits] == [tok_a.token]
    assert [h.token for h in b_hits] == [tok_b.token]
    assert a_hits[0].source == "10.0.0.1" and b_hits[0].source == "10.0.0.2"


def test_match_is_strict_about_foreign_tokens():
    assert InteractshClient._match("abc123", _raw("abc123")) is not None
    assert InteractshClient._match("abc123", _raw("totallydifferent")) is None
    assert InteractshClient._match("", _raw("abc123")) is None


def test_mint_raises_when_oob_disabled(monkeypatch):
    monkeypatch.setenv("PENTEST_DISABLE_OOB", "1")
    with pytest.raises(OOBUnavailable):
        InteractshClient(server="oast.example").mint()


def test_server_host_strips_scheme_for_the_egress_allowlist_hook():
    assert InteractshClient(server="https://oast.pro/").server_host == "oast.pro"


# ===========================================================================
# Engine verdict signals: interaction -> PROVEN, none -> LEAD, unavailable -> LEAD
# ===========================================================================

def _it(protocol="http"):
    return OOBInteraction(token="t", protocol=protocol, timestamp="2026-11-30T00:00:00Z", source="10.1.2.3")


def test_ssrf_oob_signal_interaction_is_confirmed():
    sig = ssrf._oob_signal([_it("dns")], timeout=20, host="x.oast")
    assert sig["confirmed"] is True and sig["vuln_class"] == "ssrf"
    assert "strength" not in sig                      # plain confirmed -> trusted -> proven


def test_ssrf_oob_signal_no_interaction_is_lead():
    sig = ssrf._oob_signal([], timeout=20, host="x.oast")
    assert sig["confirmed"] is False and sig["strength"] == "lead"


def test_ssrf_oob_signal_unavailable_is_visible_lead():
    sig = ssrf._oob_signal([], timeout=20, host="x", unavailable_reason="cryptography not available")
    assert sig["confirmed"] is False and sig["strength"] == "lead"
    assert "unavailable" in sig["summary"] and "cryptography" in sig["summary"]


def test_xxe_oob_signal_interaction_is_confirmed():
    sig = xxe._oob_signal([_it("http")], timeout=20, host="x.oast")
    assert sig["confirmed"] is True and sig["vuln_class"] == "xxe" and "strength" not in sig


def test_xxe_oob_signal_no_interaction_is_lead():
    sig = xxe._oob_signal([], timeout=20, host="x.oast")
    assert sig["confirmed"] is False and sig["strength"] == "lead"


# ===========================================================================
# End-to-end runner (mock client + mock requests): token injected, polled,
# verdict emitted on stdout.
# ===========================================================================

class _FakeClient:
    def __init__(self, interactions):
        self._interactions = interactions
        self.minted = None

    def mint(self):
        self.minted = OOBToken(token="c" * 20 + "deadbeef0001", host="c" * 20 + "deadbeef0001.oast.example",
                               url="http://" + "c" * 20 + "deadbeef0001.oast.example/")
        return self.minted

    def poll(self, token, timeout=None, interval=None):
        assert token == self.minted.token          # engine polls the token it injected
        return self._interactions


def _mock_requests(monkeypatch):
    import types
    fake = types.ModuleType("requests")
    fake.request = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no network in test"))
    monkeypatch.setitem(sys.modules, "requests", fake)


def test_ssrf_run_oob_emits_confirmed_when_interaction_seen(monkeypatch, capsys):
    _mock_requests(monkeypatch)
    client = _FakeClient([_it("dns")])
    ssrf.run_oob("http://t.example/fetch", "GET", "url", None, "application/json", None, 1, client=client)
    out = capsys.readouterr().out.strip().splitlines()[-1]
    sig = json.loads(out)["vuln_signal"]
    assert sig["confirmed"] is True and sig["vuln_class"] == "ssrf"


def test_ssrf_run_oob_emits_lead_when_no_interaction(monkeypatch, capsys):
    _mock_requests(monkeypatch)
    client = _FakeClient([])
    ssrf.run_oob("http://t.example/fetch", "GET", "url", None, "application/json", None, 1, client=client)
    sig = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["vuln_signal"]
    assert sig["confirmed"] is False and sig["strength"] == "lead"


def test_xxe_run_oob_requires_oob_placeholder(monkeypatch, capsys):
    _mock_requests(monkeypatch)
    client = _FakeClient([_it("http")])
    xxe.run_oob("http://t.example/xml", "POST", "<root>no placeholder</root>",
                "application/xml", {}, 1, client=client)
    sig = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["vuln_signal"]
    assert sig["confirmed"] is False and sig["strength"] == "lead"
    assert "{OOB}" in sig["summary"]


def test_xxe_run_oob_confirms_when_entity_resolves(monkeypatch, capsys):
    _mock_requests(monkeypatch)
    client = _FakeClient([_it("http")])
    body = '<!DOCTYPE r [<!ENTITY x SYSTEM "{OOB}">]><r>&x;</r>'
    xxe.run_oob("http://t.example/xml", "POST", body, "application/xml", {}, 1, client=client)
    sig = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["vuln_signal"]
    assert sig["confirmed"] is True and sig["vuln_class"] == "xxe"


# ===========================================================================
# D1/F confirmation: a confirmed OOB signal -> PROVEN; a lead -> stays LEAD
# ===========================================================================

class _MinimalAgent(BaseAgent):
    agent_type = "ctf"

    def _load_phases(self):
        self.phase_modules = []


def _agent():
    return _MinimalAgent(scope=Scope(target="local", active_testing_allowed=True,
                                     state_changes_allowed=True), mode="automated")


def test_confirmed_oob_signal_is_proven_strength():
    agent = _agent()
    sig = ssrf._oob_signal([_it("dns")], timeout=20, host="x.oast")
    strength, _ = agent._confirmation_strength("ssrf_probe", sig)
    assert strength == "proven"


def test_no_hit_oob_signal_is_unconfirmed_so_no_finding_is_recorded():
    # The no-hit OOB verdict is confirmed=False -> base_agent's confirmation path
    # returns BEFORE recording any Finding, so a blind finding "stays a lead"
    # (never upgraded to proven on a miss). This is the honest not-a-false-negative.
    sig = ssrf._oob_signal([], timeout=20, host="x.oast")
    assert sig["confirmed"] is False and sig["strength"] == "lead"


def test_self_script_oob_lead_is_not_promoted_to_proven():
    # D2 is also callable by self_script-authored probes. A model-authored probe
    # that self-reports a 'lead' (e.g. an OOB miss) must NOT be promoted to proven
    # by the confirmation layer -- model-authored actions are scrutinised.
    agent = _agent()
    sig = {"confirmed": True, "vuln_class": "ssrf", "severity": "low",
           "strength": "lead", "summary": "suggestive only, no out-of-band interaction observed"}
    strength, _ = agent._confirmation_strength("self_script", sig)
    assert strength == "lead"


# ===========================================================================
# Tier gate (E1/E3): an OOB-confirmed Tier-1 action on a REAL target PAUSES.
# D2 adds no bypass -- the same gate governs it.
# ===========================================================================

class _CredParams(BaseModel):
    model_config = {"extra": "forbid"}
    target: str = Field(...)


def _tier1_registry():
    reg = ActionRegistry(agent_name="test")
    defn = ActionDefinition(
        action_id="oob_metadata_read",
        phase="vuln_validation",
        description="OOB SSRF that reads live cloud-metadata credentials (Tier 1 sensitive read).",
        params_model=_CredParams,
        allowed_target_kinds=["ip", "domain"],
        command_builder="build_oob_metadata_read",
        requires_active_testing=False,
        network_effect="read_only",
        state_change="credential_access",       # sensitive read -> Tier 1
        risk_level="high",
        requires_suspicion=False,
    )
    reg.register(defn, lambda p: [[sys.executable, "-c", "print('ok')"]])
    return reg


def test_tier1_oob_action_on_real_target_pauses_at_the_gate():
    ex = CommandExecutor(read_only=False)
    # A REAL engagement (NOT engagement_kind='lab') + no interactive approver.
    real_scope = Scope(target="10.0.0.5", in_scope=["10.0.0.5"],
                       active_testing_allowed=True, active_network_allowed=True,
                       state_changes_allowed=True)
    res = ex.execute_action(
        proposal=AIActionProposal(decision="propose_action", action_id="oob_metadata_read",
                                  target="10.0.0.5", parameters={"target": "10.0.0.5"}),
        registry=_tier1_registry(), scope=real_scope,
        execution_history=[], mode="automated")
    assert res["status"] == "pending_approval"
    assert res["rejection_category"] == "awaiting_human_approval"
    assert res["risk_tier"] == 1
    assert res["target_kind"] != "lab"


def test_get_oob_client_singleton_and_reset():
    reset_oob_client()
    a = get_oob_client()
    b = get_oob_client()
    assert a is b
    reset_oob_client()
    assert get_oob_client() is not a


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
