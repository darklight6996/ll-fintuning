"""
tests/test_dc1_capability.py

BUILD SPEC v1 workstream DC-1 -- the "unleash": stop the global kill-switches
from killing capability across a whole run, and ungate the deterministic typed
engines. Three independent fixes, each tested both directions (the loosened case
works AND the anti-thrash intent still fires):

  DC-A  retry budget scoped per (action_id, endpoint/param) for dynamic probes;
        one-shot recon sweeps keep the GLOBAL cap.
  DC-B  saturation guards (per-focus, per-class) keyed on an endpoint signature
        so a broad-recon obs_id can't block legitimate work on a new endpoint;
        genuine repetition on ONE endpoint still trips.
  DC-J  deterministic typed engines register REGARDLESS of
        PENTEST_ENABLE_SELF_SCRIPTING; only arbitrary-code self_script stays
        behind the flag.

MUST-PRESERVE unaffected: the risk-tier gate, egress proxy, scope-lock, human
approval for Tier 2, and the stall detector all still run; this only loosens
retry/saturation SCOPING and engine REGISTRATION.
"""

import sys
from pydantic import BaseModel, Field

from core.scope import Scope
from core.action_contract import (
    ActionDefinition, AIActionProposal, ActionRegistry,
    endpoint_scope_key, call_fingerprint_key, is_dynamic_probe, PER_ENDPOINT_RETRY_CAP,
)
from core.command_executor import CommandExecutor
from core.investigation import EvidenceStore, Observation
from agents.base_agent import BaseAgent


# ===========================================================================
# DC-A -- per-endpoint retry scoping (command_executor Gate 0)
# ===========================================================================

class _DynParams(BaseModel):
    model_config = {"extra": "forbid"}
    target: str = Field(...)
    url: str = ""


def _dyn_registry(action_id, max_retries=2):
    reg = ActionRegistry(agent_name="test")
    defn = ActionDefinition(
        action_id=action_id,
        phase="recon",
        description="dynamic probe" if is_dynamic_probe(action_id) else "sweep",
        params_model=_DynParams,
        allowed_target_kinds=["ip", "domain"],
        command_builder=f"build_{action_id}",
        max_retries=max_retries,
    )
    reg.register(defn, lambda p: [[sys.executable, "-c", "print('ok')"]])
    return reg


def _scope():
    return Scope(target="10.0.0.5", in_scope=["10.0.0.5"],
                 active_testing_allowed=True, active_network_allowed=True)


def _dyn_proposal(action_id, url):
    params = {"target": "10.0.0.5", "url": url}
    return AIActionProposal(decision="propose_action", action_id=action_id,
                            target="10.0.0.5", parameters=params)


def _hist_entry(action_id, url):
    params = {"target": "10.0.0.5", "url": url}
    return {
        "action_id": action_id,
        "status": "failed",
        # Gate 0 compares against the DEDUPE-AWARE call fingerprint (OB-2).
        "endpoint_scope": call_fingerprint_key(action_id, "10.0.0.5", params),
    }


def test_dca_dynamic_probe_exhausted_on_endpoint_a():
    """A dynamic probe used up to its per-endpoint cap on endpoint A is rejected
    for a FURTHER attempt on endpoint A."""
    ex = CommandExecutor(read_only=False)
    url_a = "https://10.0.0.5/alpha"
    history = [_hist_entry("http_probe", url_a) for _ in range(PER_ENDPOINT_RETRY_CAP)]
    res = ex.execute_action(proposal=_dyn_proposal("http_probe", url_a),
                            registry=_dyn_registry("http_probe"), scope=_scope(),
                            execution_history=history, mode="automated")
    assert res["status"] == "rejected"
    assert res["rejection_category"] == "retry_budget_exhausted"


def test_dca_same_engine_still_available_on_endpoint_b():
    """The engine exhausted on endpoint A is STILL available on endpoint B --
    a different endpoint/param gets a fresh budget (the core DC-A win)."""
    ex = CommandExecutor(read_only=False)
    url_a = "https://10.0.0.5/alpha"
    url_b = "https://10.0.0.5/beta"
    history = [_hist_entry("http_probe", url_a) for _ in range(PER_ENDPOINT_RETRY_CAP)]
    res = ex.execute_action(proposal=_dyn_proposal("http_probe", url_b),
                            registry=_dyn_registry("http_probe"), scope=_scope(),
                            execution_history=history, mode="automated")
    # Must at least clear Gate 0; it is NOT the exhausted endpoint.
    assert res.get("rejection_category") != "retry_budget_exhausted"
    assert res["status"] == "success", res.get("rejection_reason")


def test_dca_recon_sweep_still_hits_global_cap():
    """A one-shot recon sweep (subdomain_enum) is NOT a dynamic probe -- it keeps
    the GLOBAL per-action_id cap, so re-running it still exhausts globally."""
    assert not is_dynamic_probe("subdomain_enum")
    ex = CommandExecutor(read_only=False)
    history = [
        {"action_id": "subdomain_enum", "status": "failed"},
        {"action_id": "subdomain_enum", "status": "failed"},
    ]
    res = ex.execute_action(
        proposal=AIActionProposal(decision="propose_action", action_id="subdomain_enum",
                                  target="10.0.0.5", parameters={"target": "10.0.0.5"}),
        registry=_dyn_registry("subdomain_enum", max_retries=2), scope=_scope(),
        execution_history=history, mode="automated")
    assert res["status"] == "rejected"
    assert res["rejection_category"] == "retry_budget_exhausted"


def test_dca_scope_key_is_dedupe_aware_payload_fingerprint():
    """OB-2 (2026-12-30): endpoint_scope_key now keys on action + a fingerprint of
    the PAYLOAD. A byte-identical call shares a budget (dumb repeat -> trips the
    cap); a DIFFERENT payload against the same endpoint/param gets its OWN fresh
    budget (legitimate iteration); a different endpoint differs too. (This
    deliberately reverses the earlier path+param-NAME keying, which collapsed all
    payload variants on one param into one bucket and starved single-param fuzzing.)"""
    ident1 = call_fingerprint_key("self_script", "h", {"code": "requests.get('https://h/login?user=1')"})
    ident2 = call_fingerprint_key("self_script", "h", {"code": "requests.get('https://h/login?user=1')"})
    diff_payload = call_fingerprint_key("self_script", "h", {"code": "requests.get('https://h/login?user=2')"})
    diff_endpoint = call_fingerprint_key("self_script", "h", {"code": "requests.get('https://h/admin')"})
    assert ident1 == ident2          # byte-identical call -> same bucket (repeat is budgeted)
    assert ident1 != diff_payload    # NEW payload, same endpoint/param -> fresh bucket (OB-2 win)
    assert ident1 != diff_endpoint   # different endpoint -> fresh bucket


def test_endpoint_scope_key_is_the_dcb_signature_that_collapses_payloads():
    """GUARD: endpoint_scope_key is the DC-B saturation SIGNATURE, NOT the retry
    budget. It must keep COLLAPSING payload variants on the same endpoint/param
    into one key (so tunnel vision on one endpoint still trips), while
    distinguishing a different endpoint. (Do not 'fix' it to be payload-aware --
    that is call_fingerprint_key's job; see test above.)"""
    a1 = endpoint_scope_key("self_script", "h", {"code": "requests.get('https://h/login?user=1')"})
    a2 = endpoint_scope_key("self_script", "h", {"code": "import x\nrequests.get('https://h/login?user=2')"})
    b = endpoint_scope_key("self_script", "h", {"code": "requests.get('https://h/admin')"})
    assert a1 == a2          # same endpoint+param, different value -> SAME signature (collapses)
    assert a1 != b           # different endpoint -> different signature


def test_ob2_distinct_payloads_on_one_param_do_not_exhaust():
    """OB-2 core win: many DISTINCT payloads against the SAME endpoint+param must
    NOT exhaust the budget -- this is legitimate single-param fuzzing (the live
    AngularJS run tried dozens of ?search= payloads). Each distinct payload is its
    own bucket, so a brand-new payload still runs even after many prior ones."""
    ex = CommandExecutor(read_only=False)
    base = "https://10.0.0.5/?search="
    history = [_hist_entry("http_probe", base + f"payload{i}") for i in range(25)]  # 25 distinct
    res = ex.execute_action(proposal=_dyn_proposal("http_probe", base + "payloadNEW"),
                            registry=_dyn_registry("http_probe"), scope=_scope(),
                            execution_history=history, mode="automated")
    assert res.get("rejection_category") != "retry_budget_exhausted"
    assert res["status"] == "success", res.get("rejection_reason")


def test_ob2_byte_identical_repeat_still_trips_the_cap():
    """OB-2 preserves DC-A's intent: re-issuing the BYTE-IDENTICAL call still trips
    the (small) cap, so dumb thrashing of a dead action is still killed."""
    ex = CommandExecutor(read_only=False)
    url = "https://10.0.0.5/?search=samepayload"
    history = [_hist_entry("http_probe", url) for _ in range(PER_ENDPOINT_RETRY_CAP)]
    res = ex.execute_action(proposal=_dyn_proposal("http_probe", url),
                            registry=_dyn_registry("http_probe"), scope=_scope(),
                            execution_history=history, mode="automated")
    assert res["status"] == "rejected"
    assert res["rejection_category"] == "retry_budget_exhausted"


# ---------------------------------------------------------------------------
# DC-A regression (2026-12-30): the typed per-PARAMETER confirmation probes
# (xss_probe / sqli_probe / idor_probe) are dynamic -- per-endpoint budget, NOT
# a global action_id cap. Before the fix they had max_retries=1 and were NOT in
# DYNAMIC_PROBE_ACTIONS, so the first xss_probe on ANY param exhausted the engine
# for the whole run (one probe on /post/comment globally blocked every later
# probe on the /search param, the strongest lead; the model then re-proposed it
# 60x, each instantly rejected).
# ---------------------------------------------------------------------------

def test_typed_param_probes_are_dynamic():
    for aid in ("xss_probe", "sqli_probe", "idor_probe"):
        assert is_dynamic_probe(aid), f"{aid} must be per-endpoint scoped, not global"


def test_xss_probe_exhausted_on_param_a_still_available_on_param_b():
    """The core fix: xss_probe exhausted on one endpoint+param (cap reached) is
    STILL available on a DIFFERENT endpoint/param -- confirming one param no
    longer removes the engine for the next (the live-run starvation)."""
    ex = CommandExecutor(read_only=False)
    url_a = "https://10.0.0.5/post/comment"
    url_b = "https://10.0.0.5/search"
    # max_retries=1 (as shipped); per-endpoint cap floors at PER_ENDPOINT_RETRY_CAP.
    history = [_hist_entry("xss_probe", url_a) for _ in range(PER_ENDPOINT_RETRY_CAP)]
    reg = _dyn_registry("xss_probe", max_retries=1)
    # Endpoint A is exhausted...
    res_a = ex.execute_action(proposal=_dyn_proposal("xss_probe", url_a), registry=reg,
                              scope=_scope(), execution_history=history, mode="automated")
    assert res_a["status"] == "rejected"
    assert res_a["rejection_category"] == "retry_budget_exhausted"
    # ...but the SAME engine still runs against endpoint B (fresh per-endpoint budget).
    res_b = ex.execute_action(proposal=_dyn_proposal("xss_probe", url_b), registry=reg,
                              scope=_scope(), execution_history=history, mode="automated")
    assert res_b.get("rejection_category") != "retry_budget_exhausted"
    assert res_b["status"] == "success", res_b.get("rejection_reason")


def test_single_param_probe_no_longer_exhausts_globally_after_one_attempt():
    """Regression for the exact bug: ONE prior xss_probe attempt (max_retries=1)
    must NOT globally block a probe on a different param -- which the old global
    action_id cap did."""
    ex = CommandExecutor(read_only=False)
    history = [_hist_entry("xss_probe", "https://10.0.0.5/post/comment")]  # one prior
    res = ex.execute_action(
        proposal=_dyn_proposal("xss_probe", "https://10.0.0.5/search"),
        registry=_dyn_registry("xss_probe", max_retries=1), scope=_scope(),
        execution_history=history, mode="automated")
    assert res["status"] == "success", res.get("rejection_reason")


# ===========================================================================
# DC-B -- endpoint-aware saturation guards (base_agent._handle_form_hypothesis)
# ===========================================================================

class _MinimalAgent(BaseAgent):
    agent_type = "ctf"

    def _load_phases(self):
        self.phase_modules = []


def _agent():
    scope = Scope(target="local", active_testing_allowed=True, state_changes_allowed=True)
    return _MinimalAgent(scope=scope, mode="automated")


def _broad_store():
    """One broad recon observation that bundles MANY endpoints under one obs_id."""
    store = EvidenceStore()
    obs = Observation(
        action_id="endpoint_discovery",
        argv=["crawl"],
        raw_stdout="found: /a /b /c /d (many endpoints)",
        raw_stderr="",
        exit_code=0,
    )
    store.add_observation(obs)
    return store, obs


def _form(agent, store, obs_id, endpoint, vuln_class, note):
    return agent._handle_form_hypothesis(
        AIActionProposal(
            decision="form_hypothesis",
            parameters={
                "observation_ids": [obs_id],
                "description": f"Anomaly at endpoint {endpoint} ({note})",
                "validation_test": "(unspecified)",
                "confidence": "plausible",
                "vuln_class": vuln_class,
            },
        ),
        store,
    )


def _saturate_endpoint_a(agent, store, obs):
    """Form 3 distinct-class hypotheses, all against endpoint /a on the broad obs."""
    for vc, note in (("sqli", "one"), ("xss", "two"), ("idor", "three")):
        r = _form(agent, store, obs.obs_id, "/a", vc, note)
        assert r["status"] == "success", r.get("rejection_reason")


def test_dcb_same_endpoint_repetition_still_trips_per_focus():
    """Genuine tunnel vision on ONE endpoint still fires the per-focus guard."""
    agent = _agent()
    store, obs = _broad_store()
    _saturate_endpoint_a(agent, store, obs)
    # A 4th hypothesis on the SAME endpoint /a (fresh class) -> blocked.
    r = _form(agent, store, obs.obs_id, "/a", "ssrf", "four")
    assert r["status"] == "rejected"
    assert "tunnel vision" in r["rejection_reason"].lower()


def test_dcb_different_endpoint_not_blocked_by_broad_obs():
    """The broad-recon obs_id must NOT block a hypothesis on a DIFFERENT endpoint
    just because 3 others cited the same obs_id for endpoint /a (the DC-B win)."""
    agent = _agent()
    store, obs = _broad_store()
    _saturate_endpoint_a(agent, store, obs)
    # A hypothesis on endpoint /b, same broad obs_id -> allowed.
    r = _form(agent, store, obs.obs_id, "/b", "ssrf", "new endpoint")
    assert r["status"] == "success", r.get("rejection_reason")


def test_dcb_per_class_guard_is_per_endpoint_not_global():
    """The per-class guard no longer bans a vuln_class app-wide: the same class on
    a NEW endpoint is allowed even after it saturated on another endpoint."""
    agent = _agent()
    store, obs = _broad_store()
    # Three 'race-condition' hypotheses on /a (distinct obs each so the per-focus
    # guard doesn't pre-empt the per-class one we're probing).
    o_ids = []
    for i in range(3):
        o = Observation(action_id="endpoint_discovery", argv=["x"],
                        raw_stdout=f"/a variant {i}", raw_stderr="", exit_code=0)
        store.add_observation(o)
        o_ids.append(o.obs_id)
        r = _form(agent, store, o.obs_id, "/a", "race-condition", f"v{i}")
        assert r["status"] == "success", r.get("rejection_reason")
    # Same class on a DIFFERENT endpoint /b -> NOT blocked (no global per-class ban).
    r = _form(agent, store, obs.obs_id, "/b", "race-condition", "new endpoint")
    assert r["status"] == "success", r.get("rejection_reason")


# ===========================================================================
# DC-J -- deterministic typed engines ungated from PENTEST_ENABLE_SELF_SCRIPTING
# ===========================================================================

_TYPED_ENGINES = ("raw_http", "browser_exec", "race_probe", "xxe_probe", "ssrf_probe")


def _single_host_registry(allow_scanners=True):
    from agents.bug_bounty.single_host_mode import build_single_host_bug_bounty_registry
    return build_single_host_bug_bounty_registry(allow_scanners=allow_scanners)


def test_dcj_typed_engines_registered_without_optin(monkeypatch):
    """raw_http/browser_exec/race_probe/xxe_probe/ssrf_probe are reachable even
    with PENTEST_ENABLE_SELF_SCRIPTING unset."""
    monkeypatch.delenv("PENTEST_ENABLE_SELF_SCRIPTING", raising=False)
    reg = _single_host_registry()
    for eid in _TYPED_ENGINES:
        assert reg.get(eid) is not None, f"{eid} should register regardless of the flag"


def test_dcj_self_script_still_behind_the_flag(monkeypatch):
    """Only the arbitrary-code self_script stays opt-in."""
    monkeypatch.delenv("PENTEST_ENABLE_SELF_SCRIPTING", raising=False)
    assert _single_host_registry().get("self_script") is None
    monkeypatch.setenv("PENTEST_ENABLE_SELF_SCRIPTING", "1")
    assert _single_host_registry().get("self_script") is not None


def test_dcj_typed_engines_present_with_flag_too(monkeypatch):
    monkeypatch.setenv("PENTEST_ENABLE_SELF_SCRIPTING", "1")
    reg = _single_host_registry()
    for eid in _TYPED_ENGINES:
        assert reg.get(eid) is not None


def test_dcj_nuclei_template_still_scanner_gated(monkeypatch):
    """nuclei_template authoring is scanner-class -> stays behind allow_scanners,
    but the quieter typed engines do not."""
    monkeypatch.delenv("PENTEST_ENABLE_SELF_SCRIPTING", raising=False)
    reg_no_scan = _single_host_registry(allow_scanners=False)
    assert reg_no_scan.get("nuclei_template") is None
    for eid in _TYPED_ENGINES:
        assert reg_no_scan.get(eid) is not None
    assert _single_host_registry(allow_scanners=True).get("nuclei_template") is not None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))  # noqa: F821
