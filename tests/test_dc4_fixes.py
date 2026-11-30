"""
tests/test_dc4_fixes.py

BUILD SPEC v1 DC-4 -- unblock the lab validation (wiring/steering fixes).

  PART 1  confirmation is CLASS-AGNOSTIC: stays PROVEN on concrete corroborating
          content (extracted data / reflected canary / error sig / OOB hit);
          drops to LEAD only on a BARE DIFF ALONE. (Fixes the 0f64532c
          over-correction that demoted IDOR/SSRF/SSTI/XXE even with real data.)
  PART 2  the planner system prompt steers to the typed engines + oob=true.
  PART 3  retry status shown to the model is PER-ENDPOINT for dynamic probes.
  PART 4  from_scope auto-allowlists the active OOB server host.
  PART 5  ~1 planner LLM call per step in the common case.
"""

import json
import sys

import pytest

from core.scope import Scope
from agents.base_agent import BaseAgent


class _MinimalAgent(BaseAgent):
    agent_type = "ctf"

    def _load_phases(self):
        self.phase_modules = []


def _agent():
    return _MinimalAgent(scope=Scope(target="local", active_testing_allowed=True), mode="automated")


def _sig(**kw):
    kw.setdefault("confirmed", True)
    kw.setdefault("vuln_class", "idor")
    kw.setdefault("severity", "high")
    return kw


# ===========================================================================
# PART 1 -- class-agnostic concrete-content-vs-bare-diff
# ===========================================================================

def test_idor_with_extracted_email_stays_proven():
    # The over-correction fix: IDOR isn't whitelisted, but an extracted email IS
    # concrete corroborating content -> PROVEN (previously wrongly demoted).
    agent = _agent()
    sig = _sig(summary="IDOR: accessed another user's account",
               evidence="Status:200 Length:412 extracted carlos@example.com (another principal's data)")
    assert agent._confirmation_strength("self_script", sig)[0] == "proven"


def test_pure_bare_diff_still_lead():
    agent = _agent()
    sig = _sig(summary="maybe idor", evidence="Status:200 Length:412 vs control Status:404 Length:20")
    assert agent._confirmation_strength("self_script", sig)[0] == "lead"


def test_oob_hit_stays_proven():
    agent = _agent()
    sig = _sig(vuln_class="ssrf", summary="blind SSRF",
               evidence="oob interaction: protocol=http, source=10.1.2.3 (status:200 length:0)")
    assert agent._confirmation_strength("self_script", sig)[0] == "proven"


def test_nonpasswd_xxe_file_read_stays_proven():
    # XXE reading a file that ISN'T /etc/passwd, with the contents echoed back.
    agent = _agent()
    sig = _sig(vuln_class="xxe", summary="XXE file read",
               evidence="the attack response echoed the contents of /etc/hostname: 'ip-10-0-1-5' "
                        "(status: 200, length: 300)")
    assert agent._confirmation_strength("self_script", sig)[0] == "proven"


def test_in_band_ssrf_with_internal_body_stays_proven():
    agent = _agent()
    sig = _sig(vuln_class="ssrf", summary="SSRF",
               evidence="attack response disclosed the internal admin page (status:200 length:5000); "
                        "control external URL did not")
    assert agent._confirmation_strength("self_script", sig)[0] == "proven"


# ===========================================================================
# PART 2 -- planner prompt steers to typed engines + oob=true
# ===========================================================================

def test_system_prompt_steers_to_typed_engines():
    from core.ai_planner import _PLANNER_SYSTEM_PROMPT_TEMPLATE as T
    low = T.lower()
    for name in ("xxe_probe", "ssrf_probe", "raw_http", "race_probe", "browser_exec"):
        assert name in T, f"system prompt should name the typed engine {name}"
    assert "oob=true" in low, "system prompt should mention oob=true for blind SSRF/XXE"
    assert "prefer" in low and "fallback" in low, "should state prefer-typed / self_script-is-fallback"


# ===========================================================================
# PART 3 -- per-endpoint retry status for dynamic probes
# ===========================================================================

def test_dynamic_probe_retry_count_is_per_endpoint_not_global():
    hist = (
        [{"action_id": "http_probe", "endpoint_scope": "http_probe|/a|"}] * 4
        + [{"action_id": "http_probe", "endpoint_scope": "http_probe|/b|"}] * 3
        + [{"action_id": "subdomain_enum"}] * 3            # one-shot recon sweep -> global
    )
    counts = BaseAgent._compute_retry_budget_status(hist)
    assert counts["http_probe"] == 4, "dynamic probe shows MAX per-endpoint (4), not the global sum (7)"
    assert counts["subdomain_enum"] == 3, "recon sweep keeps the global count"


# ===========================================================================
# PART 4 -- from_scope auto-allowlists the active OOB server host
# ===========================================================================

def _clear_oob_env(monkeypatch):
    for v in ("PENTEST_OOB_SERVER", "PENTEST_OOB_HOST", "PENTEST_COLLABORATOR_HOST", "PENTEST_DISABLE_OOB"):
        monkeypatch.delenv(v, raising=False)


def _lab_scope():
    return Scope(target="https://lab.example/", in_scope=["lab.example"],
                 active_testing_allowed=True, active_network_allowed=True, engagement_kind="lab")


def test_oob_default_host_allowlisted_on_lab(monkeypatch):
    from core.egress_proxy import EgressPolicy
    _clear_oob_env(monkeypatch)
    pol = EgressPolicy.from_scope(_lab_scope(), target_kind="lab")
    assert pol.is_host_allowed("oast.pro")[0] is True          # default OOB server allowed on a lab
    assert pol.is_host_allowed("lab.example")[0] is True        # target still allowed
    assert pol.is_host_allowed("evil.com")[0] is False          # unrelated host still blocked


def test_explicit_oob_server_allowlisted_even_on_real(monkeypatch):
    from core.egress_proxy import EgressPolicy
    _clear_oob_env(monkeypatch)
    monkeypatch.setenv("PENTEST_OOB_SERVER", "myoob.example")
    pol = EgressPolicy.from_scope(
        Scope(target="https://real.example/", in_scope=["real.example"],
              active_testing_allowed=True, active_network_allowed=True),
        target_kind="real")
    assert pol.is_host_allowed("myoob.example")[0] is True       # operator-chosen server honored
    assert pol.is_host_allowed("evil.com")[0] is False


def test_public_default_not_auto_added_on_real_target(monkeypatch):
    from core.egress_proxy import EgressPolicy
    _clear_oob_env(monkeypatch)
    pol = EgressPolicy.from_scope(
        Scope(target="https://real.example/", in_scope=["real.example"],
              active_testing_allowed=True, active_network_allowed=True),
        target_kind="real")
    # On a real target with NO explicit OOB server, the public default is NOT added
    # (live callback data must not transit a third party).
    assert pol.is_host_allowed("oast.pro")[0] is False


def test_disable_oob_env_suppresses_autoallowlist(monkeypatch):
    from core.egress_proxy import EgressPolicy
    _clear_oob_env(monkeypatch)
    monkeypatch.setenv("PENTEST_DISABLE_OOB", "1")
    pol = EgressPolicy.from_scope(_lab_scope(), target_kind="lab")
    assert pol.is_host_allowed("oast.pro")[0] is False


# ===========================================================================
# PART 5 -- one planner LLM call per step in the common case
# ===========================================================================

class _RecordingChat:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def generate_raw(self, prompt, max_new_tokens=512, system_prompt=None, **kwargs):
        self.calls.append(1)
        return self._responses.pop(0)


def test_single_planner_call_when_parse_succeeds(monkeypatch):
    monkeypatch.delenv("PLANNER_REASON_THEN_FORMAT", raising=False)
    from core.ai_planner import AIPlanner
    from core.investigation import EvidenceStore
    from agents.bug_bounty.actions import build_bug_bounty_registry
    from agents.bug_bounty.completion import BUG_BOUNTY_COMPLETION

    valid = json.dumps({"decision": "propose_action", "action_id": "recon_scan",
                        "target": None, "parameters": {}, "rationale": "recon", "confidence": 0.9})
    chat = _RecordingChat([valid])
    planner = AIPlanner(
        registry=build_bug_bounty_registry(), chat_assistant=chat,
        scope=Scope(target="https://x.web-security-academy.net/", in_scope=["x.web-security-academy.net"],
                    active_testing_allowed=True, active_network_allowed=True),
    )

    class _BoomNormalizer:
        def generate_raw(self, *a, **k):
            raise AssertionError("normalizer must NOT fire when the first parse succeeds")

    planner._normalizer = _BoomNormalizer()
    proposal = planner.decide_next(session_state={}, evidence_store=EvidenceStore(),
                                   completion_criteria=BUG_BOUNTY_COMPLETION,
                                   execution_history=[], retry_budget_status={})
    assert proposal.decision == "propose_action"
    assert len(chat.calls) == 1          # exactly one planner call in the common case


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
