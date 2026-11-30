"""
tests/test_rigor_positive_signal.py

Confirmation-rigor tightening (2026-11-30), from VALIDATION RUN 1.

A MODEL-AUTHORED probe (self_script / nuclei_template) that reports confirmed=True
on a BARE status/length/size differential -- with no positive, class-specific
signal -- must be scored a LEAD, not 'proven'. Live false positive that prompted
this: blind lab 0ac000bc..., productId=1' returned HTTP 400 with the app's OWN
"Invalid product ID" validation body, and a self_script's evidence
("Status: 400 / Length: 20 / Diff: 4814 / Snippet: Invalid product ID") was
promoted to PROVEN SQLi (twice). It dodged the WEAK list by using "Diff:"/
"Status:"/"Length:" tokens rather than the words differ/divergence/changed.

MUST-PRESERVE: this STRENGTHENS the rigor gate (demotes more, never promotes
more). Framework ENGINES stay trusted; time-based blind proof, invariant
violations, extracted data, executed payloads and out-of-band interactions stay
'proven'.
"""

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
    kw.setdefault("vuln_class", "sqli")
    kw.setdefault("severity", "high")
    return kw


# ---------------------------------------------------------------------------
# THE RUN 1 false positive -> now a LEAD
# ---------------------------------------------------------------------------

def test_run1_bare_diff_sqli_is_demoted_to_lead():
    agent = _agent()
    sig = _sig(summary="SQL injection confirmed on /product productId",
               evidence="Payload: 1' (single quote)\nStatus: 400\nLength: 20\nDiff: 4814\n"
                        "Time: 0.69s\nSnippet: Invalid product ID")
    strength, reason = agent._confirmation_strength("self_script", sig)
    assert strength == "lead", reason


def test_bare_length_diff_only_is_lead():
    agent = _agent()
    sig = _sig(summary="Boolean SQLi", evidence="Response length 4814 vs control 20; status 200 vs 400")
    assert agent._confirmation_strength("self_script", sig)[0] == "lead"


# ---------------------------------------------------------------------------
# Real POSITIVE signals keep 'proven'
# ---------------------------------------------------------------------------

def test_real_sql_error_signature_stays_proven():
    agent = _agent()
    sig = _sig(summary="SQLi", evidence="status: 500 len=1200 -- response contained "
                                        "'You have an error in your SQL syntax near' at col 1")
    assert agent._confirmation_strength("self_script", sig)[0] == "proven"


def test_time_based_blind_stays_proven():
    agent = _agent()
    sig = _sig(summary="Time-based blind SQLi",
               evidence="payload with SLEEP(5) -> response time 5.2s vs control 0.1s (status: 200)")
    assert agent._confirmation_strength("self_script", sig)[0] == "proven"


def test_extracted_data_stays_proven():
    agent = _agent()
    sig = _sig(summary="UNION SQLi", evidence="extracted rows: admin password hash "
                                              "5f4dcc3b... from users (response length 900)")
    assert agent._confirmation_strength("self_script", sig)[0] == "proven"


def test_lfi_passwd_signature_stays_proven():
    agent = _agent()
    sig = _sig(vuln_class="lfi", summary="LFI", evidence="attack response contained root:x:0:0: "
                                                         "(len=2200, status: 200)")
    assert agent._confirmation_strength("self_script", sig)[0] == "proven"


def test_oob_interaction_stays_proven():
    agent = _agent()
    sig = _sig(vuln_class="ssrf", summary="SSRF confirmed out-of-band",
               evidence="oob interaction: protocol=dns, source=10.1.2.3 (status: 200, length: 0)")
    assert agent._confirmation_strength("self_script", sig)[0] == "proven"


def test_invariant_violation_stays_proven_even_with_diff_tokens():
    agent = _agent()
    sig = _sig(vuln_class="race-condition", summary="Race overrun",
               evidence="concurrent: coupon redeemed twice (count=2) vs sequential 1; response length 500")
    assert agent._confirmation_strength("self_script", sig)[0] == "proven"


# ---------------------------------------------------------------------------
# Framework ENGINES stay trusted (the tightening is model-authored-only)
# ---------------------------------------------------------------------------

def test_framework_engine_bare_diff_still_trusted_proven():
    agent = _agent()
    # A typed engine (NOT model-authored) computes its own objective verdict; a
    # confirmed engine signal is proven regardless of this model-authored guard.
    sig = _sig(vuln_class="ssrf", summary="engine verdict", evidence="status: 200 length: 500 diff")
    assert agent._confirmation_strength("ssrf_probe", sig)[0] == "proven"


def test_non_differential_model_evidence_unaffected():
    agent = _agent()
    # Evidence that is neither a bare diff nor a listed positive falls through to
    # 'proven' exactly as before (behavior unchanged for non-diff phrasings).
    sig = _sig(summary="confirmed", evidence="the injected marker canary_abc123 was reflected and "
                                             "rendered unescaped inside a <script> context")
    assert agent._confirmation_strength("self_script", sig)[0] == "proven"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
