"""
tests/test_dc3_session_sandbox.py

BUILD SPEC v1 workstream DC-3:
  DC-C  shared session/cookie state across tools -- a session captured in one
        step is reused by a probe two steps later (no re-auth in every script).
  DC-H  functional sandbox limits -- the self_script per-subprocess budget tracks
        SELF_SCRIPT.timeout_seconds (40, not a hardcoded 20), RLIMIT_CPU matches
        that budget, RLIMIT_FSIZE is bounded-but-non-zero (temp-file libs work),
        and the non-vuln_signal captured output tail is >=2000 chars (was 400).

MUST-PRESERVE (regression-guarded here): the E2 egress socket guard still blocks
a self_script from reaching a non-allowlisted host -- loosening the sandbox did
NOT open a network-egress hole; the dangerous-import denylist is untouched.
"""

import json
import sys

import pytest

from core.scope import Scope
from core.investigation import EvidenceStore
from core.tools import http_probe, raw_http_runner, script_runner
from agents.common.session_auth import (
    load_session_auth, merge_headers, cookie_header, export_env, clear_env,
)
from agents.common.self_scripting import build_self_script, SelfScriptParams, SELF_SCRIPT
from agents.base_agent import BaseAgent


@pytest.fixture(autouse=True)
def _clean_session_env():
    clear_env()
    http_probe._SESSION_HEADERS = {}
    yield
    clear_env()
    http_probe._SESSION_HEADERS = {}


# ===========================================================================
# DC-C -- the shared-session helper
# ===========================================================================

def test_merge_headers_model_wins_and_cookie_added_when_absent():
    out = merge_headers({"Content-Type": "application/xml"},
                        {"Authorization": "Bearer T", "Content-Type": "text/plain"},
                        {"sid": "9"})
    assert out["Content-Type"] == "application/xml"   # caller/model header wins
    assert out["Authorization"] == "Bearer T"         # session header folded in
    assert out["Cookie"] == "sid=9"


def test_merge_headers_does_not_clobber_existing_cookie():
    out = merge_headers({"Cookie": "keep=1"}, {}, {"sid": "9"})
    assert out["Cookie"] == "keep=1"


def test_load_session_auth_prefers_arg_then_env():
    import base64
    b64 = base64.b64encode(json.dumps({"a": "1"}).encode()).decode()
    cookies, _ = load_session_auth(cookies_b64=b64)
    assert cookies == {"a": "1"}
    export_env({"b": "2"}, {})
    cookies2, _ = load_session_auth()      # falls back to env
    assert cookies2 == {"b": "2"}


# ===========================================================================
# DC-C -- EvidenceStore is the one place session state lives
# ===========================================================================

def test_evidence_store_session_auth_merges():
    es = EvidenceStore()
    es.set_session_auth(cookies={"a": "1"})
    es.set_session_auth(headers={"X": "y"})
    es.set_session_auth(cookies={"a": "2", "b": "3"})   # refresh a + add b
    cookies, headers = es.get_session_auth()
    assert cookies == {"a": "2", "b": "3"} and headers == {"X": "y"}


# ===========================================================================
# DC-C -- THE spec test: a cookie captured in step N reaches a probe in step N+2
# ===========================================================================

class _MinimalAgent(BaseAgent):
    agent_type = "ctf"

    def _load_phases(self):
        self.phase_modules = []


def _agent():
    return _MinimalAgent(scope=Scope(target="local", active_testing_allowed=True), mode="automated")


def test_cookie_captured_in_step_n_reaches_probe_in_step_n_plus_2():
    agent = _agent()
    store = EvidenceStore()

    # Step N: a browser_probe observation surfaces a captured session cookie.
    agent._capture_session_auth({"session_cookies": {"session": "abc123"}}, store)
    c, _ = store.get_session_auth()
    assert c.get("session") == "abc123"                 # stored in EvidenceStore

    # (steps N+1 ... happen; the env auto-wire persists)
    env_cookies, _ = load_session_auth()                # what a probe resolves
    assert env_cookies.get("session") == "abc123"

    # Step N+2: an http_probe run resolves the session and the cookie reaches the
    # request headers it will send.
    _load, _merge = http_probe._import_session_auth()
    cc, hh = _load(None, None)
    http_probe._SESSION_HEADERS = _merge({}, hh, cc)
    assert "session=abc123" in http_probe._req_headers().get("Cookie", "")


def test_capture_reads_session_from_vuln_signal_too():
    agent = _agent()
    store = EvidenceStore()
    # a self_script login can surface the session inside its vuln_signal
    facts = {"vuln_signal": {"confirmed": False, "session_cookies": {"sid": "Z"},
                             "session_headers": {"Authorization": "Bearer K"}}}
    agent._capture_session_auth(facts, store)
    cookies, headers = store.get_session_auth()
    assert cookies == {"sid": "Z"} and headers == {"Authorization": "Bearer K"}


# ===========================================================================
# DC-C -- raw_http byte-safe injection (model-authored bytes stay exact)
# ===========================================================================

def test_raw_http_injects_absent_header_and_cookie_preserving_body():
    raw = b"GET /a HTTP/1.1\r\nHost: h\r\n\r\nBODYBYTES"
    out = raw_http_runner._inject_session(raw, {"sid": "1"}, {"Authorization": "Bearer T"})
    assert b"Cookie: sid=1" in out and b"Authorization: Bearer T" in out
    assert out.endswith(b"\r\n\r\nBODYBYTES")          # body untouched


def test_raw_http_does_not_clobber_an_existing_header():
    raw = b"GET /a HTTP/1.1\r\nHost: h\r\nCookie: keep=1\r\n\r\n"
    out = raw_http_runner._inject_session(raw, {"sid": "1"}, {})
    assert out.count(b"Cookie:") == 1 and b"keep=1" in out and b"sid=1" not in out


def test_raw_http_leaves_bytes_untouched_when_no_header_terminator():
    raw = b"malformed-no-crlfcrlf"
    assert raw_http_runner._inject_session(raw, {"sid": "1"}, {}) == raw


# ===========================================================================
# DC-H -- the self_script budget is 40, not a hardcoded 20
# ===========================================================================

def test_build_self_script_uses_the_40s_budget(monkeypatch):
    monkeypatch.delenv("PENTEST_EGRESS_TIMEOUT", raising=False)
    argv = build_self_script(SelfScriptParams(target="http://h/", hypothesis="x", code="print(1)"))[0]
    assert "--timeout" in argv
    assert argv[argv.index("--timeout") + 1] == str(SELF_SCRIPT.timeout_seconds) == "40"


def test_resource_limits_are_functional():
    spec = dict(script_runner._resource_limit_spec(40))
    assert spec["RLIMIT_CPU"] == (40, 40)              # tracks the budget (was 10)
    assert spec["RLIMIT_FSIZE"][0] > 0                 # bounded non-zero (was 0)
    assert spec["RLIMIT_FSIZE"][0] <= script_runner._FSIZE_CAP_BYTES


# ===========================================================================
# DC-H -- non-vuln_signal output tail is large (was 400)
# ===========================================================================

def test_non_signal_output_tail_exceeds_400_chars(capsys):
    # A script that prints lots of diagnostic output but NO vuln_signal.
    code = "print('Z' * 1500)"
    script_runner.run(code, "http://h/", timeout=20)
    sig = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["vuln_signal"]
    assert sig["confirmed"] is False
    assert len(sig["summary"]) > 400                   # earlier diagnostics not hidden
    assert "Z" * 500 in sig["summary"]                 # a big chunk of the tail survived


# ===========================================================================
# DC-H REGRESSION -- egress still blocks a non-allowlisted host (no hole opened)
# ===========================================================================

def test_self_script_still_cannot_reach_non_allowlisted_host(monkeypatch, capsys):
    # With a mediated egress proxy configured, the injected socket guard must block
    # any direct connection that is not the proxy -- DC-H did NOT loosen this.
    monkeypatch.setenv("PENTEST_EGRESS_PROXY_HOST", "127.0.0.1")
    monkeypatch.setenv("PENTEST_EGRESS_PROXY_PORT", "12345")
    code = (
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('10.9.9.9', 9999), timeout=1)\n"
        "    print('REACHED')\n"
        "except PermissionError as e:\n"
        "    print('BLOCKED', str(e)[:60])\n"
        "except Exception as e:\n"
        "    print('OTHER', type(e).__name__)\n"
    )
    script_runner.run(code, "http://h/", timeout=10)
    out = capsys.readouterr().out
    assert "REACHED" not in out                         # never connected out
    assert "BLOCKED" in out or "egress boundary" in out  # the guard fired


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
