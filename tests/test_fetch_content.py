"""
tests/test_fetch_content.py

Tests for the read-only CONTENT primitive:
  - the engine (core/tools/fetch_content_runner.py): bounded body snippet +
    named CSS-ish extraction, exercised against a real local mocked HTTP server
    (no outbound network) and via pure-unit parser calls;
  - the shared action wrapper (agents/common/fetch_primitive.py): builder,
    extractor, and registration;
  - the SAFETY path: the action is gated through CommandExecutor.execute_action()
    exactly like the other read-only primitives (Tier 0 auto on no approver; an
    out-of-scope target is rejected before anything runs).
"""

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from core.command_executor import CommandExecutor

import core.tools.fetch_content_runner as fc
from agents.bug_bounty.actions import build_bug_bounty_registry
from agents.bug_bounty.single_host_mode import build_single_host_bug_bounty_registry
from agents.common.fetch_primitive import (
    FETCH_CONTENT,
    FETCH_CONTENT_SCRIPT,
    FetchContentParams,
    build_fetch_content,
    extract_fetch_content_facts,
)
from core.action_contract import AIActionProposal, is_dynamic_probe
from core.scope import Scope

# A page with: a <title>, an id+class heading, a CSRF-token hidden input, a nav
# link, and a big padding block so a small --max-chars demonstrably truncates.
_PAD = "X" * 6000
HTML_BODY = (
    "<html><head><title>Blog Post 1</title></head>"
    "<body>"
    '<h1 id="post-title" class="title headline">My First Post</h1>'
    '<form action="/post/comment" method="POST">'
    '<input type="hidden" name="csrf" value="TOKEN_abc123XYZ">'
    '<input type="text" name="comment">'
    "</form>"
    '<a class="nav" href="/home">Home</a>'
    f'<div id="pad">{_PAD}</div>'
    "</body></html>"
)


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = HTML_BODY.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):  # silence the test server
        pass


@pytest.fixture()
def server():
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    host, port = httpd.server_address
    try:
        yield f"http://{host}:{port}/post?postId=1"
    finally:
        httpd.shutdown()
        httpd.server_close()


def _run_engine(url, *extra):
    """Invoke the engine subprocess and return its parsed 'content' object."""
    argv = [sys.executable, FETCH_CONTENT_SCRIPT, "--target", url, *extra]
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    assert lines, f"engine emitted no JSON (stderr={proc.stderr!r})"
    return json.loads(lines[-1])["content"]


# --- engine: mocked-server body + truncation -------------------------------

def test_engine_returns_body_and_title(server):
    content = _run_engine(server)
    assert content["status"] == 200
    assert content["title"] == "Blog Post 1"
    assert "My First Post" in content["text"]
    assert content["bytes"] == len(HTML_BODY)


def test_engine_truncates_body_to_cap(server):
    content = _run_engine(server, "--max-chars", "500")
    # The snippet is capped; the reported raw size is the full page.
    assert content["returned_chars"] == 500
    assert len(content["text"]) == 500
    assert content["truncated"] is True
    assert content["bytes"] == len(HTML_BODY) > 500


def test_engine_untruncated_when_page_fits(server):
    content = _run_engine(server, "--max-chars", "20000")
    assert content["truncated"] is False
    assert content["returned_chars"] == content["bytes"] == len(HTML_BODY)


# --- engine: named extraction ----------------------------------------------

def test_engine_extracts_csrf_token_attribute(server):
    content = _run_engine(server, "--select", "input[name=csrf]", "--attr", "value")
    ex = content["extract"]
    assert ex["matched"] is True
    assert ex["value"] == "TOKEN_abc123XYZ"


def test_engine_extracts_inner_text_by_id(server):
    content = _run_engine(server, "--select", "h1#post-title")
    assert content["extract"]["value"] == "My First Post"


def test_engine_extracts_link_href(server):
    content = _run_engine(server, "--select", "a.nav", "--attr", "href")
    assert content["extract"]["value"] == "/home"


def test_engine_reports_no_match(server):
    content = _run_engine(server, "--select", "input[name=doesnotexist]", "--attr", "value")
    assert content["extract"]["matched"] is False
    assert content["extract"]["value"] is None


def test_engine_unreachable_host_is_json_error_not_traceback():
    # Port 1 on loopback refuses instantly -> a clean JSON error, never a crash.
    argv = [sys.executable, FETCH_CONTENT_SCRIPT, "--target", "http://127.0.0.1:1/"]
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    content = json.loads(proc.stdout.strip())["content"]
    assert "error" in content and "vuln_signal" not in proc.stdout


# --- engine: pure-unit parser (no network) ---------------------------------

def test_clamp_max_chars_bounds():
    assert fc._clamp_max_chars(50) == 200          # floor
    assert fc._clamp_max_chars(999999) == 20000    # ceiling
    assert fc._clamp_max_chars("abc") == fc._DEFAULT_MAX_CHARS
    assert fc._clamp_max_chars(3000) == 3000


def test_parse_selector_forms():
    assert fc._parse_selector("input[name=csrf]") == {
        "tag": "input", "id": None, "cls": None, "attr": "name", "attr_val": "csrf"}
    assert fc._parse_selector("a.nav")["cls"] == "nav"
    assert fc._parse_selector("#main")["id"] == "main"


def test_extract_by_class_matches_multiclass():
    val = fc._extract(HTML_BODY, ".headline", None)
    assert val["matched"] is True and val["value"] == "My First Post"


# --- action wrapper: builder + extractor -----------------------------------

def test_builder_argv():
    argv = build_fetch_content(FetchContentParams(
        target="https://x/p?id=1", select="input[name=csrf]", attr="value",
        max_chars=1234, cookie="session=abc"))[0]
    assert argv[:3] == [sys.executable, FETCH_CONTENT_SCRIPT, "--target"]
    assert "--select" in argv and "--attr" in argv
    assert argv[argv.index("--max-chars") + 1] == "1234"
    assert argv[argv.index("--cookie") + 1] == "session=abc"


def test_builder_minimal_argv():
    argv = build_fetch_content(FetchContentParams(target="https://x/"))[0]
    assert "--select" not in argv and "--attr" not in argv and "--cookie" not in argv


def test_extractor_parses_content_and_ignores_noise():
    out = '{"content": {"url": "https://x/", "status": 200, "text": "hi"}}'
    assert extract_fetch_content_facts(out, "")["content"]["status"] == 200
    assert extract_fetch_content_facts("not json\nstill not", "") == {}


def test_extractor_carries_no_vuln_signal():
    """The content primitive must never carry a vuln_signal (it makes no claim)."""
    out = ('{"content": {"url": "https://x/", "status": 200, '
           '"text": "<h1>hi</h1>", "extract": {"matched": true, "value": "hi"}}}')
    facts = extract_fetch_content_facts(out, "")
    assert "vuln_signal" not in facts and "vuln_signal" not in facts["content"]


# --- registration + classification -----------------------------------------

@pytest.mark.parametrize("build", [build_bug_bounty_registry, build_single_host_bug_bounty_registry])
def test_registered_with_builder_in_both_registries(build):
    reg = build()
    defn = reg.get("fetch_content")
    assert defn is not None, "fetch_content not registered"
    assert callable(reg.get_builder(defn.command_builder)), "builder missing -> Gate 7 would reject"
    # Read-only utility posture: never completes a phase or promotes a finding.
    assert defn.satisfies_phase is False
    assert defn.network_effect == "read_only" and defn.state_change == "none"
    assert defn.vuln_class is None and defn.requires_suspicion is False


def test_fetch_content_is_tier0_observational():
    assert CommandExecutor._classify_risk_tier(FETCH_CONTENT) == 0


def test_fetch_content_is_dynamic_probe_for_per_endpoint_budget():
    assert is_dynamic_probe("fetch_content") is True


# --- SAFETY: gated through execute_action() like other read actions --------

def _execute(target, in_scope):
    scope = Scope(
        target=target, in_scope=in_scope,
        active_testing_allowed=True, active_network_allowed=True, state_changes_allowed=True,
    )
    executor = CommandExecutor(read_only=False)
    reg = build_single_host_bug_bounty_registry()
    proposal = AIActionProposal(
        decision="propose_action", action_id="fetch_content",
        target=target, parameters={"target": target}, rationale="read the page",
    )
    return executor.execute_action(proposal, reg, scope, {}, mode="automated")


def test_gated_tier0_auto_runs_and_returns_content(server):
    # 127.0.0.1 in scope -> Tier 0 read auto-proceeds with no approver, and the
    # real content comes back through the gated path.
    result = _execute(server, in_scope=["127.0.0.1"])
    assert result["status"] == "success"
    assert result["approval_record"]["approved_by"] == "tier0_observational_auto"
    stdout = result["results"][0]["stdout"]
    content = json.loads([ln for ln in stdout.splitlines() if ln.strip().startswith("{")][-1])["content"]
    assert content["title"] == "Blog Post 1"


def test_gated_out_of_scope_target_is_rejected(server):
    # Same read action, but the loopback host is NOT in scope -> the scope gate
    # rejects it before the engine ever runs.
    result = _execute(server, in_scope=["example.com"])
    assert result["status"] == "rejected"
    assert result["rejection_category"] == "out_of_scope"
    assert result["results"] == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
