"""
tests/test_assistant_memory.py

Unit tests for the structured per-endpoint/param probe memory (Task 2),
core/assistant_memory.py::ProbeLedger and its pure helpers. These are the facts
the model keeps re-deriving from the transcript (e.g. "quotes get HTML-encoded on
this field"); the ledger must capture them deterministically and render compactly.
"""

from core.assistant_memory import (
    ProbeLedger,
    char_classes_in,
    endpoint_param_of,
    infer_context,
    observed_behaviors,
    payload_text,
)


def test_char_classes_ignores_url_scaffolding_glyphs():
    # '/', '=', '&', '?' are everywhere -- they must NOT be reported as tested classes.
    assert char_classes_in("/path?a=b&c=d") == set()
    got = char_classes_in("'\"<script>`;--")
    assert {"single-quote", "double-quote", "angle-brackets", "backtick", "semicolon"} <= got
    assert "sql-comment" in got


def test_payload_text_pulls_params_and_query_values():
    txt = payload_text({"marker": "cx1", "detector_js": "document.title"},
                       "http://h/post?comment=%3Cscript%3E")
    assert "cx1" in txt and "document.title" in txt
    assert "<script>" in txt            # %3Cscript%3E url-decoded


def test_endpoint_param_prefers_explicit_field_then_query():
    assert endpoint_param_of("http://h/post/comment?x=1", {"parameter": "comment"}) == ("/post/comment", "comment")
    assert endpoint_param_of("http://h/filter?category=x&q=y", {}) == ("/filter", "category,q")
    assert endpoint_param_of("http://h/page", {}) == ("/page", "(no-param)")


def test_observed_behaviors_detects_html_encoding_of_injected_glyphs():
    # The exact fact from the task: a quote injected, echoed back HTML-encoded.
    beh = observed_behaviors('response: name=&quot;&lt;b&gt; shown', payload='"<b>')
    assert '" HTML-encoded in response' in beh
    assert "< HTML-encoded in response" in beh
    # An entity for a glyph NOT injected is not claimed.
    assert "' HTML-encoded in response" not in observed_behaviors("&#39;", payload="<b>")


def test_observed_behaviors_reflected_raw_and_block_signals():
    assert "payload reflected unencoded" in observed_behaviors("...<script>alert(1)</script>...",
                                                               payload="<script>alert(1)</script>")
    assert "blocked (403/forbidden)" in observed_behaviors("HTTP/1.1 403 Forbidden", payload="x")
    assert "WAF/filter signature" in observed_behaviors("blocked by WAF", payload="x")


def test_infer_context():
    assert infer_context("xss", {}, "<script>") == "html"
    assert infer_context("xss", {}, "' onmouseover=") == "attribute/js-string"
    assert infer_context("xss", {"detector_js": "x"}, "foo") == "browser/dom"
    assert infer_context("sqli", {}, "' OR 1=1") == "sql"
    assert infer_context("", {"context": "json-body"}, "x") == "json-body"


def test_ledger_merges_repeats_and_tracks_outcomes():
    L = ProbeLedger()
    L.record(action_id="http_probe", vuln_class="xss", target="http://h/c?comment='",
             params={"parameter": "comment"}, outcome="negative", observation="&#39; shown")
    L.record(action_id="http_probe", vuln_class="xss", target='http://h/c?comment="',
             params={"parameter": "comment"}, outcome="negative", observation="&quot; shown")
    assert len(L) == 1                                  # same (endpoint, param) merged
    mem = L.get("/c", "comment")
    assert mem.probe_count == 2
    assert {"single-quote", "double-quote"} <= mem.char_classes
    assert mem.outcomes["negative"] == 2
    assert "' HTML-encoded in response" in mem.behaviors
    assert '" HTML-encoded in response' in mem.behaviors


def test_ledger_seen_probe_flags_repeat():
    L = ProbeLedger()
    L.record(action_id="http_probe", vuln_class="xss", target="http://h/c?comment='\"<script>",
             params={"parameter": "comment"}, outcome="negative", observation="encoded")
    seen, why = L.seen_probe("http://h/c?comment='", {"parameter": "comment"})  # subset of classes
    assert seen is True and "already tested" in why
    # A fresh class on the same field is NOT flagged as already-seen.
    seen2, _ = L.seen_probe("http://h/c?comment=${7*7}", {"parameter": "comment"})
    assert seen2 is False


def test_render_is_empty_when_nothing_recorded():
    assert ProbeLedger().render() == ""


def test_render_marks_confirmed_and_respects_budget():
    L = ProbeLedger()
    for i in range(12):
        L.record(action_id="http_probe", vuln_class="xss", target=f"http://h/e{i}?p=x",
                 params={}, outcome="confirmed" if i == 0 else "negative", observation="x")
    full = L.render(max_chars=100000)
    assert "PROBE MEMORY" in full and "(CONFIRMED)" in full
    tight = L.render(max_chars=300)
    assert len(tight) <= 300 + 120          # header + one entry + omission marker
    assert "more endpoint(s) omitted" in tight
