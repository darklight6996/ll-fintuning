"""
tests/test_assistant_recon.py

Unit tests for the recon pre-pass normalization + lightweight planner queue
(Task 3), core/assistant_recon.py. No live network -- the engine facts are
fixtures shaped exactly like browser_probe / recon_scan output.
"""

from core.assistant_recon import (
    build_planner_queue,
    build_sitemap,
    classify_param,
    render_planner_queue,
    render_sitemap,
)

# browser_probe coverage for a blog whose comment form carries a `website` field
# (the classic stored-XSS-via-website shape) plus a numeric postId link.
BROWSER_BLOG = {
    "discovered_endpoints": ["http://h/post?postId=3", "http://h/"],
    "network_endpoints": [],
    "js_endpoints": [],
    "forms": [{"action": "http://h/post/comment", "method": "post",
               "inputs": ["comment", "name", "email", "website", "csrf"]}],
    "parameters": ["postId", "comment", "name", "email", "website", "csrf"],
    "session_cookies": {"session": "abc"},
}
RECON_BLOG = {"recon": {"tech": [{"name": "Apache"}, {"name": "PHP"}],
                        "tls": {"hsts": False, "missing_security_headers": ["Content-Security-Policy"]},
                        "js_recon": {"routes": ["/my-account"], "forms": []},
                        "auth_pages": ["/login"]}}

# An IDOR-shaped API: numeric id params on GET endpoints, no forms.
BROWSER_IDOR = {
    "discovered_endpoints": ["http://h/api/order?id=1001", "http://h/account?user_id=42"],
    "forms": [],
    "parameters": ["id", "user_id"],
    "session_cookies": {},
}


def test_build_sitemap_normalizes_both_engines():
    sm = build_sitemap(BROWSER_BLOG, RECON_BLOG)
    assert "/post/comment" in [f["action"] for f in sm.forms]
    assert {"comment", "website", "postId", "csrf"} <= set(sm.params)
    assert "session" in sm.cookies
    assert "Apache" in sm.tech and "PHP" in sm.tech
    assert "/login" in sm.auth_pages
    assert "/my-account" in [e.split("?")[0] for e in sm.endpoints]
    assert "Content-Security-Policy" in sm.headers.get("missing_security_headers", [])
    # Host stripped to paths for keying.
    assert all(not e.startswith("http") for e in sm.endpoints)


def test_build_sitemap_handles_empty_and_missing():
    sm = build_sitemap(None, None)
    assert sm.is_empty()
    assert build_sitemap({}, {}).is_empty()
    assert render_sitemap(sm) == ""


def test_endpoint_params_from_forms_and_queries():
    sm = build_sitemap(BROWSER_BLOG, RECON_BLOG)
    pairs = set(sm.endpoint_params())
    assert ("/post/comment", "website") in pairs
    assert ("/post/comment", "comment") in pairs
    assert ("/post", "postId") in pairs


def test_planner_queue_ranks_website_and_id_first_for_blog():
    sm = build_sitemap(BROWSER_BLOG, RECON_BLOG)
    q = build_planner_queue(sm)
    top = {(c.endpoint, c.param): c for c in q}
    # website field -> SSRF/open-redirect/XSS, highest-scoring rule.
    web = top[("/post/comment", "website")]
    assert web.vuln_classes[0] == "ssrf" and "xss" in web.vuln_classes
    # numeric id -> IDOR/SQLi.
    pid = top[("/post", "postId")]
    assert pid.vuln_classes[:2] == ["idor", "sqli"]
    # free-text comment -> stored-XSS surface.
    com = top[("/post/comment", "comment")]
    assert "stored-xss" in com.vuln_classes
    # ordering: website outranks the generic 'name'/'csrf' fields.
    order = [(c.endpoint, c.param) for c in q]
    assert order.index(("/post/comment", "website")) < order.index(("/post/comment", "csrf"))


def test_planner_queue_idor_case():
    sm = build_sitemap(BROWSER_IDOR, {})
    q = build_planner_queue(sm)
    by = {(c.endpoint, c.param): c for c in q}
    assert by[("/api/order", "id")].vuln_classes[:2] == ["idor", "sqli"]
    assert by[("/account", "user_id")].vuln_classes[:2] == ["idor", "sqli"]
    # Deterministic ordering (score desc, then endpoint, then param).
    assert q == sorted(q, key=lambda c: (-c.score, c.endpoint, c.param))


def test_classify_param_rules():
    assert classify_param("redirect")[0][0] == "ssrf"
    assert classify_param("productId")[0][:2] == ["idor", "sqli"]
    assert classify_param("q")[0][:2] == ["xss", "sqli"]
    assert classify_param("filename")[0][0] == "lfi"
    assert "stored-xss" in classify_param("comment")[0]
    # A POSTed free-text field scores higher than a GET echo of the same name.
    post_score = classify_param("comment", in_form=True, method="post")[2]
    get_score = classify_param("comment", in_form=False, method="get")[2]
    assert post_score > get_score
    # Unknown name -> generic fallback.
    assert classify_param("zzz")[0] == ["xss", "sqli"]


def test_render_planner_queue_is_bounded_and_numbered():
    sm = build_sitemap(BROWSER_BLOG, RECON_BLOG)
    q = build_planner_queue(sm)
    txt = render_planner_queue(q)
    assert "PLANNER QUEUE" in txt and "1. /post/comment [website]" in txt
    # cap-based truncation surfaces the "N more" marker (generous char budget).
    capped = render_planner_queue(q, max_chars=100000, cap=2)
    assert "more candidate" in capped
    # char-budget truncation is hard-bounded.
    tight = render_planner_queue(q, max_chars=120)
    assert len(tight) <= 120 + 40 and "queue truncated" in tight


def test_render_planner_queue_empty():
    assert render_planner_queue([]) == ""
