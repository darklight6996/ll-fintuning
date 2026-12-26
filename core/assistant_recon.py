"""
core/assistant_recon.py

RECON PRE-PASS normalization + LIGHTWEIGHT PLANNER QUEUE for assistant mode
(ARTEX-inspired, scoped DOWN from multi-agent orchestration -- see work.md).

Two deterministic, network-free pieces that run BEFORE the model's first turn:

  1. build_sitemap(browser_facts, recon_facts) -> SiteMap
     Folds the facts already emitted by the gated recon_scan + browser_probe
     engines (endpoints, forms+inputs, params, cookies, tech, headers, auth
     pages) into one normalized site map. The engines did the discovery through
     the SAME CommandExecutor path (scope-lock, risk-tier, egress, blind-scrub);
     this module only RESHAPES their already-scrubbed output. It performs no
     network, holds no finding authority, and changes nothing about what counts
     as a Finding.

  2. build_planner_queue(sitemap) -> [Candidate]
     Ranks (endpoint, param, likely-vuln-classes) candidates from NAME/shape
     heuristics so the model starts turn 1 with a prioritized hypothesis space
     instead of a blank one. It is GUIDANCE rendered into the prompt -- the model
     may ignore or reorder it; the executor enforces nothing from it.

Original code (the data model, the ranking rules and the rendering are ours).
The param-name shape intuitions are consistent with the existing sibling
heuristics in agents/common/surface_characterize.py + core/tools/class_gate.py,
but the ordering/scoring here is independent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, urlsplit


def _path_of(url_or_path: str) -> str:
    """Host-less path for keying (matches ProbeLedger.endpoint_param_of)."""
    try:
        sp = urlsplit(str(url_or_path or ""))
        if sp.scheme or sp.netloc:
            return sp.path or "/"
        # already a bare path/relative
        return (sp.path or str(url_or_path) or "/")
    except Exception:
        return str(url_or_path or "/")[:120]


def _query_params(url: str) -> List[str]:
    try:
        return [k for k, _ in parse_qsl(urlsplit(str(url or "")).query, keep_blank_values=True)]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Site map
# ---------------------------------------------------------------------------

@dataclass
class SiteMap:
    endpoints: List[str] = field(default_factory=list)          # host-less paths
    forms: List[Dict[str, Any]] = field(default_factory=list)   # {action, method, inputs:[names]}
    params: List[str] = field(default_factory=list)             # distinct param names
    cookies: List[str] = field(default_factory=list)            # cookie names only
    tech: List[str] = field(default_factory=list)               # fingerprint names
    headers: Dict[str, Any] = field(default_factory=dict)       # {server, hsts, missing_security_headers}
    auth_pages: List[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not (self.endpoints or self.forms or self.params or self.cookies
                    or self.tech or self.auth_pages)

    def endpoint_params(self) -> List[Tuple[str, str]]:
        """Distinct (endpoint_path, param) pairs across forms + query strings.
        These seed the probe memory and feed the planner queue."""
        seen: "set[Tuple[str, str]]" = set()
        out: List[Tuple[str, str]] = []

        def _add(path: str, param: str):
            key = (path or "/", param)
            if param and key not in seen:
                seen.add(key)
                out.append(key)

        for form in self.forms:
            if not isinstance(form, dict):
                continue
            path = _path_of(form.get("action") or "")
            for name in (form.get("inputs") or []):
                nm = name if isinstance(name, str) else (name or {}).get("name", "")
                _add(path, str(nm or ""))
        for ep in self.endpoints:
            path = _path_of(ep)
            for k in _query_params(ep):
                _add(path, k)
        return out


def _name_list(items: Any, key: Optional[str] = None, cap: int = 60) -> List[str]:
    """Coerce a mixed list of strings/dicts into a de-duplicated name list."""
    out: List[str] = []
    seen: "set[str]" = set()
    if not isinstance(items, (list, tuple)):
        return out
    for it in items:
        if isinstance(it, str):
            name = it
        elif isinstance(it, dict):
            name = str(it.get(key) if key else (it.get("name") or it.get("product") or ""))
        else:
            name = str(it)
        name = (name or "").strip()
        if name and name not in seen:
            seen.add(name)
            out.append(name)
        if len(out) >= cap:
            break
    return out


def build_sitemap(browser_facts: Optional[Dict[str, Any]],
                  recon_facts: Optional[Dict[str, Any]]) -> SiteMap:
    """Normalize the two engines' already-scrubbed fact bundles into a SiteMap.
    Both inputs are optional and defensively read -- a missing/odd shape just
    contributes nothing. Never raises."""
    bf = browser_facts if isinstance(browser_facts, dict) else {}
    rf_outer = recon_facts if isinstance(recon_facts, dict) else {}
    recon = rf_outer.get("recon") if isinstance(rf_outer.get("recon"), dict) else rf_outer

    sm = SiteMap()
    ep_seen: "set[str]" = set()
    pr_seen: "set[str]" = set()

    def _add_endpoint(u: str):
        p = _path_of(u)
        if p and p not in ep_seen:
            ep_seen.add(p)
            sm.endpoints.append(p if not _query_params(u) else f"{p}?{'&'.join(_query_params(u))}")

    def _add_param(name: str):
        name = (name or "").strip()
        if name and name not in pr_seen:
            pr_seen.add(name)
            sm.params.append(name)

    # --- browser_probe coverage ---
    for key in ("discovered_endpoints", "network_endpoints", "js_endpoints"):
        for u in (bf.get(key) or []):
            _add_endpoint(str(u))
    for form in (bf.get("forms") or []):
        if not isinstance(form, dict):
            continue
        inputs = [str(i) for i in (form.get("inputs") or []) if i]
        sm.forms.append({"action": _path_of(form.get("action") or ""),
                         "method": str(form.get("method") or "get").lower(),
                         "inputs": inputs})
        for nm in inputs:
            _add_param(nm)
    for nm in (bf.get("parameters") or []):
        _add_param(str(nm))
    sm.cookies = list((bf.get("session_cookies") or {}).keys())

    # --- recon_scan facts ---
    sm.tech = _name_list(recon.get("tech"), key="name")
    sm.auth_pages = _name_list(recon.get("auth_pages"))
    jr = recon.get("js_recon") if isinstance(recon.get("js_recon"), dict) else {}
    for u in (jr.get("routes") or []):
        _add_endpoint(str(u))
    for form in (jr.get("forms") or []):
        if not isinstance(form, dict):
            continue
        name = str(form.get("param") or "")
        sm.forms.append({"action": _path_of(form.get("action") or ""),
                         "method": "get", "inputs": [name] if name else []})
        _add_param(name)
    tls = recon.get("tls") if isinstance(recon.get("tls"), dict) else {}
    if tls:
        sm.headers = {
            "hsts": tls.get("hsts"),
            "missing_security_headers": tls.get("missing_security_headers") or [],
        }
    return sm


def render_sitemap(sm: SiteMap, max_chars: int = 1500) -> str:
    """Compact SITE MAP block for the prompt. '' when the map is empty."""
    if sm is None or sm.is_empty():
        return ""
    lines = ["=== SITE MAP (auto-recon pre-pass -- discovered BEFORE turn 1; no need to re-run recon) ==="]
    if sm.endpoints:
        lines.append("endpoints: " + ", ".join(sm.endpoints[:25]))
    if sm.forms:
        for f in sm.forms[:12]:
            ins = ", ".join(f.get("inputs") or []) or "(no named inputs)"
            lines.append(f"  form {f.get('method', 'get').upper()} {f.get('action')} -> {ins}")
    if sm.params:
        lines.append("params: " + ", ".join(sm.params[:30]))
    if sm.cookies:
        lines.append("cookies: " + ", ".join(sm.cookies[:15]))
    if sm.tech:
        lines.append("tech: " + ", ".join(sm.tech[:12]))
    if sm.auth_pages:
        lines.append("auth pages: " + ", ".join(sm.auth_pages[:10]))
    if sm.headers.get("missing_security_headers"):
        lines.append("missing security headers: " + ", ".join(sm.headers["missing_security_headers"][:10]))
    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[:max_chars] + "\n...[site map truncated]..."
    return out


# ---------------------------------------------------------------------------
# Lightweight planner queue
# ---------------------------------------------------------------------------

# Ordered name rules (first match wins for the primary classification). Each:
# (compiled pattern, ordered candidate classes, human reason, base score).
# Higher score = tried earlier. Patterns match the PARAM NAME (case-insensitive).
_RULES: List[Tuple[re.Pattern, List[str], str, int]] = [
    (re.compile(r"(url|uri|link|callback|webhook|fetch|redirect|next|return|dest|continue|"
                r"website|site|host|domain|feed|rss|proxy|forward)", re.I),
     ["ssrf", "open-redirect", "xss"], "URL/redirect-shaped value", 90),
    (re.compile(r"(cmd|exec|command|\brun\b|ping|shell|process)", re.I),
     ["command-injection"], "command-shaped value", 88),
    (re.compile(r"(file|path|doc|download|upload|include|dir|folder|page|template|view|layout|load)", re.I),
     ["lfi", "path-traversal", "xxe"], "file/path-shaped value", 82),
    (re.compile(r"(^id$|_id$|id$|guid|uuid|productid|userid|orderid|account|\bno$|\bref$|number)", re.I),
     ["idor", "sqli"], "object-id-shaped value", 80),
    (re.compile(r"(comment|message|body|content|\btext\b|subject|title|description|feedback|review|post|author)", re.I),
     ["xss", "stored-xss"], "free-text field (stored-XSS surface)", 72),
    (re.compile(r"(search|^q$|query|term|keyword|^s$|lookup|find)", re.I),
     ["xss", "sqli"], "search-shaped value", 70),
    (re.compile(r"(user|username|login|email|mail|pass|passwd|password|token|auth|session|otp)", re.I),
     ["sqli", "auth"], "auth/identity field", 60),
    (re.compile(r"(sort|order|category|cat|group|lang|locale|type|mode|status|state|filter)", re.I),
     ["sqli", "xss"], "enum/sort-shaped value", 58),
]
_DEFAULT = (["xss", "sqli"], "generic reflected-input candidate", 40)


@dataclass
class Candidate:
    endpoint: str
    param: str
    vuln_classes: List[str]
    reason: str
    score: int


def classify_param(name: str, *, in_form: bool = False, method: str = "get") -> Tuple[List[str], str, int]:
    """Return (ordered vuln classes, reason, score) for a param name. First
    matching rule wins; a free-text field submitted via a form leans stored-XSS."""
    name = str(name or "")
    for pat, classes, reason, score in _RULES:
        if pat.search(name):
            classes = list(classes)
            bump = 0
            if "stored-xss" in classes and in_form and method.lower() in ("post", "put", "patch"):
                # A POSTed free-text field is a stronger stored-XSS lead than a GET echo.
                bump = 8
            return (classes, reason, score + bump)
    return (list(_DEFAULT[0]), _DEFAULT[1], _DEFAULT[2])


def build_planner_queue(sm: SiteMap) -> List[Candidate]:
    """Rank (endpoint, param, likely-classes) candidates from the site map.
    Deterministic: sorted by score desc, then endpoint, then param."""
    if sm is None:
        return []
    # Which (endpoint, param) came from a form, and with what method.
    form_meta: Dict[Tuple[str, str], str] = {}
    for form in sm.forms:
        if not isinstance(form, dict):
            continue
        path = _path_of(form.get("action") or "")
        method = str(form.get("method") or "get")
        for nm in (form.get("inputs") or []):
            if nm:
                form_meta[(path, str(nm))] = method

    cands: List[Candidate] = []
    for endpoint, param in sm.endpoint_params():
        method = form_meta.get((endpoint, param), "get")
        in_form = (endpoint, param) in form_meta
        classes, reason, score = classify_param(param, in_form=in_form, method=method)
        cands.append(Candidate(endpoint=endpoint, param=param,
                               vuln_classes=classes, reason=reason, score=score))
    cands.sort(key=lambda c: (-c.score, c.endpoint, c.param))
    return cands


def render_planner_queue(cands: List[Candidate], max_chars: int = 1200, cap: int = 15) -> str:
    """Compact, numbered PLANNER QUEUE block. '' when there are no candidates."""
    if not cands:
        return ""
    lines = ["=== PLANNER QUEUE (candidate hypotheses, highest-priority first -- GUIDANCE, not a "
             "constraint; deviate freely) ==="]
    for i, c in enumerate(cands[:cap], 1):
        lines.append(f"{i}. {c.endpoint} [{c.param}] -> {'/'.join(c.vuln_classes)}  ({c.reason})")
    if len(cands) > cap:
        lines.append(f"...[{len(cands) - cap} more candidate(s)]...")
    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[:max_chars] + "\n...[queue truncated]..."
    return out
