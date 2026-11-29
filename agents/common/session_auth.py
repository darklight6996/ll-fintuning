"""
agents/common/session_auth.py

DC-C -- SHARED SESSION / COOKIE STATE ACROSS TOOLS.

Every probe runs as an isolated subprocess with its own fresh HTTP client, so
without a shared channel the agent cannot carry an authenticated session from one
tool (a browser_probe crawl, or a self_script login) into the next
(http_probe / ssrf_probe / xxe_probe / race_probe / raw_http / browser_exec) --
it hits 401s/redirects and has to re-authenticate inside every script.

This module is the thin, uniform glue:

  * STORE: the captured cookies/auth-headers live in EvidenceStore
    (set_session_auth / get_session_auth) -- the one place session state is held.
  * AUTO-WIRE: base_agent exports the stored state to the process environment
    (PENTEST_SESSION_COOKIES / PENTEST_SESSION_HEADERS, base64 JSON). The executor
    runs every probe with os.environ.copy(), so a session captured in step N is
    inherited by a probe subprocess in step N+2 with no per-call plumbing.
  * EXPLICIT: each probe runner also accepts --cookies / --headers (base64 JSON)
    for direct/CLI use and testing; an explicit arg overrides the env.
  * APPLY: helpers fold the resolved cookies/headers into whatever request shape a
    given runner uses (urllib headers, requests kwargs, a raw header block, a
    Playwright context).

SECURITY: this carries ONLY session/auth material the agent itself captured from
the authorized target; it never widens scope or egress. All network still routes
through the E2 egress proxy unchanged.
"""

import base64
import json
import os
from typing import Dict, Optional, Tuple

ENV_COOKIES = "PENTEST_SESSION_COOKIES"
ENV_HEADERS = "PENTEST_SESSION_HEADERS"


def _encode(d: Optional[Dict[str, str]]) -> str:
    return base64.b64encode(json.dumps(d or {}).encode("utf-8")).decode("ascii")


def _decode(b64: Optional[str]) -> Dict[str, str]:
    if not b64:
        return {}
    try:
        obj = json.loads(base64.b64decode(b64).decode("utf-8", "replace"))
        return {str(k): str(v) for k, v in obj.items()} if isinstance(obj, dict) else {}
    except Exception:
        return {}


def load_session_auth(cookies_b64: Optional[str] = None,
                      headers_b64: Optional[str] = None) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Resolve (cookies, headers) for a runner: an explicit --cookies/--headers
    base64 arg wins; otherwise fall back to the inherited env (the auto-wire)."""
    cookies = _decode(cookies_b64) if cookies_b64 else _decode(os.environ.get(ENV_COOKIES))
    headers = _decode(headers_b64) if headers_b64 else _decode(os.environ.get(ENV_HEADERS))
    return cookies, headers


def cookie_header(cookies: Optional[Dict[str, str]]) -> str:
    """Render a Cookie header value: 'k=v; k2=v2' (empty string if none)."""
    if not cookies:
        return ""
    return "; ".join(f"{k}={v}" for k, v in cookies.items())


def merge_headers(base_headers: Optional[Dict[str, str]],
                  session_headers: Optional[Dict[str, str]],
                  cookies: Optional[Dict[str, str]]) -> Dict[str, str]:
    """Merge session auth into a request's headers. The caller's/model's own
    headers WIN over session headers (never clobber an explicit value); a Cookie
    header is added from `cookies` only if one is not already present."""
    out: Dict[str, str] = {}
    out.update(session_headers or {})
    out.update(base_headers or {})
    if cookies and not any(k.lower() == "cookie" for k in out):
        out["Cookie"] = cookie_header(cookies)
    return out


def argv_for(cookies: Optional[Dict[str, str]], headers: Optional[Dict[str, str]]) -> list:
    """Build the ['--cookies', b64, '--headers', b64] argv additions for the
    present pieces (used where a builder wants to pass session auth explicitly)."""
    argv = []
    if cookies:
        argv += ["--cookies", _encode(cookies)]
    if headers:
        argv += ["--headers", _encode(headers)]
    return argv


def export_env(cookies: Optional[Dict[str, str]], headers: Optional[Dict[str, str]]) -> None:
    """Export the stored session auth to the process env so every subsequent probe
    subprocess (run with os.environ.copy()) inherits it. Clears a side when empty."""
    if cookies:
        os.environ[ENV_COOKIES] = _encode(cookies)
    else:
        os.environ.pop(ENV_COOKIES, None)
    if headers:
        os.environ[ENV_HEADERS] = _encode(headers)
    else:
        os.environ.pop(ENV_HEADERS, None)


def clear_env() -> None:
    os.environ.pop(ENV_COOKIES, None)
    os.environ.pop(ENV_HEADERS, None)
