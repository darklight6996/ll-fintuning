#!/usr/bin/env python3
"""
core/tools/fetch_content_runner.py

READ-ONLY CONTENT reader (engine) -- the "let me actually SEE the page" primitive.

Why this exists: the model had no reliable way to read a page's actual content
back. `raw_http` reports only byte count + timing (never the body); `browser_exec`
only answers whether a specific marker executed via its detector (it is built to
CONFIRM payload execution, not to extract content). Across a live run the model
burned nearly its whole budget on `browser_exec`/`raw_http` workarounds against
the same endpoint -- hitting per-endpoint retry caps -- because it could not just
fetch a page and read its text/HTML/a specific field back.

This engine does exactly one benign thing: a single GET, and it returns a BOUNDED,
readable snippet of the response body (optionally a named CSS-ish extraction, e.g.
a CSRF token from `input[name=csrf]@value`). It makes NO vulnerability claim: the
output carries NO `vuln_signal`/`confirmed` field at all, so the evidence chain
never promotes a finding from it (it is a content exposer, not a detector).

Invoked as an external tool (argv in, single-line JSON out) exactly like the other
primitives, so it flows through the executor's gates, the scope lock, and
(classified from its ActionDefinition) sits at the observational Tier 0 -- same as
http_probe / browser_probe.

SAFETY
  * One GET. Read-only. Changes no state. No payloads.
  * Hard body cap (--max-chars, clamped) so a huge page can't blow out the prompt.
  * TLS verification is disabled (lab certs), same posture as http_probe.
  * Session auth (captured cookies/headers) is attached automatically, same as
    http_probe, so an authenticated page (e.g. one that carries a CSRF token) is
    readable; an explicit --cookie wins over the captured session.

OUTPUT (single JSON line on stdout)
  {"content": {"url":..., "status":..., "final_url":..., "bytes": <raw read>,
               "returned_chars": n, "truncated": bool, "title": "<if any>",
               "text": "<body snippet, capped>"}}
  plus, when --select was given:
  {"content": {... , "extract": {"selector":..., "attr":..., "matched": bool,
               "value": "<inner text or attribute value, or null>"}}}
  On any error: {"content": {"url":..., "error": "<message>"}} -- never a traceback,
  never a vuln_signal.
"""

import argparse
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser

_UA = "Mozilla/5.0 (compatible; ll-hunter/1.0; authorized-assessment)"
# Mirror http_probe's raw read ceiling; the returned snippet is then capped
# separately by --max-chars so the transcript/prompt stays bounded.
_MAX_READ_BYTES = 200_000
_DEFAULT_MAX_CHARS = 8000
_HARD_MAX_CHARS = 20000
# Void (self-closing) HTML elements: they carry no inner text, so a match on one
# exposes only its attributes (the CSRF-token case: <input name=csrf value=...>).
_VOID_ELEMENTS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
})


def _clamp_max_chars(v) -> int:
    try:
        n = int(v)
    except (TypeError, ValueError):
        return _DEFAULT_MAX_CHARS
    return max(200, min(n, _HARD_MAX_CHARS))


def _request_headers(explicit_cookie):
    """Base UA + captured session auth (cookies/headers from the inherited env),
    with an explicit --cookie winning over the captured session cookie. Mirrors
    http_probe's session-aware header construction; degrades to just the UA if the
    session_auth helper can't be imported."""
    headers = {"User-Agent": _UA, "Accept": "text/html,application/xhtml+xml,*/*"}
    try:
        from agents.common.session_auth import load_session_auth, merge_headers
    except Exception:
        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if _root not in sys.path:
            sys.path.insert(0, _root)
        try:
            from agents.common.session_auth import load_session_auth, merge_headers
        except Exception:
            load_session_auth = merge_headers = None
    if load_session_auth and merge_headers:
        cookies, sess_headers = load_session_auth()
        headers = merge_headers(headers, sess_headers, cookies)
    if explicit_cookie:
        headers["Cookie"] = explicit_cookie  # explicit wins
    return headers


def _opener():
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))


def _fetch(url, timeout, explicit_cookie):
    """Return (status, final_url, body_str). A 4xx/5xx still carries a body worth
    reading. Raises only for genuinely unreachable targets (caller turns that into
    a JSON error, never a traceback)."""
    req = urllib.request.Request(url, headers=_request_headers(explicit_cookie))
    try:
        with _opener().open(req, timeout=timeout) as r:
            raw = r.read(_MAX_READ_BYTES)
            return getattr(r, "status", None) or r.getcode(), r.geturl(), raw.decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            raw = e.read(_MAX_READ_BYTES)
        except Exception:
            raw = b""
        return e.code, url, raw.decode("utf-8", "replace")


class _TitleParser(HTMLParser):
    """Capture the first <title>'s text -- a cheap, always-useful page label."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._in_title = False
        self.title = None

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "title" and self.title is None:
            self._in_title = True

    def handle_endtag(self, tag):
        if tag.lower() == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title and self.title is None:
            t = data.strip()
            if t:
                self.title = t[:200]


def _parse_selector(selector):
    """Parse a compact selector into (tag, id, class, attr_name, attr_val).

    Grammar (each piece optional, in this order): tag, '#id', '.class',
    '[attr=value]'. Examples:
      input[name=csrf]   -> tag=input, attr name constraint name==csrf
      a.nav              -> tag=a, class 'nav'
      #main              -> id 'main'
      div[data-x="y"]    -> tag=div, attr data-x==y
    Returns a dict of constraints (None where absent). Never raises; an
    unparseable selector yields a tag-only / empty constraint set."""
    sel = (selector or "").strip()
    want = {"tag": None, "id": None, "cls": None, "attr": None, "attr_val": None}
    if not sel:
        return want
    # [attr=value] (value may be quoted or bare); strip it off first.
    if "[" in sel and sel.endswith("]"):
        head, _, attrpart = sel.partition("[")
        attrpart = attrpart[:-1]  # drop trailing ]
        if "=" in attrpart:
            an, _, av = attrpart.partition("=")
            want["attr"] = an.strip() or None
            want["attr_val"] = av.strip().strip("'\"") or None
        else:
            want["attr"] = attrpart.strip() or None
        sel = head
    # .class
    if "." in sel:
        sel, _, cls = sel.partition(".")
        want["cls"] = cls.strip() or None
    # #id
    if "#" in sel:
        sel, _, _id = sel.partition("#")
        want["id"] = _id.strip() or None
    want["tag"] = sel.strip().lower() or None
    return want


class _SelectParser(HTMLParser):
    """Find the FIRST element matching the parsed selector; capture its attributes
    (for --attr) and its inner text (depth-aware for nested same-name tags)."""
    def __init__(self, want):
        super().__init__(convert_charrefs=True)
        self._want = want
        self.matched = False
        self.matched_attrs = {}
        self._capturing = False
        self._cap_tag = None
        self._depth = 0
        self._buf = []

    def _attrs_dict(self, attrs):
        return {k.lower(): (v or "") for k, v in attrs}

    def _is_match(self, tag, ad):
        w = self._want
        if w["tag"] and tag != w["tag"]:
            return False
        if w["id"] and ad.get("id") != w["id"]:
            return False
        if w["cls"] and w["cls"] not in (ad.get("class", "").split()):
            return False
        if w["attr"] and ad.get(w["attr"].lower()) is None:
            return False
        if w["attr_val"] is not None and ad.get((w["attr"] or "").lower()) != w["attr_val"]:
            return False
        return True

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if not self.matched:
            ad = self._attrs_dict(attrs)
            if self._is_match(tag, ad):
                self.matched = True
                self.matched_attrs = ad
                if tag in _VOID_ELEMENTS:
                    return  # no inner text to capture
                self._capturing = True
                self._cap_tag = tag
                self._depth = 1
            return
        if self._capturing and tag == self._cap_tag:
            self._depth += 1  # nested same-name tag

    # Self-closing form (<input .../>) lands here, never getting an end tag.
    def handle_startendtag(self, tag, attrs):
        if not self.matched and self._is_match(tag.lower(), self._attrs_dict(attrs)):
            self.matched = True
            self.matched_attrs = self._attrs_dict(attrs)

    def handle_endtag(self, tag):
        if self._capturing and tag.lower() == self._cap_tag:
            self._depth -= 1
            if self._depth <= 0:
                self._capturing = False

    def handle_data(self, data):
        if self._capturing:
            self._buf.append(data)

    def inner_text(self):
        return "".join(self._buf).strip()


def _extract(body, selector, attr):
    want = _parse_selector(selector)
    p = _SelectParser(want)
    try:
        p.feed(body)
        p.close()
    except Exception:
        pass
    result = {"selector": selector, "attr": attr, "matched": bool(p.matched), "value": None}
    if not p.matched:
        return result
    if attr:
        val = p.matched_attrs.get(attr.lower())
        result["value"] = None if val is None else val[:_HARD_MAX_CHARS]
    else:
        result["value"] = p.inner_text()[:_HARD_MAX_CHARS]
    return result


def main():
    ap = argparse.ArgumentParser(description="Read-only content fetch + bounded body/field extraction.")
    ap.add_argument("--target", required=True, help="URL to GET.")
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--max-chars", type=int, default=_DEFAULT_MAX_CHARS,
                    help=f"Cap on the returned body snippet (clamped 200..{_HARD_MAX_CHARS}).")
    ap.add_argument("--select", default=None,
                    help="Optional selector for a named extraction, e.g. input[name=csrf] or a.nav or #main.")
    ap.add_argument("--attr", default=None,
                    help="With --select: return this attribute's value instead of inner text (e.g. value, href).")
    ap.add_argument("--cookie", default=None, help="Optional raw Cookie header value (wins over captured session).")
    args = ap.parse_args()

    url = args.target
    cap = _clamp_max_chars(args.max_chars)
    t0 = time.monotonic()
    try:
        status, final_url, body = _fetch(url, args.timeout, args.cookie)
    except Exception as e:
        print(json.dumps({"content": {"url": url, "error": f"{type(e).__name__}: {e}"[:300]}}, default=str))
        return

    title_p = _TitleParser()
    try:
        title_p.feed(body)
        title_p.close()
    except Exception:
        pass

    snippet = body[:cap]
    content = {
        "url": url,
        "final_url": final_url,
        "status": status,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "bytes": len(body),
        "returned_chars": len(snippet),
        "truncated": len(body) > len(snippet),
        "title": title_p.title,
        "text": snippet,
    }
    if args.select:
        content["extract"] = _extract(body, args.select, args.attr)
    print(json.dumps({"content": content}, default=str))


if __name__ == "__main__":
    main()
