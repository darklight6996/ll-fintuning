#!/usr/bin/env python3
"""
core/tools/ssrf_probe_runner.py

DETERMINISTIC SSRF confirmation engine (--sweep class-sweep spec; also usable
standalone). Same discipline as xxe_probe_runner.py / race_probe_runner.py:
the verdict is computed HERE from objective evidence, never asserted by the
model, and a body/status DIFFERENCE between control and attack is explicitly
NOT sufficient (that is exactly the false-positive pattern already caught and
fixed once in agents/base_agent.py::_confirmation_strength -- this engine is
the proactive version for SSRF specifically).

Contract: the model supplies a CONTROL value (a safe, known-external URL/host
the param should legitimately be able to fetch, e.g. a real public page) and
an ATTACK value (the internal/metadata target under test, e.g.
http://169.254.169.254/latest/meta-data/ or http://127.0.0.1:<port>/...),
either substituted into a URL query param or into a raw request body template
(for JSON/XML-bodied endpoints) via `{VALUE}`.

CONFIRM only if:
  1. The CONTROL request gets a normal response (no transport error) --
     proves the request SHAPE is one the endpoint accepts, so a failure on
     the attack side can't be blamed on malformed input.
  2. The ATTACK response contains `expect_marker` (a content signature that
     can ONLY appear if the server itself fetched the attack target --
     e.g. "ami-id"/"instance-id" for a cloud metadata endpoint, or a known
     string unique to an internal admin page) AND the control response does
     NOT contain it.
A connection-refused/timeout difference with no in-band marker is a `lead`,
never `proven` -- it is suggestive, not evidence that content was fetched.
"""

import argparse
import base64
import json
import os
import sys


def _emit(sig):
    print(json.dumps({"vuln_signal": sig}))


# DC-C: session cookies/headers for this run (reuse a login carried from a prior
# step); populated in main() from --cookies/--headers or the inherited env.
_SESSION_COOKIES = {}
_SESSION_HEADERS = {}


def _import_session_auth():
    try:
        from agents.common.session_auth import load_session_auth, merge_headers
    except Exception:
        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from agents.common.session_auth import load_session_auth, merge_headers
    return load_session_auth, merge_headers


def _apply_session(kwargs):
    """Fold captured session auth into a requests kwargs dict (model/content-type
    headers win; a Cookie is added only if absent)."""
    try:
        _, merge = _import_session_auth()
        kwargs["headers"] = merge(kwargs.get("headers"), _SESSION_HEADERS, _SESSION_COOKIES)
    except Exception:
        pass
    return kwargs


def _load_session(cookies_b64, headers_b64):
    global _SESSION_COOKIES, _SESSION_HEADERS
    try:
        load, _ = _import_session_auth()
        _SESSION_COOKIES, _SESSION_HEADERS = load(cookies_b64, headers_b64)
    except Exception:
        _SESSION_COOKIES, _SESSION_HEADERS = {}, {}


def _import_oob():
    """Import the shared OOB client whether this runner is executed as a script
    (script dir on sys.path) or imported as core.tools.ssrf_probe_runner."""
    try:
        from core.tools.oob_client import get_oob_client, OOBUnavailable
    except Exception:
        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from core.tools.oob_client import get_oob_client, OOBUnavailable
    return get_oob_client, OOBUnavailable


def _oob_signal(interactions, timeout, host, unavailable_reason=None):
    """Build the vuln_signal for an OOB SSRF attempt from the poll result ONLY.

    - channel unavailable           -> confirmed False, lead (VISIBLE reason)
    - an interaction was observed   -> confirmed True  (trusted-engine -> PROVEN)
    - no interaction within timeout -> confirmed False, strength 'lead'
    The verdict never depends on the in-band response: a blind SSRF's only proof
    is that the server itself reached the callback host."""
    if unavailable_reason:
        return {"confirmed": False, "vuln_class": "ssrf", "severity": "low", "strength": "lead",
                "summary": f"OOB channel unavailable ({unavailable_reason}); cannot attempt "
                           f"out-of-band confirmation. Treat as a lead.",
                "evidence": f"oob_host={host}"}
    if interactions:
        it = interactions[0]
        return {"confirmed": True, "vuln_class": "ssrf", "severity": "high",
                "summary": "SSRF CONFIRMED out-of-band: the target made an outbound "
                           f"{it.protocol.upper()} request to the unique OOB callback host -- objective "
                           "proof of server-side request forgery.",
                "evidence": f"oob interaction: protocol={it.protocol}, source={it.source}, "
                            f"timestamp={it.timestamp}, host={host}"}
    return {"confirmed": False, "vuln_class": "ssrf", "severity": "low", "strength": "lead",
            "summary": f"No out-of-band interaction on the unique callback host within {timeout}s. "
                       "The injection did not (observably) cause a server-side fetch; stays a lead, "
                       "not a false-negative dressed as proven.",
            "evidence": f"oob_host={host}, no_interaction_within={timeout}s"}


def run_oob(target, method, param, body_template, content_type, attack_template, timeout, client=None):
    """OOB SSRF confirmation: mint a unique callback host, inject it as the fetch
    target, fire the request best-effort, then poll the OOB service for a callback
    attributable to our token. Confirmation is objective (the server reached out),
    independent of the in-band response."""
    get_oob_client, OOBUnavailable = _import_oob()
    client = client or get_oob_client()
    try:
        tok = client.mint()
    except OOBUnavailable as exc:
        _emit(_oob_signal([], timeout, host="(unminted)", unavailable_reason=str(exc)))
        return

    # Inject the callback URL: honor an explicit {OOB} placeholder in the model's
    # attack template, else just use the minted URL as the attack value.
    attack_value = (attack_template.replace("{OOB}", tok.url)
                    if attack_template and "{OOB}" in attack_template else tok.url)

    # Fire best-effort -- a transport error here does NOT change the verdict (the
    # callback, if any, happens server-side regardless of what we get back).
    try:
        import requests
        url, body = _substitute(target, param, attack_value, body_template)
        kwargs = {"timeout": timeout}
        if body is not None:
            kwargs["data"] = body.encode("utf-8")
            kwargs["headers"] = {"Content-Type": content_type or "application/json"}
            url = target
        _apply_session(kwargs)  # DC-C: reuse captured session
        requests.request(method, url, **kwargs)
    except Exception:
        pass

    interactions = client.poll(tok.token, timeout=timeout)
    _emit(_oob_signal(interactions, timeout, host=tok.host))


def _substitute(url_or_template, param, value, body_template):
    if body_template:
        return None, body_template.replace("{VALUE}", value)
    import urllib.parse
    parts = urllib.parse.urlsplit(url_or_template)
    q = dict(urllib.parse.parse_qsl(parts.query, keep_blank_values=True))
    q[param] = value
    new_q = urllib.parse.urlencode(q)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, new_q, parts.fragment)), None


def run(target, method, param, control_value, attack_value, body_template, content_type, expect_marker, timeout):
    try:
        import requests
    except Exception:
        _emit({"confirmed": False, "vuln_class": "ssrf",
               "summary": "requests is not installed; cannot run ssrf_probe."})
        return

    def fire(value):
        url, body = _substitute(target, param, value, body_template)
        kwargs = {"timeout": timeout}
        if body is not None:
            kwargs["data"] = body.encode("utf-8")
            kwargs["headers"] = {"Content-Type": content_type or "application/json"}
            url = target
        _apply_session(kwargs)  # DC-C: reuse captured session
        try:
            return requests.request(method, url, **kwargs), None
        except Exception as exc:
            return None, str(exc)

    control_resp, control_err = fire(control_value)
    if control_resp is None:
        _emit({"confirmed": False, "vuln_class": "ssrf", "severity": "low",
               "summary": ("Control request (the safe/external value) failed at the transport level -- "
                           "cannot establish a baseline, so an attack-side failure proves nothing."),
               "evidence": f"control exception: {control_err}"})
        return

    attack_resp, attack_err = fire(attack_value)
    if attack_resp is None:
        if not expect_marker:
            _emit({"confirmed": False, "vuln_class": "ssrf", "severity": "low",
                   "summary": ("Attack request failed at the transport level (e.g. connection refused/"
                               "timeout to the internal target) while control succeeded -- SUGGESTIVE of "
                               "server-side fetch behavior differing by destination, but a timing/"
                               "connection difference alone is not in-band evidence of content being "
                               "fetched. Treat as a lead; supply expect_marker for an in-band check, or "
                               "escalate to an OOB/collaborator channel for objective proof."),
                   "evidence": f"control_status={control_resp.status_code}, attack exception: {attack_err}"})
        else:
            _emit({"confirmed": False, "vuln_class": "ssrf", "severity": "low",
                   "summary": "Attack request failed at the transport level; no marker to check.",
                   "evidence": f"attack exception: {attack_err}"})
        return

    if not expect_marker:
        _emit({"confirmed": False, "vuln_class": "ssrf", "severity": "low",
               "summary": ("No expect_marker given -- this engine only proves SSRF via an IN-BAND content "
                           "signature unique to the internal target (e.g. a cloud metadata field, or "
                           "distinctive text from an internal admin page). A bare status/body difference "
                           "is not proof. Supply expect_marker, or escalate to an OOB/collaborator channel."),
               "evidence": f"control_status={control_resp.status_code}, attack_status={attack_resp.status_code}"})
        return

    marker_in_attack = expect_marker in attack_resp.text
    marker_in_control = expect_marker in control_resp.text
    if marker_in_attack and not marker_in_control:
        _emit({"confirmed": True, "vuln_class": "ssrf", "severity": "high",
               "summary": "SSRF CONFIRMED: the attack target's content (expect_marker) was returned by "
                           "the server; the control (safe external target) did not produce it.",
               "evidence": f"expect_marker {expect_marker!r} present in attack response, absent from "
                           f"control response. attack excerpt: "
                           f"{attack_resp.text[max(0, attack_resp.text.find(expect_marker) - 40):][:200]!r}"})
        return

    _emit({"confirmed": False, "vuln_class": "ssrf", "severity": "low",
           "summary": "No fetch-content evidence: expect_marker did not appear in the attack response "
                       "(or appeared in both, which proves nothing).",
           "evidence": f"marker_in_attack={marker_in_attack}, marker_in_control={marker_in_control}"})


def main(argv=None):
    ap = argparse.ArgumentParser(description="Deterministic SSRF confirmation engine (control vs attack target).")
    ap.add_argument("--target", required=True)
    ap.add_argument("--method", default="GET")
    ap.add_argument("--param", default=None)
    ap.add_argument("--control-value", default=None)
    ap.add_argument("--attack-value", default=None)
    ap.add_argument("--body-template", default=None,
                     help="Raw body with a {VALUE} placeholder, for JSON/XML-bodied SSRF (overrides --param).")
    ap.add_argument("--content-type", default="application/json")
    ap.add_argument("--expect-marker", default=None)
    ap.add_argument("--timeout", type=int, default=10)
    ap.add_argument("--oob", action="store_true",
                    help="Out-of-band confirmation: inject a unique OOB callback host as the fetch "
                         "target and confirm via an observed interaction (for blind SSRF with no "
                         "in-band marker). Uses core/tools/oob_client.py.")
    ap.add_argument("--oob-timeout", type=int, default=20, help="Seconds to poll the OOB service.")
    ap.add_argument("--attack-template", default=None,
                    help="Optional attack value/body with a {OOB} placeholder for the callback URL; "
                         "if omitted in --oob mode the minted URL is used as the attack value.")
    ap.add_argument("--cookies", default=None, help="DC-C: base64 JSON session cookies (reuse a login).")
    ap.add_argument("--headers", default=None, help="DC-C: base64 JSON session/auth headers.")
    a = ap.parse_args(argv)
    _load_session(a.cookies, a.headers)  # DC-C
    if a.oob:
        run_oob(a.target, a.method, a.param, a.body_template, a.content_type,
                a.attack_template, a.oob_timeout)
        return
    if not a.body_template and not a.param:
        _emit({"confirmed": False, "vuln_class": "ssrf", "summary": "need either --param or --body-template"})
        return
    if a.control_value is None or a.attack_value is None:
        _emit({"confirmed": False, "vuln_class": "ssrf",
               "summary": "in-band mode needs --control-value and --attack-value (or use --oob)."})
        return
    run(a.target, a.method, a.param, a.control_value, a.attack_value, a.body_template,
        a.content_type, a.expect_marker, a.timeout)


if __name__ == "__main__":
    main(sys.argv[1:])
