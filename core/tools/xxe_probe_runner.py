#!/usr/bin/env python3
"""
core/tools/xxe_probe_runner.py

DETERMINISTIC XXE confirmation engine (--sweep class-sweep spec; also usable
standalone). Built directly in response to a live, confirmed false positive
(2026-11-25 blind A/B run 1, logged in work.md): a self_script sent a
form-encoded POST to an XML-only endpoint, got two DIFFERENT XML-parser error
messages for control vs attack (NEITHER reached real app logic), and its
"Response body changed" claim slipped through confirmation-rigor as a PROVEN
SSRF finding. The structural fix for that was reactive (demote on the parser-
error signature strings); this engine is the PROACTIVE fix -- it REFUSES to
call anything confirmed unless:
  1. The CONTROL request itself succeeds (no XML-parser-error signature, a
     real HTTP response) -- i.e. the body format the model sent is one the
     endpoint actually accepts. If the control itself errors, the verdict is
     a `lead` naming the exact fix needed (rewrite as well-formed XML), never
     a diff-based guess.
  2. The ATTACK request's response contains an `expect_marker` the CONTROL's
     response does NOT contain -- an in-band, content-based confirmation
     (file disclosure via an external/internal entity), not a status/body
     "changed" claim. Blind XXE (no in-band marker possible) is explicitly
     NOT provable by this engine and always returns `lead`.

The model supplies the control/attack XML bodies (it has observed the app's
real request shape) and the marker to look for; the engine computes the
verdict OBJECTIVELY from both responses, same pattern as race_probe_runner.py.
"""

import argparse
import base64
import json
import os
import sys


# DC-C: session cookies/headers for this run (reuse a login carried from a prior step).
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


def _merge_session_headers(base_headers):
    """Return base_headers with captured session auth folded in (base wins)."""
    try:
        _, merge = _import_session_auth()
        return merge(base_headers, _SESSION_HEADERS, _SESSION_COOKIES)
    except Exception:
        return dict(base_headers or {})


def _load_session(cookies_b64, headers_b64):
    global _SESSION_COOKIES, _SESSION_HEADERS
    try:
        load, _ = _import_session_auth()
        _SESSION_COOKIES, _SESSION_HEADERS = load(cookies_b64, headers_b64)
    except Exception:
        _SESSION_COOKIES, _SESSION_HEADERS = {}, {}


def _import_oob():
    """Import the shared OOB client whether run as a script or imported as a module."""
    try:
        from core.tools.oob_client import get_oob_client, OOBUnavailable
    except Exception:
        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from core.tools.oob_client import get_oob_client, OOBUnavailable
    return get_oob_client, OOBUnavailable


def _oob_signal(interactions, timeout, host, unavailable_reason=None):
    """vuln_signal for an OOB XXE attempt, from the poll result ONLY (blind XXE's
    only objective proof is the target resolving the external entity out-of-band)."""
    if unavailable_reason:
        return {"confirmed": False, "vuln_class": "xxe", "severity": "low", "strength": "lead",
                "summary": f"OOB channel unavailable ({unavailable_reason}); cannot attempt "
                           f"out-of-band confirmation. Treat as a lead.",
                "evidence": f"oob_host={host}"}
    if interactions:
        it = interactions[0]
        return {"confirmed": True, "vuln_class": "xxe", "severity": "high",
                "summary": "XXE CONFIRMED out-of-band: the target resolved the injected external entity "
                           f"and made an outbound {it.protocol.upper()} request to the unique OOB host -- "
                           "objective proof the XML parser processed the external entity.",
                "evidence": f"oob interaction: protocol={it.protocol}, source={it.source}, "
                            f"timestamp={it.timestamp}, host={host}"}
    return {"confirmed": False, "vuln_class": "xxe", "severity": "low", "strength": "lead",
            "summary": f"No out-of-band interaction on the unique callback host within {timeout}s. "
                       "The external entity did not (observably) resolve; stays a lead.",
            "evidence": f"oob_host={host}, no_interaction_within={timeout}s"}


def run_oob(target, method, attack_body, content_type, headers, timeout, client=None):
    """OOB XXE confirmation: mint a unique callback host, substitute it into the
    attack body's {OOB} placeholder (the external-entity SYSTEM URL), fire
    best-effort, then poll for an interaction attributable to our token."""
    get_oob_client, OOBUnavailable = _import_oob()
    client = client or get_oob_client()
    try:
        tok = client.mint()
    except OOBUnavailable as exc:
        _emit(_oob_signal([], timeout, host="(unminted)", unavailable_reason=str(exc)))
        return

    if not attack_body or "{OOB}" not in attack_body:
        _emit({"confirmed": False, "vuln_class": "xxe", "severity": "low", "strength": "lead",
               "summary": "OOB mode needs an attack body containing a {OOB} placeholder in the external "
                          "entity's SYSTEM URL (e.g. <!ENTITY xxe SYSTEM \"{OOB}\">). Treat as a lead.",
               "evidence": f"oob_host={tok.host}"})
        return
    body = attack_body.replace("{OOB}", tok.url)

    try:
        import requests
        hdrs = dict(headers or {})
        hdrs.setdefault("Content-Type", content_type or "application/xml")
        hdrs = _merge_session_headers(hdrs)  # DC-C: reuse captured session
        requests.request(method, target, data=body.encode("utf-8"), headers=hdrs, timeout=timeout)
    except Exception:
        pass

    interactions = client.poll(tok.token, timeout=timeout)
    _emit(_oob_signal(interactions, timeout, host=tok.host))

_XML_PARSER_ERROR_SIGNATURES = (
    "saxparseexception", "content is not allowed in prolog",
    "entities are not allowed", "doctype is disallowed",
    "xml parse error", "unexpected end of file",
)


def _emit(sig):
    print(json.dumps({"vuln_signal": sig}))


def _looks_like_parser_error(body):
    low = (body or "").lower()
    return next((sig for sig in _XML_PARSER_ERROR_SIGNATURES if sig in low), None)


def run(target, method, control_body, attack_body, content_type, expect_marker, headers, timeout):
    try:
        import requests
    except Exception:
        _emit({"confirmed": False, "vuln_class": "xxe",
               "summary": "requests is not installed; cannot run xxe_probe."})
        return

    hdrs = dict(headers or {})
    hdrs.setdefault("Content-Type", content_type or "application/xml")
    hdrs = _merge_session_headers(hdrs)  # DC-C: reuse captured session
    try:
        control_resp = requests.request(method, target, data=control_body.encode("utf-8"),
                                         headers=hdrs, timeout=timeout)
    except Exception as exc:
        _emit({"confirmed": False, "vuln_class": "xxe", "severity": "low",
               "summary": "Control request errored at the transport level (not a parser/app response).",
               "evidence": f"control request exception: {exc}"})
        return

    control_err = _looks_like_parser_error(control_resp.text)
    if control_err:
        _emit({"confirmed": False, "vuln_class": "xxe", "severity": "low",
               "summary": ("Control request itself hit an XML-parser error -- the request body format is "
                           "wrong for this endpoint, not evidence of anything. Rewrite control_body as "
                           "well-formed XML this endpoint actually accepts (check the real sample request "
                           "from browser_probe) and retry."),
               "evidence": f"control response contained XML-parser-error signature {control_err!r}: "
                           f"{control_resp.text[:300]!r}"})
        return

    try:
        attack_resp = requests.request(method, target, data=attack_body.encode("utf-8"),
                                        headers=hdrs, timeout=timeout)
    except Exception as exc:
        _emit({"confirmed": False, "vuln_class": "xxe", "severity": "low",
               "summary": "Attack request errored at the transport level.",
               "evidence": f"attack request exception: {exc}"})
        return

    attack_err = _looks_like_parser_error(attack_resp.text)
    if attack_err:
        _emit({"confirmed": False, "vuln_class": "xxe", "severity": "low",
               "summary": (f"Attack request hit an XML-parser error ({attack_err!r}) while the control "
                           "succeeded. If it is a syntax error (e.g. <!DOCTYPE> placed before <?xml>), "
                           "fix the XML declaration order and retry; if entities/DOCTYPE are disallowed, "
                           "consider oob=true or a different injection vector."),
               "evidence": f"attack_status={attack_resp.status_code}, parser_error={attack_err!r}: "
                           f"{attack_resp.text[:300]!r}"})
        return

    if not expect_marker:
        _emit({"confirmed": False, "vuln_class": "xxe", "severity": "low",
               "summary": ("No expect_marker given -- this engine only proves XXE via an IN-BAND content "
                           "signature (e.g. a known file's distinctive content, or a reflected entity "
                           "value). Blind/OOB XXE cannot be objectively confirmed by this engine; supply "
                           "expect_marker, or treat this as a lead pending an out-of-band channel."),
               "evidence": f"control_status={control_resp.status_code}, attack_status={attack_resp.status_code}"})
        return

    marker_in_attack = expect_marker in attack_resp.text
    marker_in_control = expect_marker in control_resp.text
    if marker_in_attack and not marker_in_control:
        _emit({"confirmed": True, "vuln_class": "xxe", "severity": "high",
               "summary": "XXE CONFIRMED: the attack body's external/internal entity resolved and its "
                           "content (expect_marker) appeared in the response; the control (well-formed, "
                           "no entity) did not produce it.",
               "evidence": f"expect_marker {expect_marker!r} present in attack response, absent from "
                           f"control response. attack excerpt: "
                           f"{attack_resp.text[max(0, attack_resp.text.find(expect_marker) - 40):][:200]!r}"})
        return

    _emit({"confirmed": False, "vuln_class": "xxe", "severity": "low",
           "summary": "No entity resolution evidence: expect_marker did not appear in the attack response "
                       "(or appeared in both, which proves nothing).",
           "evidence": (f"marker_in_attack={marker_in_attack}, marker_in_control={marker_in_control}, "
                        f"attack_status={attack_resp.status_code}, "
                        f"attack_excerpt={attack_resp.text[:300]!r}")})


def main(argv=None):
    ap = argparse.ArgumentParser(description="Deterministic XXE confirmation engine (control vs attack XML body).")
    ap.add_argument("--target", required=True)
    ap.add_argument("--method", default="POST")
    ap.add_argument("--control-body-b64", default=None)
    ap.add_argument("--attack-body-b64", required=True)
    ap.add_argument("--content-type", default="application/xml")
    ap.add_argument("--expect-marker", default=None)
    ap.add_argument("--headers-b64", default=None)
    ap.add_argument("--timeout", type=int, default=10)
    ap.add_argument("--oob", action="store_true",
                    help="Out-of-band confirmation for blind XXE: inject a unique OOB callback host into "
                         "the attack body's {OOB} placeholder and confirm via an observed interaction. "
                         "Uses core/tools/oob_client.py.")
    ap.add_argument("--oob-timeout", type=int, default=20, help="Seconds to poll the OOB service.")
    ap.add_argument("--cookies", default=None, help="DC-C: base64 JSON session cookies (reuse a login).")
    ap.add_argument("--headers", default=None, help="DC-C: base64 JSON session/auth headers.")
    a = ap.parse_args(argv)
    _load_session(a.cookies, a.headers)  # DC-C
    try:
        attack_body = base64.b64decode(a.attack_body_b64).decode("utf-8", "replace")
        headers = json.loads(base64.b64decode(a.headers_b64).decode("utf-8", "replace")) if a.headers_b64 else {}
    except Exception as exc:
        _emit({"confirmed": False, "vuln_class": "xxe", "summary": f"bad input: {exc}"})
        return
    if a.oob:
        run_oob(a.target, a.method, attack_body, a.content_type, headers, a.oob_timeout)
        return
    if a.control_body_b64 is None:
        _emit({"confirmed": False, "vuln_class": "xxe",
               "summary": "in-band mode needs --control-body-b64 (or use --oob)."})
        return
    try:
        control_body = base64.b64decode(a.control_body_b64).decode("utf-8", "replace")
    except Exception as exc:
        _emit({"confirmed": False, "vuln_class": "xxe", "summary": f"bad input: {exc}"})
        return
    run(a.target, a.method, control_body, attack_body, a.content_type, a.expect_marker, headers, a.timeout)


if __name__ == "__main__":
    main(sys.argv[1:])
