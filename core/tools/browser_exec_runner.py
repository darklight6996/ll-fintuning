#!/usr/bin/env python3
"""
core/tools/browser_exec_runner.py

MODEL-AUTHORED BROWSER-EXECUTION engine (Shape D: client / browser context). Loads
one authorized URL in headless Chromium, EXECUTES the page JavaScript, and reports
whether an injected benign payload actually RAN -- the gold-standard oracle for
DOM / reflected / stored XSS: real script execution in the target origin, not a
reflection-diff guess.

The model authors the payload (embedded in the URL) plus a unique MARKER its benign
canary surfaces (alert('MARKER') / console.log('MARKER')), and optionally a JS
detector expression evaluated after load. The verdict is computed HERE from what
actually fired, not asserted by the model.

argv in, one JSON line out (a vuln_signal), like the other detection engines.

SAFETY (detection-only):
  * Loads ONLY the authorized --url; a benign marker canary; dialogs are captured
    and dismissed (never blocks). No exfiltration, no second victim, no weaponized
    payload -- it observes EXECUTION of a marker, nothing more.
  * Bounded nav timeout; headless; WSL-hardened launch flags.
  * GRACEFUL: if Playwright/Chromium is unavailable, emits a clean non-finding.
"""

import argparse
import base64
import json
import os
import re
import sys


def _emit(sig):
    print(json.dumps({"vuln_signal": sig}))


def _root_cause(exc_text):
    text = exc_text or ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in lines:
        if "error while loading shared libraries" in ln:
            m = re.search(r"(lib[\w.+-]+\.so[\w.]*)", ln)
            return (f"Chromium is missing a system library ({m.group(1) if m else 'a lib'}); "
                    f"run `playwright install-deps chromium`.")
    return (lines[0][:200] if lines else "unknown browser failure")


def _detector_confirms_execution(marker, detector_result):
    """Whether an authored JS detector result is PROOF the injected payload EXECUTED.

    A merely *truthy* detector value is NOT proof of execution. ``detector_js`` is
    arbitrary JavaScript and is routinely (ab)used as a plain DOM / value-EXTRACTION
    utility that has nothing to do with the payload running -- e.g.
    ``document.querySelector('form[action="/post/comment"]').outerHTML`` (grabs a form),
    ``document.querySelector('input[name="csrf"]').value`` (grabs a token),
    ``document.title``, or ``document.body.innerHTML.includes('marker-never-injected')``
    (a bare boolean). Treating any non-empty return as confirmed high-severity XSS is a
    false positive: the detector expression ran without throwing, nothing was executed.

    Confirm ONLY when the result carries back the unique MARKER canary that the benign
    payload surfaces ON EXECUTION -- the model pollutes a DOM property / JS global with
    the marker and the detector reads it back (the authoring contract's "reading a DOM
    property/sink you polluted"). Guard against the marker appearing only as inert
    REFLECTED markup (a raw-HTML dump of the page that happens to contain the literal,
    non-executed payload text): that is reflection, not execution, so a result that looks
    like HTML/markup does not confirm. Preferred execution oracles remain a fired JS
    dialog or a console write carrying the marker (handled in ``_verdict``).
    """
    if not marker:
        return False
    result = str(detector_result)
    if marker not in result:
        return False
    # Reflection guard: a result that looks like an HTML/markup blob may just be the
    # inert reflected payload text, not an executed sentinel the detector read back.
    if re.search(r"<[a-zA-Z/!][^>]*>", result):
        return False
    return True


def _verdict(marker, dialogs, consoles, errors, detector, detector_ok, detector_result):
    """Pure oracle: compute the vuln_signal from what ACTUALLY fired in the browser.

    Factored out of ``run`` so the confirmation logic is unit-testable without Chromium
    (see tests/test_browser_exec_verdict.py). Confirmation requires real evidence of the
    injected payload EXECUTING -- a JS dialog that fired, the unique marker surfaced via
    a dialog/console write, or a detector that read back the executed marker sentinel --
    never merely "the detector expression ran and returned something non-empty".
    """
    # 1) The injected canary EXECUTED: it surfaced via a dialog or a console write. Both
    #    channels only produce output when script actually RAN in the target origin.
    if marker:
        for d in dialogs:
            if marker in (d.get("message") or ""):
                return {"confirmed": True, "vuln_class": "xss", "severity": "high",
                        "summary": "browser_exec: injected canary EXECUTED (script ran in the target origin).",
                        "evidence": f"{d['type']} dialog message contained {marker!r}."}
        for c in consoles:
            if marker in c:
                return {"confirmed": True, "vuln_class": "xss", "severity": "high",
                        "summary": "browser_exec: injected canary EXECUTED (console write from the payload).",
                        "evidence": f"console output contained {marker!r}."}

    # 2) Any JS dialog firing is, by itself, script execution.
    if dialogs:
        d = dialogs[0]
        return {"confirmed": True, "vuln_class": "xss", "severity": "high",
                "summary": "browser_exec: a JavaScript dialog fired from the injected payload (script executed).",
                "evidence": f"{d['type']} dialog: {str(d.get('message'))[:160]!r}."}

    # 3) Detector: confirm ONLY when it carries back the unique marker sentinel the
    #    payload writes on EXECUTION. A bare truthy value is a DOM-extraction utility,
    #    not execution evidence (see _detector_confirms_execution) -- that was the
    #    false-positive bug (grabbing a form's HTML / a CSRF token / document.title and
    #    reporting confirmed high-severity XSS).
    if detector and detector_ok and _detector_confirms_execution(marker, detector_result):
        return {"confirmed": True, "vuln_class": "xss", "severity": "high",
                "summary": ("browser_exec: the authored JS detector read back the injected marker "
                            "sentinel in the target origin (payload executed)."),
                "evidence": f"detector result carried the marker {marker!r}: {str(detector_result)[:160]!r}."}

    # Non-finding. Surface what the detector returned (for the operator) but make clear a
    # non-empty value is NOT a confirmation.
    extra = ""
    if detector and detector_ok and detector_result not in (None, "", False, 0):
        extra = (f" The detector returned {str(detector_result)[:120]!r}, which is NOT proof of "
                 f"execution: it confirms only when it returns the unique marker your payload writes "
                 f"on execution, not raw DOM content or an extracted value.")
    return {"confirmed": False, "vuln_class": "xss", "severity": "low",
            "summary": ("browser_exec: payload did not execute (no dialog / marker / executed-sentinel "
                        f"detector hit). {len(dialogs)} dialog(s), {len(consoles)} console line(s), "
                        f"{len(errors)} page error(s)." + extra +
                        " Adjust the injection context (HTML / attribute / JS-string / URL) or the sink trigger.")}


def run(url, marker, detector, click_selector, timeout_ms, cookies=None, headers=None):
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        _emit({"confirmed": False, "vuln_class": "xss",
               "summary": "Headless browser (Playwright) is not installed; cannot run browser_exec. "
                          "Install at setup (pip install playwright && playwright install chromium)."})
        return

    dialogs, consoles, errors = [], [], []
    detector_result, detector_ok = None, False

    try:
        with sync_playwright() as pw:
            _launch_kwargs = dict(
                headless=True, chromium_sandbox=False,
                args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage",
                      "--disable-gpu", "--disable-software-rasterizer"],
            )
            # E2 egress wiring: route Chromium through the mediated egress proxy
            # (it ignores HTTP_PROXY env vars) when command_executor started one.
            _egress = os.environ.get("PENTEST_EGRESS_PROXY", "").strip()
            if _egress:
                _launch_kwargs["proxy"] = {"server": _egress}
            browser = pw.chromium.launch(**_launch_kwargs)
            # DC-C: carry a captured session into the browser context (reuse a login).
            _ctx_kwargs = dict(ignore_https_errors=True)
            if headers:
                _ctx_kwargs["extra_http_headers"] = dict(headers)
            ctx = browser.new_context(**_ctx_kwargs)
            if cookies:
                try:
                    ctx.add_cookies([{"name": k, "value": v, "url": url} for k, v in cookies.items()])
                except Exception:
                    pass
            page = ctx.new_page()

            def _on_dialog(d):
                try:
                    dialogs.append({"type": d.type, "message": d.message})
                finally:
                    try:
                        d.dismiss()
                    except Exception:
                        pass
            page.on("dialog", _on_dialog)
            page.on("console", lambda m: consoles.append(m.text) if len(consoles) < 100 else None)
            page.on("pageerror", lambda e: errors.append(str(e)) if len(errors) < 50 else None)

            try:
                page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            except Exception:
                pass
            try:
                page.wait_for_timeout(1200)  # let late JS / event-driven sinks fire
            except Exception:
                pass

            if click_selector:
                try:
                    page.click(click_selector, timeout=3000)
                    page.wait_for_timeout(800)
                except Exception:
                    pass

            if detector:
                try:
                    detector_result = page.evaluate(detector)
                    detector_ok = True
                except Exception as e:
                    detector_result, detector_ok = f"{type(e).__name__}: {e}", False
    except Exception as e:
        _emit({"confirmed": False, "vuln_class": "xss",
               "summary": f"browser_exec launch/navigation failed: {_root_cause(str(e))}"})
        return

    # Oracle (verdict computed HERE from what actually fired, never asserted by the
    # model): a dialog firing, the marker surfaced in a dialog/console, or a detector
    # that read back the executed marker sentinel == the injected script EXECUTED in the
    # target origin == XSS proven. A merely truthy detector is NOT execution evidence.
    _emit(_verdict(marker, dialogs, consoles, errors, detector, detector_ok, detector_result))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Model-authored headless-browser execution probe (detection-only).")
    ap.add_argument("--url", required=True)
    ap.add_argument("--marker", default=None)
    ap.add_argument("--detector-b64", default=None)
    ap.add_argument("--click-selector", default=None)
    ap.add_argument("--timeout-ms", type=int, default=15000)
    ap.add_argument("--cookies", default=None, help="DC-C: base64 JSON session cookies (reuse a login).")
    ap.add_argument("--headers", default=None, help="DC-C: base64 JSON session/auth headers.")
    args = ap.parse_args(argv)
    detector = base64.b64decode(args.detector_b64).decode("utf-8", "replace") if args.detector_b64 else None
    try:
        from agents.common.session_auth import load_session_auth as _load
    except Exception:
        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from agents.common.session_auth import load_session_auth as _load
    _cookies, _headers = _load(args.cookies, args.headers)
    try:
        run(args.url, args.marker, detector, args.click_selector, max(3000, min(args.timeout_ms, 25000)),
            cookies=_cookies, headers=_headers)
    except Exception as e:
        _emit({"confirmed": False, "vuln_class": "xss",
               "summary": f"browser_exec internal error: {_root_cause(str(e))}"})


if __name__ == "__main__":
    main()
