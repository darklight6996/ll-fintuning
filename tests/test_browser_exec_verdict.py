"""
tests/test_browser_exec_verdict.py

Regression tests for the browser_exec confirmation oracle
(core/tools/browser_exec_runner.py::_verdict / _detector_confirms_execution).

BUG (found in a live --blind run): the runner treated ANY truthy detector_js
return value as proof of confirmed high-severity XSS, with no tie to an injected
payload executing. Three real false positives from that run:

  * detector `document.body.innerHTML.includes('comment-form-test')` where the
    marker was never injected -> came back confirmed:true/xss/high.
  * detector `document.querySelector('form[action="/post/comment"]').outerHTML`
    -- plain DOM extraction of a form -> confirmed:true/xss/high.
  * detector `document.querySelector('input[name="csrf"]').value` -- extracting a
    CSRF token string -> confirmed:true/xss/high.

None involved an injected payload executing. Confirmation now requires real
execution evidence: a fired JS dialog, the unique marker surfaced via a
dialog/console write, or a detector that reads back the executed marker sentinel.
"""

import pytest

from core.tools.browser_exec_runner import _detector_confirms_execution, _verdict

MARKER = "canary_7f3a91"


def _is_false(sig):
    assert sig["confirmed"] is False, sig
    # A non-finding must never claim high-severity XSS.
    assert sig.get("severity") != "high", sig


def _is_high_xss(sig):
    assert sig["confirmed"] is True, sig
    assert sig["vuln_class"] == "xss"
    assert sig["severity"] == "high"


# --- The exact false positives from the live run -------------------------------

def test_fp_innerHTML_includes_marker_never_injected():
    # document.body.innerHTML.includes('comment-form-test') -> boolean. The marker
    # was never injected, so even a True boolean is not execution proof.
    sig = _verdict(marker="comment-form-test", dialogs=[], consoles=[], errors=[],
                   detector="document.body.innerHTML.includes('comment-form-test')",
                   detector_ok=True, detector_result=True)
    _is_false(sig)


def test_fp_form_outerhtml_extraction():
    form_html = '<form action="/post/comment" method="POST"><input name="csrf" value="abc"></form>'
    sig = _verdict(marker=MARKER, dialogs=[], consoles=[], errors=[],
                   detector='document.querySelector(\'form[action="/post/comment"]\').outerHTML',
                   detector_ok=True, detector_result=form_html)
    _is_false(sig)


def test_fp_csrf_token_extraction():
    sig = _verdict(marker=MARKER, dialogs=[], consoles=[], errors=[],
                   detector='document.querySelector(\'input[name="csrf"]\').value',
                   detector_ok=True, detector_result="9c2b1e4af0d7c8")
    _is_false(sig)


def test_fp_document_title():
    # The acceptance example: a detector that just returns document.title must never
    # confirm against an arbitrary page.
    sig = _verdict(marker=MARKER, dialogs=[], consoles=[], errors=[],
                   detector="document.title", detector_ok=True,
                   detector_result="My Blog — Comments")
    _is_false(sig)


def test_fp_reflected_marker_in_markup_is_not_execution():
    # The marker IS present, but only as inert reflected markup (the payload text was
    # echoed into the page without executing). Reflection != execution.
    reflected = f"<div>comment: <script>alert('{MARKER}')</script></div>"
    assert _detector_confirms_execution(MARKER, reflected) is False
    sig = _verdict(marker=MARKER, dialogs=[], consoles=[], errors=[],
                   detector="document.body.innerHTML", detector_ok=True,
                   detector_result=reflected)
    _is_false(sig)


# --- Real execution must still confirm (no regression) -------------------------

def test_tp_dialog_with_marker():
    sig = _verdict(marker=MARKER, dialogs=[{"type": "alert", "message": MARKER}],
                   consoles=[], errors=[], detector=None, detector_ok=False,
                   detector_result=None)
    _is_high_xss(sig)


def test_tp_console_with_marker():
    sig = _verdict(marker=MARKER, dialogs=[], consoles=[f"log: {MARKER}"], errors=[],
                   detector=None, detector_ok=False, detector_result=None)
    _is_high_xss(sig)


def test_tp_any_dialog_fires():
    # A dialog firing is script execution even if the message does not carry the marker.
    sig = _verdict(marker=MARKER, dialogs=[{"type": "alert", "message": "1"}],
                   consoles=[], errors=[], detector=None, detector_ok=False,
                   detector_result=None)
    _is_high_xss(sig)


def test_tp_detector_reads_back_executed_marker_sentinel():
    # The documented legitimate detector pattern: payload writes the marker to a JS
    # global on execution (window.__x = MARKER) and the detector reads it back clean.
    assert _detector_confirms_execution(MARKER, MARKER) is True
    sig = _verdict(marker=MARKER, dialogs=[], consoles=[], errors=[],
                   detector="window.__x", detector_ok=True, detector_result=MARKER)
    _is_high_xss(sig)


# --- _detector_confirms_execution unit edges -----------------------------------

@pytest.mark.parametrize("marker,result,expected", [
    (MARKER, MARKER, True),                       # clean sentinel read-back
    (MARKER, f"value={MARKER}", True),            # marker embedded in a plain string
    (MARKER, True, False),                        # bare boolean, no marker
    (MARKER, "some other value", False),          # truthy but no marker
    (MARKER, f"<b>{MARKER}</b>", False),          # marker only inside markup -> reflection
    ("", "anything", False),                      # no marker supplied
    (MARKER, None, False),                        # nothing returned
])
def test_detector_confirms_execution_table(marker, result, expected):
    assert _detector_confirms_execution(marker, result) is expected
