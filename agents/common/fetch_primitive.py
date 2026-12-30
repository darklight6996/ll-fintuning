"""
agents/common/fetch_primitive.py

Framework-level READ-ONLY CONTENT action wrapping core/tools/fetch_content_runner.py.

Same shape as http_primitive / browser_primitive / recon_primitive: the
ActionDefinition, its typed params, the command builder (invokes the engine with
the CURRENT interpreter so it runs under the venv), and the fact extractor that
reads the engine's JSON. Any agent lights it up with two lines:

    from agents.common.fetch_primitive import FETCH_CONTENT, build_fetch_content
    registry.register(FETCH_CONTENT, build_fetch_content)

and in that agent's fact_extractors.extract_facts():

    from agents.common.fetch_primitive import extract_fetch_content_facts
    if action_id == "fetch_content":
        return extract_fetch_content_facts(stdout, stderr)

This is a CONTENT action, NOT a detector. It makes no vulnerability claim: the
engine emits NO `vuln_signal`/`confirmed` field, and the ActionDefinition sets
satisfies_phase=False, so the evidence chain never promotes a finding or a phase
milestone from it (see base_agent._promote_evidence_if_warranted, which returns
early when satisfies_phase is False). Its purpose is the thing the model could not
do before: fetch a page and read a bounded, readable snippet of its body back --
or pull one named field (e.g. a CSRF token) -- so the model can TEST hypotheses
instead of burning its budget on browser_exec/raw_http workarounds that only ever
reported byte counts or marker-execution booleans.

Tier: read-only GET, state_change=none, risk_level=low, request_volume=low ->
classified Tier 0 (observational, auto) by CommandExecutor, same as http_probe /
browser_probe. It is in DYNAMIC_PROBE_ACTIONS (core/action_contract.py) so its
retry budget is scoped PER-ENDPOINT, not globally -- reading page A must not
exhaust the budget for reading page B.
"""

import json
import os
import sys
from typing import List, Optional

from pydantic import BaseModel, Field

from core.action_contract import ActionDefinition

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FETCH_CONTENT_SCRIPT = os.path.join(_REPO_ROOT, "core", "tools", "fetch_content_runner.py")


class FetchContentParams(BaseModel):
    model_config = {"extra": "forbid"}
    target: str = Field(..., description="URL to GET and read the response body of.")
    select: Optional[str] = Field(
        None,
        description="Optional named extraction. A compact selector: a tag, '#id', '.class', and/or "
                    "'[attr=value]', e.g. input[name=csrf] (a CSRF-token input), a.nav, #main. "
                    "Returns the first matching element.",
    )
    attr: Optional[str] = Field(
        None,
        description="With 'select': return this attribute's value instead of the element's inner text "
                    "(e.g. 'value' to read a hidden input's value, 'href' for a link).",
    )
    max_chars: Optional[int] = Field(
        None,
        description="Optional cap on the returned body snippet (default 8000; clamped to 20000 max).",
    )
    cookie: Optional[str] = Field(
        None,
        description="Optional raw Cookie header value for an authenticated fetch (e.g. 'session=...'). "
                    "A captured session is attached automatically; this overrides it.",
    )


FETCH_CONTENT = ActionDefinition(
    action_id="fetch_content",
    phase="recon",
    description=(
        "READ a page's actual content: performs a single GET and returns a BOUNDED, readable snippet "
        "of the response body (and its <title>), or -- with a selector -- one named value such as a "
        "CSRF token (select='input[name=csrf]', attr='value'). Use THIS when you need to SEE what a "
        "page says, extract a token/field, or verify something landed (e.g. a posted comment is now "
        "on the page). It makes NO vulnerability claim and confirms nothing -- it just shows you the "
        "content. Prefer it over browser_exec (which only tells you whether a payload MARKER executed) "
        "and over raw_http (which reports only byte counts) whenever you just need to read content."
    ),
    requires_active_testing=False,
    network_effect="read_only",
    state_change="none",
    risk_level="low",
    params_model=FetchContentParams,
    allowed_target_kinds=["url", "domain"],
    command_builder="build_fetch_content",
    request_volume="low",
    timeout_seconds=30,
    max_retries=2,
    # NOT a phase-completing detector: it exposes content and must never promote a
    # finding or satisfy a required phase on its own.
    satisfies_phase=False,
    # Coverage/utility posture: always offered, never gated behind a prior
    # suspicion (same as recon_scan / browser_probe).
    vuln_class=None,
    requires_suspicion=False,
)


def build_fetch_content(params: FetchContentParams) -> List[List[str]]:
    """Invoke the engine with the SAME interpreter running the agent (venv)."""
    argv = [sys.executable, FETCH_CONTENT_SCRIPT, "--target", params.target]
    if params.max_chars is not None:
        argv += ["--max-chars", str(params.max_chars)]
    if params.select:
        argv += ["--select", params.select]
    if params.attr:
        argv += ["--attr", params.attr]
    if params.cookie:
        argv += ["--cookie", params.cookie]
    return [argv]


def extract_fetch_content_facts(stdout: str, stderr: str) -> dict:
    """Parse the engine's single-line JSON 'content' object into parsed_facts.
    Returns {} if nothing parseable (which, with no vuln_signal, never promotes
    anything)."""
    for line in (stdout or "").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict) and "content" in obj:
                return obj
    return {}
