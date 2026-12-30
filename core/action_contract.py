"""
core/action_contract.py

Core architectural contract for structured actions, typed parameter validation,
and per-agent action registries.

Enforces:
1. Pure structured action representation (no shell strings emitted by AI).
2. Pydantic typed parameter validation with extra="forbid".
3. Framework-governed policy attributes (network_effect, state_change, risk_level).
4. Deterministic action identity hashing for per-target retry tracking.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Callable, Dict, List, Literal, Optional, Type
from pydantic import BaseModel, ConfigDict, Field


class ActionDefinition(BaseModel):
    """
    Formal definition of an approved, safety-governed action.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    action_id: str
    phase: str
    description: str
    requires_active_testing: bool = False
    network_effect: Literal["none", "read_only", "active"] = "none"
    state_change: Literal["none", "target_modify", "credential_access"] = "none"
    risk_level: Literal["low", "medium", "high"] = "low"
    params_model: Type[BaseModel]
    allowed_target_kinds: List[Literal["ip", "cidr", "domain", "url", "local"]] = Field(
        default_factory=lambda: ["local"]
    )
    command_builder: str  # Function name in command_builders.py or callable
    timeout_seconds: int = 60
    max_retries: int = 2
    satisfies_phase: bool = True
    # Request-volume hint for the stealth layer (core/stealth.py). "high" marks
    # loud scanners (sqlmap --crawl, full nuclei, ffuf wordlists) that send many
    # requests; on a real target under a stealth profile these are gated off in
    # favor of surgical actions. Default "low" = unaffected, so existing actions
    # and lab runs behave exactly as before.
    request_volume: Literal["low", "high"] = "low"
    # Suspicion gate (2026-11-16): the vuln class this action tests, and whether
    # the planner may offer it ONLY after a matching suspicion (an open or
    # confirmed Hypothesis) already exists. This enforces "form a suspicion
    # BEFORE firing the tool" deterministically -- an offensive/loud action is
    # withheld from the REGISTERED ACTIONS catalog until the evidence chain
    # warrants it, instead of being offered every turn for the model to fire
    # blindly (the list-walking failure mode). Recon/coverage actions leave both
    # at their defaults and are therefore always offered. See action_is_unlocked().
    vuln_class: Optional[str] = None
    requires_suspicion: bool = False


class AIActionProposal(BaseModel):
    """
    Contract for AI planner decisions.
    The AI proposes structured parameters, NEVER shell commands or raw argv.
    """
    # Full C1 extension: three evidence-chain decision verbs alongside the original
    # two. form_hypothesis/record_validation/record_finding let the AI build the
    # OBSERVATION -> HYPOTHESIS -> VALIDATION -> FINDING chain explicitly instead of
    # relying solely on BaseAgent's deterministic satisfies_phase promotion as the
    # only path to a Finding. Framework-side id verification (not this Pydantic model)
    # is what stops a fabricated obs_id/hyp_id from being accepted -- see
    # base_agent.run_autonomous() and AUDIT.md "Option A".
    decision: Literal[
        "propose_action", "propose_completion",
        "form_hypothesis", "record_validation", "record_finding",
        "update_app_model",
    ] = "propose_action"
    action_id: Optional[str] = None
    target: Optional[str] = None
    parameters: Dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    confidence: float = 1.0

    def compute_identity(self) -> str:
        """
        Compute a stable deterministic hash for retry budget and deduplication.
        Tracks (action_id, target, normalized_params).
        """
        raw_key = {
            "action_id": self.action_id or "",
            "target": str(self.target or "").strip().lower(),
            "params": sorted(self.parameters.items()) if self.parameters else [],
        }
        # MED-6 fix: json.dumps can raise TypeError for a parameter value that isn't
        # JSON-serializable (bytes, datetime, a set, a custom object, ...). Typed
        # Pydantic params make this unlikely in practice, but compute_identity() backs
        # the retry-budget gate (Gate 6) -- an uncaught exception here would crash the
        # whole action-identity computation (and the executor with it), which is a far
        # worse failure than a slightly less precise identity hash. repr() can encode
        # any Python object, so it's used as a fallback rather than letting this raise.
        try:
            encoded = json.dumps(raw_key, sort_keys=True).encode("utf-8")
        except TypeError:
            encoded = repr(raw_key).encode("utf-8", errors="backslashreplace")
        return hashlib.sha256(encoded).hexdigest()[:16]



# ---------------------------------------------------------------------------
# BUILD SPEC v1 workstream DC-1 (DC-A): per-endpoint retry scoping.
#
# Dynamic/universal probes are the engines an agent legitimately runs against
# MANY different endpoints/params across one run. Counting their retry budget
# GLOBALLY by action_id (the old Gate 0 / planner-exhaustion behaviour) meant
# that after a couple of uses on ANY endpoint the engine was permanently deleted
# from the catalog for the rest of a 50-step run -- it could no longer be tried
# against a brand-new endpoint. We scope their budget by (action_id,
# endpoint/param) instead: exhausting one on endpoint A must NOT remove it for
# endpoint B. Overall thrash is still bounded by the stall detector.
#
# One-shot recon SWEEPS (subdomain_enum, port_scan, recon_scan, dir_brute, ...)
# and every other action keep the GLOBAL per-action_id cap: re-running a
# whole-surface sweep is genuine waste, not "a different endpoint".
DYNAMIC_PROBE_ACTIONS = frozenset({
    "self_script", "http_probe", "raw_http", "browser_exec",
    "race_probe", "xxe_probe", "ssrf_probe", "endpoint_discovery",
    # fetch_content is read against MANY different endpoints in one run (read
    # page A, then page B, ...): its retry budget must be scoped per-endpoint so
    # reading one page can't exhaust it for the next.
    "fetch_content",
    # The typed per-PARAMETER confirmation probes. Each tests ONE endpoint+param
    # (xss_probe a reflected/stored sink, sqli_probe an injection point,
    # idor_probe an object reference), and an agent legitimately runs them against
    # MANY endpoints/params across a run -- exactly the DC-A case. They ship with
    # max_retries=1, so under the GLOBAL per-action_id cap the FIRST attempt on
    # any one param exhausted the engine for the ENTIRE run (observed live
    # 2026-12-30: one xss_probe on /post/comment globally blocked every later
    # xss_probe on the /search param -- the strongest lead of the run -- and the
    # model then re-proposed it 60x, each instantly rejected). Scoping them
    # per-(endpoint,param) gives each a fresh budget, so confirming one param
    # never removes the engine for the next.
    "xss_probe", "sqli_probe", "idor_probe",
})

# OB-2 (2026-12-30): with the DEDUPE-AWARE key (see call_fingerprint_key), a bucket
# now holds only BYTE-IDENTICAL repeats of one call, so this is the small allowance
# for re-issuing the EXACT same payload before it is declared dumb thrash -- lowered
# from 6 to 3 so an identical repeat trips fast. It is still floored at the action's
# own max_retries (so self_script keeps 4), and a genuinely new payload always gets
# its own fresh bucket. Broader runaway (many trivially-distinct payloads) is the
# stall detector's job (MAX_STEPS_WITHOUT_PROGRESS in base_agent) + max_steps.
PER_ENDPOINT_RETRY_CAP = 3

# Used by endpoint_scope_key (the DC-B saturation SIGNATURE -- "same endpoint from
# free text"), NOT by the DC-A retry budget (which uses call_fingerprint_key).
_SCOPE_PATH_RE = re.compile(r"/[a-z0-9][a-z0-9._\-/]*", re.IGNORECASE)
_SCOPE_PARAMEQ_RE = re.compile(r"([a-zA-Z][\w\-]*)\s*=")
_SCOPE_PARAM_NAME_KEYS = ("param", "parameter", "name", "field")


def is_dynamic_probe(action_id: Optional[str]) -> bool:
    """True for the universal/dynamic probes whose retry budget is scoped
    per DISTINCT call (action+payload fingerprint, OB-2) rather than globally by
    action_id (DC-A). A byte-identical repeat is budgeted; a new payload is not."""
    return bool(action_id) and action_id in DYNAMIC_PROBE_ACTIONS


def endpoint_scope_key(action_id: Optional[str], target: Any, parameters: Any) -> str:
    """
    ENDPOINT SIGNATURE: "the SAME endpoint/param" regardless of payload. Keyed on
    the endpoint PATHS and PARAMETER NAMES found in the target/params (NOT the
    payload values), so two references to the same endpoint share a key even when
    their free-text/body differs. Used by the DC-B saturation guard
    (base_agent._endpoint_sig) to detect tunnel vision on ONE endpoint.

    This is NOT the retry-budget key -- that is call_fingerprint_key (OB-2), which
    is payload-aware. Keep the two distinct: the saturation guard wants payload
    variants on one endpoint to COLLAPSE (tunnel vision), while the retry budget
    wants them SEPARATE (legitimate iteration).
    """
    parts: List[str] = [str(target or "")]
    for v in (parameters or {}).values():
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, (list, dict)):
            try:
                parts.append(json.dumps(v, default=str, sort_keys=True))
            except Exception:
                parts.append(repr(v))
    blob = " ".join(parts).lower()
    paths = sorted(set(_SCOPE_PATH_RE.findall(blob)))
    pnames = set(m.lower() for m in _SCOPE_PARAMEQ_RE.findall(blob))
    for k in _SCOPE_PARAM_NAME_KEYS:
        val = (parameters or {}).get(k)
        if isinstance(val, str) and val.strip():
            pnames.add(val.strip().lower())
    return "|".join([
        str(action_id or ""),
        ",".join(paths),
        ",".join(sorted(pnames)),
    ])


def call_fingerprint_key(action_id: Optional[str], target: Any, parameters: Any) -> str:
    """
    OB-2 (2026-12-30) -- DEDUPE-AWARE retry-budget identity: "the SAME engine
    issuing the SAME call". The key is action_id + a fingerprint of the NORMALIZED
    (target + parameters), i.e. of the actual PAYLOAD. Consequences for the Gate-0
    budget (command_executor):

      * a BYTE-IDENTICAL repeat -> same key -> shares one small budget bucket, so
        a model re-issuing a call that already failed the same way trips the cap
        fast (this preserves exactly what DC-A/PR #6 was built for: kill dumb
        thrashing of a dead action); while
      * a genuinely DIFFERENT payload/value against the same endpoint+param -> a
        DIFFERENT key -> its OWN fresh budget, so legitimate single-param
        iteration (e.g. fuzzing AngularJS sandbox-escape variant N against
        ?search=) is NOT starved. The earlier design budgeted by endpoint+param
        NAME, collapsing every payload variant on one param into a single bucket
        and rejecting the 7th distinct payload (observed live 2026-12-30: 40
        fetch_content rejections on one ?search= param).

    Different endpoint likewise yields a different key (the endpoint is part of the
    fingerprinted target/params). Returns a compact JSON-safe hashable string for
    storage in execution-history entries and direct Gate-0 comparison.

    Deliberate tradeoff (per operator decision, OB-2): cosmetic, non-identical
    differences (whitespace, a trivially bumped value) do mint a fresh bucket. That
    is acceptable -- those are still DISTINCT requests, bounded by max_steps -- and
    it is the price of not starving real iteration. Only byte-identical thrash is
    budgeted here; broader runaway is the stall detector's job.
    """
    norm: Dict[str, Any] = {}
    for k, v in (parameters or {}).items():
        if isinstance(v, (dict, list)):
            try:
                v = json.dumps(v, default=str, sort_keys=True)
            except Exception:
                v = repr(v)
        elif not isinstance(v, str):
            v = str(v)
        norm[str(k)] = v
    # sort_keys makes param ORDER irrelevant (not a payload difference) while the
    # VALUES -- the payload bytes -- are kept exact so distinct payloads differ.
    blob = json.dumps({"t": str(target or ""), "p": norm}, sort_keys=True, default=str)
    digest = hashlib.sha1(blob.encode("utf-8", "replace")).hexdigest()[:16]
    return f"{action_id or ''}|{digest}"


def action_is_unlocked(defn, open_vuln_classes, any_suspicion_exists: bool) -> bool:
    """
    Suspicion gate. Decide whether an action may be OFFERED to the planner given
    the current evidence chain.

    SUSPICION-BEFORE-FIRING is preserved: an offensive/gated action is still
    withheld until the model has formed at least one open hypothesis. What
    changed (BUILD SPEC v1 workstream B, Part 3) is that the vuln_class STRING
    match is no longer a HARD LOCK -- it is a soft prioritization hint handled by
    the planner's ranking, not an access control. The SVG-lab failure showed a
    mis-inferred class locking the model out of the correct specialist engine and
    forcing a buggy self_script; this removes that failure mode. Which engine
    actually RUNS is governed by the risk-tiered approval + blast-radius gate in
    command_executor.py (Parts 1-2), not by the class label, so loosening the
    OFFER is safe.

    - requires_suspicion=False  -> ALWAYS unlocked (recon/coverage).
    - requires_suspicion=True   -> unlocked once ANY open/confirmed hypothesis
      exists (named class OR vuln_class=None). The class no longer has to match.

    `open_vuln_classes` is retained in the signature (still passed by callers and
    used elsewhere for ranking) but no longer gates the unlock. This is a pure
    function so the planner and the tests share one definition.
    """
    if not getattr(defn, "requires_suspicion", False):
        return True
    # Soft prioritization, not a hard lock: a formed suspicion of ANY class is
    # sufficient basis to OFFER the engine; the approval gate decides execution.
    return bool(any_suspicion_exists)


class ActionRegistry:
    """
    Per-agent registry holding all authorized actions, their schemas,
    and command builders.
    """

    def __init__(self, agent_name: str = "generic"):
        self.agent_name = agent_name
        self.actions: Dict[str, ActionDefinition] = {}
        self.builders: Dict[str, Callable[[BaseModel], List[List[str]]]] = {}

    def register(
        self,
        definition: ActionDefinition,
        builder: Optional[Callable[[BaseModel], List[List[str]]]] = None,
    ) -> None:
        """Register an action definition and optional builder function."""
        self.actions[definition.action_id] = definition
        if builder:
            self.builders[definition.command_builder] = builder

    def register_builder(
        self,
        name: str,
        builder: Callable[[BaseModel], List[List[str]]],
    ) -> None:
        """Explicitly register a command builder by name."""
        self.builders[name] = builder

    def get(self, action_id: str) -> Optional[ActionDefinition]:
        return self.actions.get(action_id)

    def list_actions(self) -> List[ActionDefinition]:
        return list(self.actions.values())

    def get_builder(self, builder_name: str) -> Optional[Callable[[BaseModel], List[List[str]]]]:
        return self.builders.get(builder_name)

    def validate_proposal(self, proposal: AIActionProposal) -> tuple[bool, Optional[BaseModel], Optional[str]]:
        """
        Validate that proposal targets a registered action and parameters match
        its typed Pydantic model (with extra='forbid').
        """
        if not proposal.action_id:
            return False, None, "No action_id specified in proposal."

        defn = self.get(proposal.action_id)
        if not defn:
            return False, None, f"Action '{proposal.action_id}' is not registered for agent '{self.agent_name}'."

        # BUG FIX (found via live GPU smoke test, Qwen2.5-7B-Instruct + qwen-qlora,
        # pentest agent, 2026-11-14): AIPlanner._parse_proposal() already resolves a
        # safe top-level proposal.target (falling back to scope.target when the
        # model's JSON omits it) -- but that fallback never reached the NESTED
        # proposal.parameters dict that params_model actually validates against. A
        # weak local model that supplies action_id and some params but forgets to
        # repeat "target" inside "parameters" (observed on 10/10 steps of one run --
        # host_discovery, service_scan, vuln_scan, web_enum, smb_enum all rejected on
        # the exact same missing-field error) burned its entire retry budget on a
        # value the framework had already safely resolved, never reaching Gate 2's
        # real scope check at all.
        #
        # This fills proposal.parameters["target"] from the already-resolved
        # proposal.target ONLY when: the action's params_model actually declares a
        # "target" field, AND the model didn't already supply one itself (never
        # overrides an explicit value), AND a fallback value exists. The injected
        # value is proposal.target -- the SAME value Gate 2 (out-of-scope rejection)
        # independently re-checks against scope.is_asset_in_scope() right after this
        # -- so this does not bypass or weaken scope enforcement; it just stops an
        # omittable, already-known value from failing Gate 1 before Gate 2 gets a
        # chance to do the real authorization check.
        params = dict(proposal.parameters or {})
        if "target" in defn.params_model.model_fields and not params.get("target"):
            fallback_target = getattr(proposal, "target", None)
            if fallback_target:
                params["target"] = fallback_target

        try:
            typed_params = defn.params_model(**params)
            return True, typed_params, None
        except Exception as exc:
            return False, None, f"Parameter validation failed for '{proposal.action_id}': {exc}"

    def to_prompt_schema(self) -> List[Dict[str, Any]]:
        """
        Export registered actions as schema documentation for the AI planner prompt.
        """
        catalog = []
        for defn in self.actions.values():
            schema = {}
            required_params: List[str] = []
            try:
                full_schema = defn.params_model.model_json_schema()
                schema = full_schema.get("properties", {})
                required_params = full_schema.get("required", [])
            except Exception:
                pass
            catalog.append({
                "action_id": defn.action_id,
                "phase": defn.phase,
                "description": defn.description,
                "risk_level": defn.risk_level,
                "network_effect": defn.network_effect,
                "state_change": defn.state_change,
                "requires_active_testing": defn.requires_active_testing,
                "request_volume": defn.request_volume,
                "vuln_class": defn.vuln_class,
                "requires_suspicion": defn.requires_suspicion,
                "allowed_target_kinds": defn.allowed_target_kinds,
                "parameters_schema": schema,
                "required_params": required_params,
            })
        return catalog

