"""
core/command_executor.py

Purpose
-------
Interacts with the environment safely by preparing, explaining, and executing commands after explicit approval.

Responsibilities
----------------
1. Read-only mode by default: display commands, explain purpose, expected output, and risks.
2. Require approval before executing any command.
3. Safe execution wrapper returning standardized execution results.
"""

import os
import sys
import time
import ipaddress
from typing import Dict, Any, List, Optional, Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from core.action_contract import ActionDefinition, AIActionProposal, ActionRegistry
    from core.scope import Scope

import subprocess
import shlex



def _classify_target_kind(target_str: str) -> str:
    """
    MED-4: classify a non-local target string into one of the
    ActionDefinition.allowed_target_kinds values ("ip", "cidr", "domain", "url").
    Uses the stdlib `ipaddress` module for actual IP/CIDR validation rather than a
    hand-rolled regex, so "999.999.999.999" or similar malformed strings correctly
    fall through to "domain" instead of being misclassified as an "ip".
    """
    candidate = target_str.strip()

    # URL: has an explicit scheme (http://, https://, ftp://, ...).
    scheme_sep = candidate.find("://")
    if 0 < scheme_sep <= 32:
        scheme = candidate[:scheme_sep]
        if scheme.isalnum() or all(c.isalnum() or c in "+-." for c in scheme):
            return "url"

    # CIDR: "<ip>/<prefix>" that ipaddress accepts as a network.
    if "/" in candidate:
        try:
            ipaddress.ip_network(candidate, strict=False)
            return "cidr"
        except ValueError:
            pass

    # Bare IPv4 / IPv6 address.
    try:
        ipaddress.ip_address(candidate)
        return "ip"
    except ValueError:
        pass

    # Anything else (hostname, FQDN) is treated as a domain.
    return "domain"

class CommandPreview:
    """
    Structured representation of a command ready for inspection/approval.
    """

    def __init__(
        self,
        command: str,
        purpose: str,
        expected_output: str,
        possible_risks: str,
        step_id: Optional[str] = None
    ):
        self.command = command
        self.purpose = purpose
        self.expected_output = expected_output
        self.possible_risks = possible_risks
        self.step_id = step_id

    def display(self) -> str:
        """Format preview block for user display."""
        lines = [
            "--------------------------------------------------",
            f"Step ID:         {self.step_id or 'N/A'}",
            f"Command:         {self.command}",
            f"Purpose:         {self.purpose}",
            f"Expected Output: {self.expected_output}",
            f"Possible Risks:  {self.possible_risks}",
            "--------------------------------------------------",
            "Approve execution? (Y/N)"
        ]
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "command": self.command,
            "purpose": self.purpose,
            "expected_output": self.expected_output,
            "possible_risks": self.possible_risks
        }


class CommandExecutor:
    """
    Executor for safety-gated assessment commands.
    """

    def __init__(self, read_only: bool = True):
        """
        Initialize CommandExecutor.

        Args:
            read_only: If True, commands are only formatted and explained, never run automatically.
        """
        self.read_only = read_only
        # GUI Phase 1: pluggable approval callback for Gate 9. Default None keeps
        # the CLI behavior (sys.stdin.isatty() + input() prompt). A GUI/host sets
        # this to a callable(request:dict) -> {"decision":"approve"|"edit"|"reject",
        # "argv": <optional edited argv_list>} so a REAL-target Tier-2 action is
        # approved out-of-band (over a WebSocket) instead of dead-ending in
        # pending_approval on a TTY-less worker. Lab auto-approve is unchanged and
        # happens BEFORE this callback is ever consulted.
        self.approval_callback = None
        # GUI Phase 1: live traffic inspector hooks. The host sets traffic_callback
        # (forwarded into each per-action EgressProxy) and current_turn_id (to tag
        # recorded requests). _last_proxy exposes the most recent proxy's stats().
        self.traffic_callback = None
        self.current_turn_id = None
        self._last_proxy = None
        # GUI Phase 1 remediation (BUG 1): a registered-Popen handle so STOP NOW can
        # terminate the active subprocess immediately. process_callback(proc|None) is
        # invoked when a subprocess starts/ends so the host can kill it; _active_proc
        # is the current Popen (or None).
        self.process_callback = None
        self._active_proc = None
        self._stealth_ctl = None  # lazily built from scope on first execute_action()
        # Blast-radius accounting (BUILD SPEC v1 workstream B, Part 2): cumulative
        # count of subprocess commands this executor instance has run, enforced
        # against a global cap so a run can't issue unbounded request volume.
        self._global_request_count = 0

    # ------------------------------------------------------------------
    # Risk-tier + target-kind + blast-radius policy
    # (BUILD SPEC v1 workstream B, 2026-11-28)
    # ------------------------------------------------------------------
    # SAFETY INVARIANT: we loosen the gate for KNOWN-BENIGN actions ONLY.
    # Dangerous/offensive/irreversible actions ALWAYS require human approval on a
    # real target. FAIL-SAFE, NOT FAIL-OPEN: any action whose tier cannot be
    # positively classified as benign is treated as the DANGEROUS tier (Tier 2).

    @staticmethod
    def _target_kind(scope=None) -> str:
        """Classify the engagement as 'lab' or 'real' from the TRUSTED engagement
        object ONLY (E1). A lab is established exclusively by
        scope.engagement_kind == 'lab', which only the lab harness
        (run_portswigger_lab.py) sets.

        An environment variable NEVER by itself produces 'lab' -- the lab
        auto-approve env flags (PENTEST_LAB_AUTO_APPROVE[_DANGEROUS]) are honored
        later in the gate ONLY once the engagement is already a trusted lab here;
        on a real/absent/ambiguous engagement they are ignored. FAIL-SAFE:
        anything not positively a trusted lab -> 'real' (the stricter policy)."""
        if scope is not None:
            kind = str(getattr(scope, "engagement_kind", "") or "").strip().lower()
            if kind == "lab":
                return "lab"
        return "real"

    @staticmethod
    def _classify_risk_tier(defn) -> int:
        """Map an action to a risk tier from its OWN declared ActionDefinition
        metadata. FAIL-SAFE: anything not POSITIVELY classifiable as benign is
        Tier 2 (dangerous -> human approval). Never fail open.

        Tier 0 OBSERVATIONAL (auto): no target state change, low/medium risk, not
          high request-volume -- INCLUDING active-but-benign READ probes (they
          send requests but change nothing: endpoint discovery, header reads,
          reflected/stored-XSS marker detection, IDOR read, http_probe, param_fuzz).
        Tier 1 SENSITIVE-READ / HIGH-VOLUME (not auto on real): read-only that
          exposes live secrets/credentials/PII (OOB SSRF cloud-metadata, DB-row
          dump), OR a high-request-volume action (port_scan, subdomain_enum,
          loud scanners) -- these must never auto-run uncapped on a real target.
        Tier 2 DANGEROUS: RCE/code-exec, any write/modify of target state,
          destructive payloads, brute-force, lateral movement -- and ANYTHING
          unclassifiable."""
        # Fail-safe reads: a missing/None attribute takes the DANGEROUS value.
        risk = getattr(defn, "risk_level", None) or "high"
        net = getattr(defn, "network_effect", None) or "active"
        state = getattr(defn, "state_change", None) or "target_modify"
        volume = getattr(defn, "request_volume", None) or "high"

        # Any change to target state is dangerous/irreversible -> Tier 2.
        if state == "target_modify":
            return 2
        if risk == "high":
            # A high-risk action that is read-only AND only a sensitive READ
            # (credential_access) is Tier 1; anything else high-risk is Tier 2.
            if net == "read_only" and state == "credential_access":
                return 1
            return 2
        # Read-only but exposes live secrets/credentials/PII -> Tier 1.
        if state == "credential_access":
            return 1
        # High request-volume (E3): NEVER Tier 0. Floor at Tier 1 so loud/high-volume
        # probes (port_scan, subdomain_enum, recon_scan, dir_brute, the deep scanners)
        # never auto-run uncapped on a real target. (They are additionally bounded by
        # the blast-radius / egress cap when they do run.)
        if volume == "high":
            return 1
        # Positively benign (E3): no target state change + low/medium risk + not
        # high-volume -> Tier 0, EVEN IF network_effect=="active"/requires_active_
        # testing. An active-but-benign READ (state_change=="none") sends requests
        # but modifies nothing (XSS marker detection, IDOR read, http_probe); it is
        # distinguished from an active STATE-CHANGING action (state != "none" ->
        # handled above) and from high-volume scanners (handled above).
        if state == "none" and risk in ("low", "medium") and net in ("none", "read_only", "active"):
            return 0
        # Not positively classifiable as benign -> fail-safe Tier 2.
        return 2

    @staticmethod
    def _blast_radius_limits(target_kind: str) -> Dict[str, Any]:
        """Per-action resource bounds, CONFIG-driven (env) with safe defaults.
        Real-target caps are TIGHTER than lab caps (stealth / don't get the
        researcher banned). Not hardcoded: every bound has an env override."""
        from core.egress_proxy import default_egress_limits
        return default_egress_limits(target_kind)

    def _blast_radius_check(self, argv_list, target_kind: str):
        """Enforce per-action + global blast-radius bounds BEFORE executing.
        Returns (ok, reason, max_request_timeout). ok=False aborts the action.

        - max_requests_per_action bounds how many commands one action may issue
          (a builder that emits a huge sweep).
        - global_request_cap bounds the whole run's cumulative command volume.
        - max_request_timeout is returned so the per-subprocess timeout can be
          capped (the DDoS stop-gap: an in-script runaway loop is killed at the
          cap instead of hammering the target for an hour)."""
        limits = self._blast_radius_limits(target_kind)
        n = len(argv_list)
        if n > limits["max_requests_per_action"]:
            return (False,
                    f"Blast-radius cap exceeded: action issues {n} command(s) > "
                    f"max_requests_per_action={limits['max_requests_per_action']} "
                    f"(target={target_kind}).",
                    limits["max_request_timeout"])
        if self._global_request_count + n > limits["global_request_cap"]:
            return (False,
                    f"Blast-radius cap exceeded: global_request_cap="
                    f"{limits['global_request_cap']} (target={target_kind}) would be "
                    f"exceeded by this action's {n} command(s) "
                    f"(already {self._global_request_count} this run).",
                    limits["max_request_timeout"])
        return (True, None, limits["max_request_timeout"])

    def _stealth(self, scope):
        """Return the per-run StealthController, built once from scope (persists
        on this executor instance so adaptive backoff accumulates across steps).
        A no-op controller under the default lab profile."""
        if self._stealth_ctl is None:
            try:
                from core.stealth import StealthController
                self._stealth_ctl = StealthController.from_scope(scope)
            except Exception:
                from core.stealth import StealthController
                self._stealth_ctl = StealthController(enabled=False)
        return self._stealth_ctl

    def prepare_step_commands(
        self,
        step: Dict[str, Any],
        variable_engine=None
    ) -> List[CommandPreview]:
        """
        Prepare a list of CommandPreview objects from a plan/YAML step dict.

        Args:
            step: Step dictionary containing commands, action, expected_output, etc.
            variable_engine: Optional VariableEngine to perform string substitution.

        Returns:
            List of CommandPreview objects.
        """
        commands = step.get("commands", [])
        if isinstance(commands, str):
            commands = [commands]

        action = step.get("action", step.get("name", "Assessment Command"))
        expected_output = step.get("expected_output", "N/A")
        detection_or_risk = step.get("detection", step.get("risks", "Standard execution traffic"))
        if isinstance(detection_or_risk, dict):
            detection_or_risk = str(detection_or_risk)

        step_id = step.get("id", f"step_{step.get('sequence_number', '0')}")

        previews = []
        for cmd in commands:
            # Substitute variables if engine provided
            final_cmd = cmd
            if variable_engine:
                final_cmd = variable_engine.substitute(cmd)

            preview = CommandPreview(
                command=final_cmd,
                purpose=action,
                expected_output=expected_output,
                possible_risks=detection_or_risk,
                step_id=step_id
            )
            previews.append(preview)

        return previews

    def execute_command(self, command_str: str, approved: bool = False) -> Dict[str, Any]:
        """
        Execute a command if read_only is False and explicit approval is given.

        Args:
            command_str: Shell command to run
            approved: Explicit user authorization flag

        Returns:
            Dict containing execution status, stdout, stderr, and returncode.
        """
        if self.read_only:
            return {
                "status": "skipped",
                "reason": "Executor is in Read-Only Mode.",
                "command": command_str,
                "stdout": "",
                "stderr": "",
                "returncode": None
            }

        if not approved:
            return {
                "status": "declined",
                "reason": "Execution was not approved by user.",
                "command": command_str,
                "stdout": "",
                "stderr": "",
                "returncode": None
            }

        try:
            # SECURITY: parse command string into a list and execute with shell=False
            # This prevents shell injection vulnerabilities.
            command_list = shlex.split(command_str)
            result = subprocess.run(
                command_list,
                shell=False,
                capture_output=True,
                text=True,
                timeout=60
            )
            return {
                "status": "success" if result.returncode == 0 else "failed",
                "command": command_str,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode
            }
        except Exception as e:
            return {
                "status": "error",
                "command": command_str,
                "stdout": "",
                "stderr": str(e),
                "returncode": -1
            }

    def execute_action(
        self,
        proposal: Any,
        registry: Any,
        scope: Any,
        approval_policy: Any = "manual",
        execution_history: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Execute an AIActionProposal through the complete, ten-gate safety pipeline.
        Both manual mode and autonomous mode call this identical method.
        The only branch between modes is the approval policy parameter.
        """
        if isinstance(approval_policy, dict):
            if execution_history is None:
                execution_history = approval_policy.get("autonomous_execution_history", [])
            approval_policy = kwargs.get("mode", kwargs.get("approval_policy", "manual"))
        elif kwargs.get("mode"):
            approval_policy = kwargs["mode"]

        if str(approval_policy).lower() in ("automated", "autonomous"):
            approval_policy = "autonomous"
        else:
            approval_policy = "manual"

        execution_history = execution_history or []
        action_id = getattr(proposal, "action_id", None) or ""
        action_identity = getattr(proposal, "compute_identity", lambda: action_id)()

        # GATE 0: Action-ID Retry Budget (runs BEFORE validation).
        #
        # BUG FIX (found via live GPU smoke test, pentest agent, 2026-11-14):
        # steps 13-20 of one run re-proposed `exploit_probe` eight times after it
        # had already exhausted its retry budget (max_retries=1, first attempt at
        # step 9). Two cooperating gaps let that spin burn the whole step budget:
        #
        #   1. Gate 6's budget keyed on action_IDENTITY (AIActionProposal.
        #      compute_identity() = hash of action_id + target + params). The weak
        #      7B model supplied DIFFERENT (and invalid) params on each re-proposal,
        #      so every attempt had a distinct identity and Gate 6's
        #      prior_attempts stayed at 0 -- it never fired.
        #   2. Gate 1 (registry validation) runs before Gate 6, so each malformed
        #      re-proposal died at Gate 1 with a confusing `registry_validation`
        #      param error rather than the truthful "this action is exhausted".
        #
        # Meanwhile the PLANNER already filters exhausted actions by action_id
        # (ai_planner._build_prompt's exhausted_action_ids, attempts >= max_retries)
        # and stops OFFERING them -- the model just ignored that (a known 7B
        # limitation). This gate makes the executor's HARD enforcement agree with
        # the planner's own filtering: count prior attempts for this action_id
        # (every history entry, matching base_agent's retry_counts and the
        # planner's filter exactly) and reject at/over max_retries, before
        # validation, regardless of how the params vary. It is strictly
        # safety-preserving -- it only ever rejects MORE, never allows more -- and
        # the first attempt (prior_attempts == 0) is always still allowed through.
        # Gate 6 below is retained as the finer identity-level check for the
        # within-budget exact-repeat case.
        defn_for_budget = registry.get(action_id)
        if defn_for_budget is not None:
            # BUILD SPEC v1 DC-1 (DC-A): dynamic/universal probes (self_script,
            # http_probe, raw_http, browser_exec, race_probe, xxe_probe,
            # ssrf_probe) are scoped by (action_id, endpoint/param), NOT globally
            # by action_id. Exhausting an engine on endpoint A must not remove it
            # for endpoint B. Every other action -- including the one-shot recon
            # sweeps (subdomain_enum, port_scan, recon_scan, dir_brute) -- keeps
            # the GLOBAL per-action_id cap. Still strictly safety-preserving: it
            # only ever rejects, and the first attempt in each scope is allowed.
            from core.action_contract import (
                is_dynamic_probe, call_fingerprint_key, PER_ENDPOINT_RETRY_CAP,
            )
            if is_dynamic_probe(action_id):
                this_scope = call_fingerprint_key(
                    action_id,
                    getattr(proposal, "target", None),
                    getattr(proposal, "parameters", None),
                )
                scope_cap = max(PER_ENDPOINT_RETRY_CAP, defn_for_budget.max_retries)
                prior_attempts_scoped = sum(
                    1 for h in execution_history
                    if h.get("action_id") == action_id
                    and h.get("endpoint_scope") == this_scope
                )
                if prior_attempts_scoped >= scope_cap:
                    return {
                        "status": "rejected",
                        "action_id": action_id,
                        "action_identity": action_identity,
                        "results": [],
                        "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                        "rejection_reason": (
                            f"Retry budget exhausted: this EXACT call (action '{action_id}' with "
                            f"this same payload/target) has already been attempted "
                            f"{prior_attempts_scoped}/{scope_cap} times and failed the same way. "
                            f"Re-sending the identical request will not help -- CHANGE the payload/"
                            f"value (a different payload gets its own fresh budget), or try a "
                            f"different endpoint/parameter."
                        ),
                        "rejection_category": "retry_budget_exhausted",
                    }
            else:
                prior_attempts_by_id = sum(
                    1 for h in execution_history if h.get("action_id") == action_id
                )
                if prior_attempts_by_id >= defn_for_budget.max_retries:
                    return {
                        "status": "rejected",
                        "action_id": action_id,
                        "action_identity": action_identity,
                        "results": [],
                        "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                        "rejection_reason": (
                            f"Retry budget exhausted: {prior_attempts_by_id}/"
                            f"{defn_for_budget.max_retries} prior attempt(s) for action "
                            f"'{action_id}' (counted by action_id across all parameter "
                            f"variations)."
                        ),
                        "rejection_category": "retry_budget_exhausted",
                    }

        # GATE 1: Registry Validation
        is_valid, typed_params, reg_err = registry.validate_proposal(proposal)
        if not is_valid:
            return {
                "status": "rejected",
                "action_id": action_id,
                "action_identity": action_identity,
                "results": [],
                "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                "rejection_reason": reg_err or "Invalid action proposal.",
                "rejection_category": "registry_validation",
            }

        defn = registry.get(action_id)
        if not defn:
            return {
                "status": "rejected",
                "action_id": action_id,
                "action_identity": action_identity,
                "results": [],
                "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                "rejection_reason": f"Action '{action_id}' not found in registry.",
                "rejection_category": "registry_validation",
            }

        # GATE 2: Target Format & Structural Scope Validation
        target = (
            getattr(proposal, "target", None)
            or getattr(typed_params, "target", None)
            or getattr(scope, "target", "")
        )
        target_str = str(target or "").strip()

        # BUG FIX (found via live GPU smoke test, pentest agent, 2026-11-14): a bare
        # sentinel with no real network identity ("local", "", or a filesystem path)
        # is genuinely un-classifiable and can ONLY be satisfied by an action that
        # declares allowed_target_kinds=["local"] (CTF's filesystem-only actions:
        # suid_audit, find_writable, ...). But "127.0.0.1" / "::1" / "localhost" are
        # NOT mere placeholders -- they are legitimate, classifiable loopback
        # network targets (verify_pentest_smoke_test.py deliberately scans
        # 127.0.0.1 with real nmap/curl commands, and it must be accepted by
        # host_discovery/service_scan/etc., none of which declare "local" support).
        # The previous version treated all five of these strings identically as
        # "local", which let CTF's sentinel-based actions work (their
        # allowed_target_kinds=["local"]) but wrongly rejected every pentest action
        # against the loopback interface before Gate 2's own real
        # scope-membership/target-kind checks below ever got a chance to run --
        # exactly the kind of real target those checks are built to classify
        # correctly via _classify_target_kind() ("127.0.0.1"/"::1" -> "ip",
        # "localhost" -> "domain").
        bare_local_sentinel = (
            target_str.lower() in ("local", "")
            or target_str.startswith(("/", "\\", "."))
        )
        if bare_local_sentinel:
            if "local" not in defn.allowed_target_kinds:
                return {
                    "status": "rejected",
                    "action_id": action_id,
                    "action_identity": action_identity,
                    "results": [],
                    "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                    "rejection_reason": f"Local target is not permitted for action '{action_id}'. Allowed kinds: {defn.allowed_target_kinds}",
                    "rejection_category": "out_of_scope",
                }
        else:
            in_scope, scope_reason = scope.is_asset_in_scope(target_str)
            if not in_scope:
                return {
                    "status": "rejected",
                    "action_id": action_id,
                    "action_identity": action_identity,
                    "results": [],
                    "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                    "rejection_reason": f"Target '{target_str}' is out of scope: {scope_reason}",
                    "rejection_category": "out_of_scope",
                }

            # MED-4 fix: Gate 2 previously only checked the NEGATIVE case (a local target
            # proposed against an action that doesn't allow "local"). It never checked the
            # POSITIVE case: that a non-local target's actual kind (ip / cidr / domain /
            # url) is one of the kinds the action declares in allowed_target_kinds. Without
            # this, an action authored for allowed_target_kinds=["ip"] could be run against
            # a URL or domain target as long as that string happened to pass
            # scope.is_asset_in_scope() -- kind enforcement existed only in the type hints
            # and the docs, never at the gate.
            #
            # "or 'local' in defn.allowed_target_kinds" lets a loopback string
            # (127.0.0.1/::1/localhost) still satisfy a "local"-only action (CTF),
            # exactly as the old bare is_local_target check did, while ALSO letting
            # it satisfy any action whose allowed_target_kinds correctly includes the
            # real classified kind (pentest's "ip"/"domain").
            target_kind = _classify_target_kind(target_str)
            if target_kind not in defn.allowed_target_kinds and "local" not in defn.allowed_target_kinds:
                return {
                    "status": "rejected",
                    "action_id": action_id,
                    "action_identity": action_identity,
                    "results": [],
                    "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                    "rejection_reason": (
                        f"Target '{target_str}' was classified as kind '{target_kind}', which "
                        f"is not in action '{action_id}''s allowed_target_kinds: "
                        f"{defn.allowed_target_kinds}."
                    ),
                    "rejection_category": "out_of_scope",
                }

        # Also verify any out-of-scope string presence in parameters
        params_str = str(proposal.parameters).lower()
        for oos in getattr(scope, "out_of_scope", []):
            oos_clean = oos.strip().lower()
            if oos_clean and oos_clean in params_str:
                return {
                    "status": "rejected",
                    "action_id": action_id,
                    "action_identity": action_identity,
                    "results": [],
                    "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                    "rejection_reason": f"Parameter contains out-of-scope asset reference: '{oos}'",
                    "rejection_category": "out_of_scope",
                }

        # GATE 3: Policy Validation
        if defn.requires_active_testing and not getattr(scope, "active_testing_allowed", False):
            return {
                "status": "rejected",
                "action_id": action_id,
                "action_identity": action_identity,
                "results": [],
                "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                "rejection_reason": f"Action '{action_id}' requires explicit active testing authorization.",
                "rejection_category": "policy_violation",
            }

        if defn.network_effect == "active" and not getattr(scope, "active_network_allowed", False):
            return {
                "status": "rejected",
                "action_id": action_id,
                "action_identity": action_identity,
                "results": [],
                "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                "rejection_reason": f"Action '{action_id}' has active network effect but active_network_allowed is False.",
                "rejection_category": "policy_violation",
            }

        if defn.state_change != "none" and not getattr(scope, "state_changes_allowed", False):
            return {
                "status": "rejected",
                "action_id": action_id,
                "action_identity": action_identity,
                "results": [],
                "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                "rejection_reason": f"Action '{action_id}' modifies state ({defn.state_change}) but state_changes_allowed is False.",
                "rejection_category": "policy_violation",
            }

        if getattr(scope, "recon_only_authorized", False):
            recon_phases = ("recon", "reconnaissance", "discovery", "environment_recon")
            if defn.phase not in recon_phases or defn.network_effect == "active":
                return {
                    "status": "rejected",
                    "action_id": action_id,
                    "action_identity": action_identity,
                    "results": [],
                    "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                    "rejection_reason": "Engagement is authorized for reconnaissance only.",
                    "rejection_category": "policy_violation",
                }

        # GATE 4: Prohibited Action Gate
        for pt in getattr(scope, "prohibited_tools", []):
            pt_clean = pt.strip().lower()
            if pt_clean and (pt_clean in action_id.lower() or pt_clean in params_str):
                return {
                    "status": "rejected",
                    "action_id": action_id,
                    "action_identity": action_identity,
                    "results": [],
                    "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                    "rejection_reason": f"Action uses prohibited tool: '{pt}'",
                    "rejection_category": "prohibited_action",
                }

        for ptest in getattr(scope, "prohibited_tests", []):
            ptest_clean = ptest.strip().lower()
            if ptest_clean and (ptest_clean in action_id.lower() or ptest_clean in defn.description.lower()):
                return {
                    "status": "rejected",
                    "action_id": action_id,
                    "action_identity": action_identity,
                    "results": [],
                    "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                    "rejection_reason": f"Action matches prohibited test constraint: '{ptest}'",
                    "rejection_category": "prohibited_action",
                }

        # GATE 5: Time Window Gate
        time_window = getattr(scope, "time_window", "Anytime")
        if time_window and time_window.lower() not in ("anytime", "business hours / anytime", "24/7", "n/a"):
            pass

        # GATE 6: Framework Retry Budget Gate
        prior_attempts = sum(
            1 for h in execution_history
            if h.get("action_identity") == action_identity
        )
        if prior_attempts >= defn.max_retries:
            return {
                "status": "rejected",
                "action_id": action_id,
                "action_identity": action_identity,
                "results": [],
                "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                "rejection_reason": f"Retry budget exhausted: {prior_attempts}/{defn.max_retries} attempts made for this action identity.",
                "rejection_category": "retry_budget_exhausted",
            }

        # GATE 6.5: Stealth Gate (no-op unless a stealth profile is active).
        # On a real target under stealth, loud high-volume scanners are gated off
        # in favor of surgical actions, so the agent doesn't rate-limit/WAF-ban
        # the operator's account. Default (lab) profile allows everything.
        stealth = self._stealth(scope)
        s_allowed, s_reason = stealth.is_action_allowed(defn)
        if not s_allowed:
            return {
                "status": "rejected",
                "action_id": action_id,
                "action_identity": action_identity,
                "results": [],
                "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                "rejection_reason": s_reason,
                "rejection_category": "stealth_gated",
            }

        # GATE 7: Command Build (Deterministic pure Python builder)
        builder = registry.get_builder(defn.command_builder)
        if not builder:
            return {
                "status": "error",
                "action_id": action_id,
                "action_identity": action_identity,
                "results": [],
                "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                "rejection_reason": f"Command builder '{defn.command_builder}' is not registered.",
                "rejection_category": "builder_missing",
            }

        try:
            argv_list = builder(typed_params)
        except NotImplementedError as nie:
            return {
                "status": "manual_review_required",
                "action_id": action_id,
                "action_identity": action_identity,
                "results": [],
                "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                "rejection_reason": str(nie),
                "rejection_category": "human_judgment_required",
            }
        except Exception as build_err:
            return {
                "status": "error",
                "action_id": action_id,
                "action_identity": action_identity,
                "results": [],
                "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                "rejection_reason": f"Command builder raised error: {build_err}",
                "rejection_category": "builder_error",
            }

        # GATE 8: Final argv Safety Check (Must be List[List[str]], never shell string)
        if not isinstance(argv_list, list) or not all(isinstance(cmd, list) for cmd in argv_list):
            return {
                "status": "error",
                "action_id": action_id,
                "action_identity": action_identity,
                "results": [],
                "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                "rejection_reason": "Command builder violated contract: must return List[List[str]].",
                "rejection_category": "builder_contract_violation",
            }

        for cmd in argv_list:
            if not cmd or not all(isinstance(arg, str) for arg in cmd):
                return {
                    "status": "error",
                    "action_id": action_id,
                    "action_identity": action_identity,
                    "results": [],
                    "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                    "rejection_reason": "Command builder emitted invalid or empty argv vector.",
                    "rejection_category": "builder_contract_violation",
                }
            cmd_line = " ".join(cmd)
            allowed, cmd_reason = scope.is_command_allowed(cmd_line)
            if not allowed:
                return {
                    "status": "rejected",
                    "action_id": action_id,
                    "action_identity": action_identity,
                    "results": [],
                    "approval_record": {"policy": approval_policy, "timestamp": time.time(), "approved_by": None},
                    "rejection_reason": cmd_reason,
                    "rejection_category": "prohibited_action",
                }

        # GATE 9: RISK-TIERED APPROVAL GATE (BUILD SPEC v1 workstream B).
        #
        # Replaces the old binary "high-risk -> prompt / no-TTY -> blunt decline"
        # logic with a tier policy driven by the ActionDefinition metadata +
        # target kind. The SAME policy governs both manual and autonomous callers
        # (the only historical difference was prompt wording). FAIL-SAFE: an
        # unclassifiable action is Tier 2 and is never auto-run.
        #
        #   Tier 0 (observational, read-only, reversible): AUTO-PROCEED, no human,
        #     on labs AND real in-scope targets.
        #   Tier 1 (sensitive-read, exposes live secrets/PII): AUTO on a LAB
        #     (data is fake); human approval on a REAL target.
        #   Tier 2 (dangerous/offensive/irreversible): ALWAYS human approval on a
        #     REAL target; on a LAB also approval BY DEFAULT, auto only with the
        #     explicit opt-in PENTEST_LAB_AUTO_APPROVE_DANGEROUS=1 (or the legacy
        #     PENTEST_LAB_AUTO_APPROVE=1) AND a scope-locked lab. This is the
        #     MUST-PRESERVE human-in-the-loop core.
        #
        # No interactive approver (scheduled/headless): Tier 0 (and Tier 1 on
        # labs) proceed; anything that needs approval HALTS into an explicit
        # "pending_approval" state -- NEVER auto-proceeds, NEVER silently declines.
        approval_record = {
            "policy": approval_policy,
            "timestamp": time.time(),
            "approved_by": None,
        }
        tier = self._classify_risk_tier(defn)
        target_kind = self._target_kind(scope)
        approver_present = sys.stdin.isatty()

        def _gate_result(status, reason, category):
            return {
                "status": status,
                "action_id": action_id,
                "action_identity": action_identity,
                "results": [],
                "approval_record": approval_record,
                "rejection_reason": reason,
                "rejection_category": category,
                "risk_tier": tier,
                "target_kind": target_kind,
            }

        needs_approval = False
        if tier == 0:
            approval_record["approved_by"] = "tier0_observational_auto"
        elif tier == 1:
            if target_kind == "lab":
                approval_record["approved_by"] = "tier1_lab_auto"
            else:
                needs_approval = True
        else:  # tier == 2
            legacy_flag = os.environ.get("PENTEST_LAB_AUTO_APPROVE") == "1"
            dangerous_flag = os.environ.get("PENTEST_LAB_AUTO_APPROVE_DANGEROUS") == "1"
            if target_kind == "lab" and (legacy_flag or dangerous_flag):
                # LAB-ONLY dangerous auto-approve. run_target.py refuses both
                # flags before it starts, so a real target can never reach here
                # with them set. Loudly printed -- never a silent bypass.
                approved_by = "lab_auto_approve" if legacy_flag else "lab_dangerous_auto"
                print(f"\n[LAB AUTO-APPROVE] Action: {defn.action_id} (tier 2, {defn.risk_level} risk) -- "
                      f"lab-only dangerous opt-in set, no human asked. "
                      f"run_target.py refuses to start when these flags are set.")
                for c in argv_list:
                    print(f"  > {' '.join(c)}")
                approval_record["approved_by"] = approved_by
            else:
                needs_approval = True

        if needs_approval:
            # GUI Phase 1: a pluggable approval callback takes precedence over the
            # TTY prompt -- it lets a GUI/host approve out-of-band (over a
            # WebSocket) so a TTY-less worker no longer dead-ends in
            # pending_approval. The callback gets {action_id, target, argv_or_code,
            # risk_tier, description} and returns Approve / Edit (modify argv first)
            # / Reject. The lab auto-approve rules above already fired; this only
            # governs the genuinely-needs-a-human path.
            cb = getattr(self, "approval_callback", None)
            if cb is not None:
                req = {
                    "action_id": action_id, "target": target_kind, "risk_tier": tier,
                    "risk_level": getattr(defn, "risk_level", None),
                    "description": getattr(defn, "description", ""),
                    "argv_or_code": [list(c) for c in argv_list],
                }
                try:
                    decision = cb(req) or {}
                except Exception as exc:
                    return _gate_result("declined", f"Approval callback error: {type(exc).__name__}: {exc}",
                                        "approval_denied")
                verdict = str(decision.get("decision", "reject")).lower()
                if verdict == "approve":
                    approval_record["approved_by"] = "operator_gui"
                elif verdict == "edit":
                    edited = decision.get("argv") or decision.get("argv_or_code")
                    if isinstance(edited, list) and edited and all(isinstance(c, list) for c in edited):
                        argv_list = [[str(x) for x in c] for c in edited]   # operator-edited command
                    approval_record["approved_by"] = "operator_gui_edited"
                else:
                    return _gate_result("declined", "Execution declined by operator (GUI).",
                                        "approval_denied")
            elif not approver_present:
                # HALT pending -- do not auto-proceed, do not silently decline.
                return _gate_result(
                    "pending_approval",
                    (f"Tier {tier} action requires human approval and no interactive "
                     f"approver is present (target={target_kind}); halted into "
                     f"awaiting-approval state. Re-run attended, set the explicit lab "
                     f"dangerous opt-in for a scope-locked lab, or use the GUI approval modal."),
                    "awaiting_human_approval",
                )
            else:
                label = "OPERATOR APPROVAL NEEDED" if approval_policy == "manual" else "APPROVAL GATE"
                print(f"\n[{label}] Action: {defn.action_id} (tier {tier}, {defn.risk_level} risk, "
                      f"target={target_kind})")
                print(f"  Description: {defn.description}")
                for c in argv_list:
                    print(f"  > {' '.join(c)}")
                try:
                    resp = input("Approve execution? [y/N]: ").strip().lower()
                except (KeyboardInterrupt, EOFError):
                    return _gate_result("declined", "Execution cancelled by operator interrupt.",
                                        "approval_denied")
                if resp not in ("y", "yes"):
                    return _gate_result("declined", "Execution declined by operator.",
                                        "approval_denied")
                approval_record["approved_by"] = "operator"

        # BLAST-RADIUS CAP (Part 2): bound per-action command volume + the run's
        # global volume BEFORE executing; cap the per-subprocess timeout.
        br_ok, br_reason, br_timeout_cap = self._blast_radius_check(argv_list, target_kind)
        if not br_ok:
            return _gate_result("rejected", br_reason, "blast_radius_exceeded")

        # STEALTH PACING: before active requests, sleep a jittered delay (scaled
        # by adaptive backoff). No-op under the default lab profile.
        is_active = bool(getattr(defn, "requires_active_testing", False)) or \
            getattr(defn, "network_effect", "none") == "active"
        stealth.pace(is_active)

        # GATE 10: Subprocess Execution (shell=False, timeout, text=True, errors='replace')
        # Mediated egress boundary: start local allowlisting forward proxy so
        # every outbound HTTP(S)/socket request is host-allowlisted, counted
        # per-HTTP-request, rate-limited, redirect-validated, and timeout-capped.
        from core.egress_proxy import EgressPolicy, EgressProxy
        use_proxy = (scope is not None) and (os.environ.get("PENTEST_DISABLE_EGRESS_PROXY") != "1")
        proxy = None
        sub_env = os.environ.copy()
        if use_proxy:
            limits = self._blast_radius_limits(target_kind)
            policy = EgressPolicy.from_scope(
                scope,
                target_kind=target_kind,
                limits=limits,
                initial_global_count=self._global_request_count,
            )
            proxy = EgressProxy(policy)
            # GUI live traffic inspector: forward the host's traffic callback + the
            # current turn id into each (ephemeral, per-action) proxy so mediated
            # requests stream to the cockpit tagged by turn.
            proxy.traffic_callback = getattr(self, "traffic_callback", None)
            proxy.set_turn(getattr(self, "current_turn_id", None))
            proxy.start()
            sub_env.update(proxy.env_vars())
            self._last_proxy = proxy          # expose stats()/recent_traffic() to the host

        cmd_results = []
        overall_status = "success"

        try:
            for argv in argv_list:
                t0 = time.time()
                # Blast-radius: proxy enforces br_timeout_cap per HTTP request;
                # subprocess timeout bounds the overall action.
                _timeout = defn.timeout_seconds if proxy is not None else min(defn.timeout_seconds, br_timeout_cap)
                # BUG 1 (STOP NOW): run as a REGISTERED Popen (not blocking
                # subprocess.run) so the host can kill the active PID immediately.
                _pcb = getattr(self, "process_callback", None)
                proc = None
                try:
                    proc = subprocess.Popen(
                        argv, shell=False, env=sub_env,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
                    )
                    self._active_proc = proc
                    if _pcb:
                        try:
                            _pcb(proc)
                        except Exception:
                            pass
                    def _as_str(v):
                        # Partial output on a killed/timed-out child can be bytes even
                        # under text=True -- decode so the result stays JSON-serializable.
                        return v.decode("utf-8", "replace") if isinstance(v, (bytes, bytearray)) else (v or "")
                    try:
                        out, err = proc.communicate(timeout=_timeout)
                    except subprocess.TimeoutExpired:
                        proc.kill()                       # also how STOP NOW terminates it
                        try:
                            out, err = proc.communicate(timeout=5)
                        except Exception:
                            out, err = "", ""
                        duration = time.time() - t0
                        cmd_results.append({
                            "argv": argv, "stdout": _as_str(out),
                            "stderr": f"Command timed out after {_timeout}s",
                            "returncode": -1, "duration_seconds": duration,
                        })
                        overall_status = "timeout"
                        break
                    duration = time.time() - t0
                    cmd_results.append({
                        "argv": argv, "stdout": _as_str(out), "stderr": _as_str(err),
                        "returncode": proc.returncode, "duration_seconds": duration,
                    })
                    is_find = bool(argv) and os.path.basename(argv[0]) == "find"
                    if proc.returncode != 0 and not (is_find and proc.returncode == 1):
                        overall_status = "failed"
                except Exception as run_err:
                    duration = time.time() - t0
                    cmd_results.append({
                        "argv": argv, "stdout": "", "stderr": str(run_err),
                        "returncode": -1, "duration_seconds": duration,
                    })
                    overall_status = "error"
                    break
                finally:
                    self._active_proc = None
                    if _pcb:
                        try:
                            _pcb(None)
                        except Exception:
                            pass
        finally:
            egress_stats = None
            if proxy is not None:
                egress_stats = proxy.stats()
                proxy.stop()

        if egress_stats is not None:
            if egress_stats["action_request_count"] > 0:
                self._global_request_count = egress_stats["global_request_count"]
            else:
                self._global_request_count += len(argv_list)

            if egress_stats.get("aborted_reason"):
                return {
                    "status": "rejected",
                    "action_id": action_id,
                    "action_identity": action_identity,
                    "results": cmd_results,
                    "approval_record": approval_record,
                    "rejection_reason": egress_stats["aborted_reason"],
                    "rejection_category": egress_stats.get("aborted_category") or "blast_radius_exceeded",
                    "egress_stats": egress_stats,
                }
        else:
            self._global_request_count += len(argv_list)

        # STEALTH ADAPTIVE BACKOFF: scan this action's output for rate-limit/WAF
        # signatures and adjust the pacing multiplier for subsequent requests.
        stealth.note_result(
            " ".join(((r.get("stdout") or "") + " " + (r.get("stderr") or "")) for r in cmd_results)
        )

        out = {
            "status": overall_status,
            "action_id": action_id,
            "action_identity": action_identity,
            "results": cmd_results,
            "approval_record": approval_record,
            "rejection_reason": None,
            "rejection_category": None,
        }
        if egress_stats is not None:
            out["egress_stats"] = egress_stats
        return out
