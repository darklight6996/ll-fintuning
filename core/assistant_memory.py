"""
core/assistant_memory.py

STRUCTURED PER-ENDPOINT / PER-PARAM PROBE MEMORY for assistant mode (Task 2).

Problem it solves: across full lab runs the model identifies the right vulnerable
field early, then burns turns RE-DERIVING facts it already established (e.g.
re-testing whether a single quote gets HTML-encoded on the same field), because
its only memory is re-reading the long free-text transcript. A fact proved on
turn 3 is easy to lose in 20 KB of prose by turn 15.

This is a SMALL, deterministic side-ledger, kept per run and DISTINCT from the
transcript: for every (endpoint, param) the hunt has touched it distils what was
tested -- which character classes the payloads exercised, the injection context,
the encoding/filtering BEHAVIOUR actually observed in the response, and the
outcome -- and renders a compact "already tested" block for the prompt. It is a
reasoning aide, nothing more:

  * It is NOT the EvidenceStore and never creates/alters findings; it holds no
    authority over confirmation (that stays with EvidenceStore / _confirmation_strength).
  * It touches no gate: it is fed, read-only, from observations that have ALREADY
    passed scope-locking, Tier-0/1/2 approval and blind-mode scrubbing in
    CommandExecutor + AssistantLoop. It performs no network, no scrubbing of its
    own, and stores only text the model has already been shown.

Original implementation (the data model, the distillation heuristics and the
rendering are our own; the idea of a compact per-target probe memory is common to
fuzzers and pentest copilots, but no code is copied from any of them).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qsl, unquote, urlsplit

# Character classes that matter for injection reasoning. Deliberately EXCLUDES the
# glyphs that appear in almost every URL (/, =, &, ?) -- those carry no signal
# about what the payload exercised. Each label maps to the literal fragments whose
# presence in the payload text means the probe exercised that class.
_CHAR_CLASSES: List[Tuple[str, Tuple[str, ...]]] = [
    ("single-quote", ("'",)),
    ("double-quote", ('"',)),
    ("angle-brackets", ("<", ">")),
    ("parentheses", ("(", ")")),
    ("curly-braces", ("{", "}")),
    ("square-brackets", ("[", "]")),
    ("backtick", ("`",)),
    ("semicolon", (";",)),
    ("backslash", ("\\",)),
    ("template-expr", ("${", "{{", "#{")),
    ("sql-comment", ("--", "/*", "#")),
    ("null-byte", ("\x00", "%00")),
    ("path-traversal", ("../", "..\\")),
]

# Payload-bearing parameter names the engines use (so we scan what was INJECTED,
# not the URL scaffolding). Unknown keys are ignored; the target's query VALUES are
# always scanned too.
_PAYLOAD_KEYS = (
    "payload", "payloads", "marker", "detector_js", "code", "body", "data",
    "value", "injection", "test", "input", "q", "query_payload",
)

# HTML-entity encodings of the dangerous glyphs, used to detect "the field encodes
# this character" -- the exact fact the model keeps re-deriving.
_ENTITY_FORMS: Dict[str, Tuple[str, ...]] = {
    "<": ("&lt;",),
    ">": ("&gt;",),
    '"': ("&quot;", "&#34;", "&#x22;"),
    "'": ("&#39;", "&#x27;", "&apos;"),
    "&": ("&amp;",),
}


def char_classes_in(text: str) -> Set[str]:
    """The named character classes exercised by `text` (a payload)."""
    out: Set[str] = set()
    if not text:
        return out
    for label, fragments in _CHAR_CLASSES:
        if any(frag in text for frag in fragments):
            out.add(label)
    return out


def payload_text(params: Dict[str, Any], target: str) -> str:
    """Best-effort reconstruction of the INJECTED text for a probe: the values of
    payload-bearing params plus the decoded query-string VALUES of the target."""
    parts: List[str] = []
    if isinstance(params, dict):
        for k in _PAYLOAD_KEYS:
            v = params.get(k)
            if isinstance(v, str):
                parts.append(v)
            elif isinstance(v, (list, tuple)):
                parts.extend(str(x) for x in v)
    try:
        q = urlsplit(str(target or "")).query
        for _k, val in parse_qsl(q, keep_blank_values=True):
            if val:
                parts.append(unquote(val))
    except Exception:
        pass
    return " ".join(parts)


def endpoint_param_of(target: str, params: Dict[str, Any]) -> Tuple[str, str]:
    """(endpoint_path, param_label) for keying. An explicit parameter field wins;
    otherwise the target's query keys name the param(s). Host is dropped to stay
    compact and to merge the many per-request URLs of one endpoint together."""
    param = ""
    if isinstance(params, dict):
        for k in ("parameter", "param", "field", "name"):
            v = params.get(k)
            if isinstance(v, str) and v.strip():
                param = v.strip()
                break
    path = ""
    try:
        sp = urlsplit(str(target or ""))
        path = sp.path or "/"
        if not param and sp.query:
            keys = [k for k, _ in parse_qsl(sp.query, keep_blank_values=True)]
            if keys:
                # order-preserving unique
                param = ",".join(dict.fromkeys(keys))
    except Exception:
        path = str(target or "")[:80]
    return (path or "/", param or "(no-param)")


def infer_context(vuln_class: str, params: Dict[str, Any], payload: str) -> str:
    """Coarse injection-context hint. An explicit context field wins; otherwise a
    conservative guess from the vuln class + payload shape (kept intentionally
    light -- a wrong guess is only a hint, never a gate)."""
    if isinstance(params, dict):
        for k in ("context", "injection_context"):
            v = params.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()[:24]
    vc = (vuln_class or "").lower()
    p = payload or ""
    browserish = bool(isinstance(params, dict) and (params.get("detector_js") or params.get("marker")))
    if "xss" in vc or browserish:
        if "<" in p or ">" in p:
            return "html"
        if p.strip()[:1] in ("'", '"'):
            return "attribute/js-string"
        return "browser/dom" if browserish else "unknown"
    if "sql" in vc:
        return "sql"
    if "ssrf" in vc:
        return "url/ssrf"
    return "unknown"


def observed_behaviors(observation: str, payload: str) -> Set[str]:
    """Distil the response BEHAVIOUR relevant to re-testing: which injected glyphs
    came back HTML-encoded, whether the payload reflected raw, and coarse
    filter/block signals. Heuristic and bounded -- a reminder, not a verdict."""
    out: Set[str] = set()
    if not observation:
        return out
    p = payload or ""
    for glyph, forms in _ENTITY_FORMS.items():
        if glyph in p and any(f in observation for f in forms):
            out.add(f"{glyph} HTML-encoded in response")
    for token in ("<script", "</", "onerror", "')", '")', "${"):
        if token in p and token in observation:
            out.add("payload reflected unencoded")
            break
    low = observation.lower()
    for needle, label in (
        ("forbidden", "blocked (403/forbidden)"),
        (" 403", "blocked (403/forbidden)"),
        ("not allowed", "blocked"),
        ("blocked", "blocked"),
        ("waf", "WAF/filter signature"),
        ("stripped", "input stripped/sanitized"),
        ("sanitiz", "input stripped/sanitized"),
        ("escaped", "input escaped"),
    ):
        if needle in low:
            out.add(label)
    return out


@dataclass
class EndpointParamMemory:
    """Everything the hunt has learned about one (endpoint, param)."""
    endpoint: str
    param: str
    vuln_classes: Set[str] = field(default_factory=set)
    char_classes: Set[str] = field(default_factory=set)
    contexts: Set[str] = field(default_factory=set)
    behaviors: Set[str] = field(default_factory=set)
    outcomes: Counter = field(default_factory=Counter)
    probe_count: int = 0
    confirmed: bool = False

    def tested_fingerprint(self) -> "frozenset[str]":
        """Char-classes proven tested here -- lets a caller spot a repeat probe."""
        return frozenset(self.char_classes)


class ProbeLedger:
    """Per-run structured probe memory. Keyed by (endpoint, param)."""

    def __init__(self) -> None:
        self._mem: Dict[Tuple[str, str], EndpointParamMemory] = {}
        # Task 3: the recon pre-pass's normalized SiteMap becomes this memory's
        # INITIAL state (duck-typed -- see core/assistant_recon.SiteMap). Stored so
        # the structured memory holds both the discovered surface and probe results.
        self.sitemap: Any = None

    def __len__(self) -> int:
        return len(self._mem)

    def get(self, endpoint: str, param: str) -> Optional[EndpointParamMemory]:
        return self._mem.get((endpoint, param))

    def seed(self, sitemap: Any) -> None:
        """Task 3: adopt a recon SiteMap as initial state. Stores it and registers
        every discovered (endpoint, param) as KNOWN-but-untested surface (so
        seen_probe/get can reference it); render() still only lists fields that have
        actually been probed. Never raises."""
        self.sitemap = sitemap
        try:
            pairs = sitemap.endpoint_params() if sitemap is not None else []
        except Exception:
            pairs = []
        self.seed_surface(pairs)

    def seed_surface(self, pairs) -> None:
        """Register (endpoint, param) pairs as known surface with zero probes."""
        for endpoint, param in (pairs or []):
            key = (endpoint or "/", param or "(no-param)")
            if key not in self._mem:
                self._mem[key] = EndpointParamMemory(endpoint=key[0], param=key[1])

    def record(
        self,
        *,
        action_id: str,
        vuln_class: str,
        target: str,
        params: Dict[str, Any],
        outcome: str,
        observation: str,
    ) -> EndpointParamMemory:
        """Fold one executed probe into the ledger. `observation` MUST be the text
        already shown to the model (post blind-scrub); this method never scrubs."""
        endpoint, param = endpoint_param_of(target, params)
        payload = payload_text(params, target)
        mem = self._mem.get((endpoint, param))
        if mem is None:
            mem = EndpointParamMemory(endpoint=endpoint, param=param)
            self._mem[(endpoint, param)] = mem
        mem.probe_count += 1
        vc = (vuln_class or action_id or "").strip()
        if vc:
            mem.vuln_classes.add(vc)
        mem.char_classes |= char_classes_in(payload)
        ctx = infer_context(vuln_class, params, payload)
        if ctx and ctx != "unknown":
            mem.contexts.add(ctx)
        mem.behaviors |= observed_behaviors(observation, payload)
        mem.outcomes[outcome or "ran"] += 1
        if outcome == "confirmed":
            mem.confirmed = True
        return mem

    def seen_probe(self, target: str, params: Dict[str, Any]) -> Tuple[bool, str]:
        """Has an equivalent probe already run here? True + a one-line reason when
        this (endpoint, param) was tested with a superset of this payload's char
        classes and the same context. A hint for callers; this class enforces
        nothing."""
        endpoint, param = endpoint_param_of(target, params)
        mem = self._mem.get((endpoint, param))
        if mem is None:
            return (False, "")
        payload = payload_text(params, target)
        classes = char_classes_in(payload)
        if classes and classes.issubset(mem.char_classes):
            why = (f"{endpoint} [{param}] already tested char-classes "
                   f"{', '.join(sorted(classes)) or '(none)'}")
            if mem.behaviors:
                why += f"; observed: {'; '.join(sorted(mem.behaviors))}"
            return (True, why)
        return (False, "")

    def render(self, max_chars: int = 2000) -> str:
        """Compact 'already tested' block for the prompt. Most-probed endpoints
        first; truncates with a truthful marker if it would exceed `max_chars`.
        Returns '' when nothing has been recorded."""
        # Only fields actually PROBED belong here; known-but-untested surface seeded
        # from recon is shown in the separate SITE MAP block, not as "already tested".
        probed = [m for m in self._mem.values() if m.probe_count > 0]
        if not probed:
            return ""
        order = sorted(probed, key=lambda m: (-m.probe_count, m.endpoint, m.param))
        header = ("=== PROBE MEMORY (structured; what you have ALREADY tested per field -- "
                  "do NOT re-derive these) ===")
        lines: List[str] = [header]
        truncated = False
        for m in order:
            seg = self._render_entry(m)
            # +1 for the join newline.
            projected = sum(len(x) + 1 for x in lines) + len(seg)
            if projected > max_chars and len(lines) > 1:
                truncated = True
                break
            lines.append(seg)
        if truncated:
            lines.append(f"...[{len(order) - (len(lines) - 1)} more endpoint(s) omitted]...")
        return "\n".join(lines)

    @staticmethod
    def _render_entry(m: EndpointParamMemory) -> str:
        vc = ", ".join(sorted(m.vuln_classes)) or "probe"
        head = f"[{m.endpoint} | {m.param}] {vc}" + ("  (CONFIRMED)" if m.confirmed else "")
        parts = [head]
        if m.char_classes:
            parts.append("  tested char-classes: " + ", ".join(sorted(m.char_classes)))
        if m.contexts:
            parts.append("  contexts: " + ", ".join(sorted(m.contexts)))
        if m.behaviors:
            parts.append("  observed: " + "; ".join(sorted(m.behaviors)))
        oc = ", ".join(f"{n}x {name}" for name, n in m.outcomes.most_common())
        if oc:
            parts.append("  outcomes: " + oc)
        return "\n".join(parts)
