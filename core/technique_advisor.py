"""
core/technique_advisor.py

FRAMEWORK-LEVEL technique retrieval -- the "playbook" layer.

Gives the AI planner the attack methodology/technique knowledge it needs FROM
THE KNOWLEDGE BASE, instead of relying on the base model's own weights. This is
the core of the design thesis: a small (7B) local model does not need to
*invent* techniques -- request-smuggling methodology, SSTI payloads, IDOR
patterns, the SSRF->metadata->creds chain all already exist and are exactly
what the knowledge base holds. The model's job narrows to orchestration,
chaining, and oracle judgment; the techniques are retrieved.

This is consumed by core/ai_planner.py, which is shared by EVERY agent
(bug_bounty, pentest, ctf, red_team, active_directory, cloud, firewall_bypass,
mobile, security_research). So wiring it here lights it up for all of them at
once -- it is cross-agent by construction, not a bug_bounty bolt-on.

Two knowledge sources, BOTH optional and BOTH failing silently to empty:
  1. RAGEngine (core.rag_engine): embedded doc corpus (HTB / PortSwigger / OWASP
     / cybersec fine-tune data) -> free-text technique/methodology chunks.
  2. YAMLSearch (core.yaml_search): embedded YAML assessment-scenario templates
     -> structured methodology templates.

INVARIANTS (non-negotiable -- the planner must never regress because of this):
  * NEVER raises into the planner. Any import/model/index/download failure
    degrades to an empty advice string, and the planner behaves EXACTLY as it
    did before this module existed. The knowledge base is an enhancement, never
    a dependency. A box with no FAISS index built simply gets no advice yet.
  * Each source is initialized at most once (try-once-then-cache), and the
    underlying engines are process singletons / cache their own index, so
    per-planner-step retrieval is cheap after the first call.
  * Output is token-bounded (max_chars) so it informs the decision without
    blowing the prompt budget.
  * Fully disable-able via env var PENTEST_DISABLE_TECHNIQUE_ADVISOR=1 (a clean
    kill switch for debugging a run without the knowledge base in the loop).
"""

import os
from typing import Any, List, Optional, Tuple

_ADVISOR: Optional["TechniqueAdvisor"] = None

_DISABLE_ENV = "PENTEST_DISABLE_TECHNIQUE_ADVISOR"


class TechniqueAdvisor:
    # DC-F: a TRANSIENT init failure (import race, model still downloading, a
    # momentary FS error) must not permanently disable methodology for the whole
    # process. Allow a bounded number of retries across planner steps; only a
    # cleanly-absent index (nothing to build from) is cached as unavailable at once.
    _MAX_INIT_ATTEMPTS = 3

    def __init__(self) -> None:
        # None  = not yet resolved (a transient failure leaves it None so the NEXT
        # call retries); False = definitively unavailable (give up); object = the
        # live engine.
        self._rag: Any = None
        self._yaml: Any = None
        self._rag_attempts = 0
        self._yaml_attempts = 0
        # Last retrieval/init failure reason per source, surfaced by advise() so a
        # failure is VISIBLE instead of silently swallowed into "no advice".
        self._last_rag_error: Optional[str] = None
        self._last_yaml_error: Optional[str] = None

    # -- lazy, fail-silent source init ------------------------------------

    def _get_rag(self):
        if self._rag is not None:          # live engine, or False (gave up)
            return self._rag or None
        self._rag_attempts += 1
        try:
            from core.rag_engine import get_global_rag_engine
            eng = get_global_rag_engine()
            if eng:
                self._rag = eng
                self._last_rag_error = None
                return eng
            # Cleanly absent index -- it will not appear mid-run; cache + stop.
            self._rag = False
            return None
        except Exception as exc:
            self._last_rag_error = f"{type(exc).__name__}: {exc}"
            print(f"[technique_advisor] RAG init failed "
                  f"(attempt {self._rag_attempts}/{self._MAX_INIT_ATTEMPTS}): {self._last_rag_error}")
            if self._rag_attempts >= self._MAX_INIT_ATTEMPTS:
                self._rag = False          # give up permanently after N transient failures
            # else leave self._rag = None so the NEXT planner step retries
            return None

    def _get_yaml(self):
        if self._yaml is not None:
            return self._yaml or None
        self._yaml_attempts += 1
        try:
            from core.yaml_search import YAMLSearch
            ys = YAMLSearch(auto_sync=True, verbose=False)
            if len(ys) > 0:
                self._yaml = ys
                self._last_yaml_error = None
                return ys
            # Index built but empty -- cleanly absent; cache + stop.
            self._yaml = False
            return None
        except Exception as exc:
            self._last_yaml_error = f"{type(exc).__name__}: {exc}"
            print(f"[technique_advisor] YAML init failed "
                  f"(attempt {self._yaml_attempts}/{self._MAX_INIT_ATTEMPTS}): {self._last_yaml_error}")
            if self._yaml_attempts >= self._MAX_INIT_ATTEMPTS:
                self._yaml = False
            return None

    # -- retrieval --------------------------------------------------------

    def _rag_snippets(self, query: str, k: int) -> List[str]:
        eng = self._get_rag()
        if eng is None:
            return []
        try:
            ranked = eng.retrieve(query)
            if not ranked:
                return []
            out = []
            for meta, _score in ranked[:k]:
                text = ""
                if isinstance(meta, dict):
                    text = (meta.get("text") or meta.get("content")
                            or meta.get("chunk") or meta.get("body") or "")
                text = str(text).strip().replace("\n", " ")
                if text:
                    out.append(text)
            return out
        except Exception as exc:
            # DC-F: a retrieval failure is VISIBLE, not swallowed.
            self._last_rag_error = f"{type(exc).__name__}: {exc}"
            print(f"[technique_advisor] RAG retrieval failed: {self._last_rag_error}")
            return []

    @staticmethod
    def _render_yaml_template(t: dict) -> str:
        """DC-F: render the matched scenario's ACTUAL methodology -- name, tags, a
        short description, the tools, and the first few steps WITH their commands/
        payload hints -- not just name/tags/description (which carried no method)."""
        name = (t.get("name") or t.get("title") or t.get("id") or "template")
        desc = str(t.get("description") or t.get("objective") or t.get("summary") or "").strip()
        tags = t.get("tags") or []
        tag_str = f" [{', '.join(str(x) for x in tags[:6])}]" if tags else ""

        parts: List[str] = [f"{name}{tag_str}"]
        if desc:
            short = " ".join(desc.split())
            parts.append(f"    {short[:280]}")

        tools = t.get("tools") or []
        if isinstance(tools, list) and tools:
            parts.append("    tools: " + ", ".join(str(x) for x in tools[:8]))

        steps = t.get("steps") or []
        if isinstance(steps, list) and steps:
            parts.append("    steps:")
            for st in steps[:5]:
                if not isinstance(st, dict):
                    parts.append(f"      - {str(st)[:160]}")
                    continue
                action = str(st.get("action") or st.get("name") or st.get("phase") or "step").strip()
                cmds = st.get("commands") or st.get("payloads") or st.get("payload") or []
                if isinstance(cmds, str):
                    cmds = [cmds]
                cmd_hint = ""
                if isinstance(cmds, list) and cmds:
                    joined = " ; ".join(str(c).strip() for c in cmds[:3] if str(c).strip())
                    if joined:
                        cmd_hint = f" -> {joined[:240]}"
                parts.append(f"      - {action}{cmd_hint}")
        return "\n".join(parts).rstrip()

    def _yaml_snippets(self, query: str, k: int) -> List[str]:
        ys = self._get_yaml()
        if ys is None:
            return []
        try:
            templates = ys.search(query, top_k=k)
            out = []
            for t in templates or []:
                if not isinstance(t, dict):
                    continue
                rendered = self._render_yaml_template(t)
                if rendered:
                    out.append(rendered)
            return out
        except Exception as exc:
            # DC-F: surface the failure instead of swallowing it.
            self._last_yaml_error = f"{type(exc).__name__}: {exc}"
            print(f"[technique_advisor] YAML retrieval failed: {self._last_yaml_error}")
            return []

    def advise(
        self,
        query: str,
        rag_k: int = 4,
        yaml_k: int = 2,
        max_chars: int = 3000,
    ) -> str:
        """
        Return a token-bounded technique-knowledge block for `query`.

        DC-F: the defaults are raised (more hits, a far larger char budget) and the
        YAML renderer now carries each scenario's steps/tools/payloads, so this
        delivers ACTUAL methodology rather than a ~100-word teaser. A retrieval
        FAILURE is surfaced as a visible "retrieval unavailable" note (distinct
        from an honest "no hits"), never swallowed into "".
        """
        if os.environ.get(_DISABLE_ENV) == "1":
            return ""
        if not query or not query.strip():
            return ""

        # Clear prior-call error flags so a note reflects THIS call only.
        self._last_rag_error = None
        self._last_yaml_error = None

        rag = self._rag_snippets(query, rag_k)
        yml = self._yaml_snippets(query, yaml_k)

        lines: List[str] = []
        if yml:
            lines.append("Methodology templates (steps / tools / payload hints):")
            for s in yml:
                lines.append(f"  - {s}" if "\n" not in s else s)
        if rag:
            lines.append("Reference technique notes:")
            for s in rag:
                lines.append(f"  - {s}")

        # DC-F: make a retrieval failure VISIBLE.
        notes: List[str] = []
        if self._last_yaml_error and not yml:
            notes.append(f"methodology-template retrieval unavailable ({self._last_yaml_error})")
        if self._last_rag_error and not rag:
            notes.append(f"technique-note retrieval unavailable ({self._last_rag_error})")
        if notes:
            lines.append("[retrieval status] " + "; ".join(notes))

        if not lines:
            return ""

        block = "\n".join(lines).strip()
        if len(block) > max_chars:
            block = block[: max_chars - 3].rstrip() + "..."
        return block


def get_technique_advisor() -> TechniqueAdvisor:
    """Process-wide singleton so engine/model init is paid at most once."""
    global _ADVISOR
    if _ADVISOR is None:
        _ADVISOR = TechniqueAdvisor()
    return _ADVISOR
