"""
tests/test_assistant_loop_context.py

Assistant-mode context/output-starvation fixes (the DC-2 bug class reintroduced in
core/assistant_loop.py because it was built fresh):

  1. Transcript tail is backend/context-aware (PLANNER_NUM_CTX / OPENROUTER_NUM_CTX
     / OLLAMA_NUM_CTX), not a fixed 9000-char cut; large windows keep more, and a
     long transcript retains BOTH head (early recon) and tail (recent).
  2. Per-result tool-output budget is substantially larger than the old 1500,
     configurable via PENTEST_ASSISTANT_SNIPPET_CHARS, and head+tail (not a flat
     prefix cut).
  3. A turn proposing multiple actions executes ALL of them (not just actions[0]),
     each still through the gated executor.
  4. The system prompt carries each engine's REAL parameter schema
     (registry.to_prompt_schema), so the model stops guessing field names.
"""

from pydantic import BaseModel, Field

from core.scope import Scope
from core.action_contract import ActionDefinition, ActionRegistry
from agents.base_agent import BaseAgent
from core.assistant_loop import AssistantLoop


class _P(BaseModel):
    target: str = ""
    marker: str = Field(..., description="required marker")   # required (no default)
    note: str = ""                                            # optional


def _registry():
    reg = ActionRegistry()
    for aid in ("xxe_probe", "http_probe"):
        reg.register(
            ActionDefinition(action_id=aid, phase="test", description=f"{aid} engine",
                             params_model=_P, command_builder="b", allowed_target_kinds=["url"]),
            lambda params: [["true"]],
        )
    return reg


class _FakeSession:
    def __init__(self):
        self.active_session_name = "t"
        self.state = {"autonomous_execution_history": []}

    def create_session(self, **k):
        pass

    def save_scope(self, *a, **k):
        pass

    def append_autonomous_history(self, entry):
        self.state["autonomous_execution_history"].append(entry)


class _MinimalAgent(BaseAgent):
    agent_type = "ctf"

    def _load_phases(self):
        self.phase_modules = []


def _agent():
    a = _MinimalAgent(scope=Scope(target="http://h.example/", in_scope=["h.example"],
                                  active_testing_allowed=True, active_network_allowed=True,
                                  engagement_kind="lab"), mode="automated")
    a.session_mgr = _FakeSession()
    return a


class _Chat:
    def __init__(self, responses=None, backend=None):
        self._responses = list(responses or [])
        self._backend = backend
        self.system_prompts = []

    def generate_raw(self, prompt, max_new_tokens=None, system_prompt=None, **k):
        self.system_prompts.append(system_prompt)
        return self._responses.pop(0) if self._responses else "done, nothing more to do."

    def _get_llm_router(self):
        r = type("R", (), {})()
        r._backend = self._backend
        r.last_reasoning = None
        return r


def _loop(responses=None, backend=None):
    return AssistantLoop(_agent(), _registry(), _Chat(responses, backend))


# --- fix 1: transcript budget is context-aware -----------------------------

def test_transcript_budget_scales_with_context_window(monkeypatch):
    for v in ("PLANNER_NUM_CTX", "OPENROUTER_NUM_CTX", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("OLLAMA_NUM_CTX", "16384")
    loop = _loop()
    small = loop._transcript_budget()
    monkeypatch.setenv("PLANNER_NUM_CTX", "200000")
    big = loop._transcript_budget()
    assert big > small
    assert small >= AssistantLoop._TRANSCRIPT_FLOOR_CHARS      # floor honored
    assert big > 9000                                          # old fixed cap is gone


def test_openrouter_backend_uses_large_default(monkeypatch):
    for v in ("PLANNER_NUM_CTX", "OPENROUTER_NUM_CTX"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-x")
    loop = _loop(backend="openrouter")
    assert loop._context_tokens() == AssistantLoop._OPENROUTER_DEFAULT_NUM_CTX
    assert loop._transcript_budget() > AssistantLoop._TRANSCRIPT_FLOOR_CHARS


def test_long_transcript_keeps_head_and_tail(monkeypatch):
    monkeypatch.delenv("PLANNER_NUM_CTX", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_NUM_CTX", "2048")              # -> floor budget (24000)
    loop = _loop()
    loop._transcript = ["HEAD_RECON_MARKER " + "a" * 40000, "TAIL_RECENT_MARKER"]
    p = loop._build_prompt("http://h.example/")
    assert "HEAD_RECON_MARKER" in p                            # early recon preserved
    assert "TAIL_RECENT_MARKER" in p                           # recent context preserved
    assert "omitted" in p                                      # truthful omission marker


# --- fix 2: snippet budget -------------------------------------------------

def test_snippet_budget_floor_is_well_above_1500(monkeypatch):
    monkeypatch.delenv("PENTEST_ASSISTANT_SNIPPET_CHARS", raising=False)
    assert _loop()._snippet_budget() >= AssistantLoop._SNIPPET_FLOOR_CHARS >= 8000


def test_snippet_budget_env_override(monkeypatch):
    monkeypatch.setenv("PENTEST_ASSISTANT_SNIPPET_CHARS", "20000")
    assert _loop()._snippet_budget() == 20000


def test_clip_head_tail_keeps_both_ends():
    clipped = AssistantLoop._clip_head_tail("HEADSTART" + "x" * 50000 + "TAILEND", 8000, 0.5)
    assert clipped.startswith("HEADSTART")
    assert clipped.rstrip().endswith("TAILEND")
    assert len(clipped) < 51000
    assert AssistantLoop._clip_head_tail("short", 8000) == "short"   # no clip when it fits


# --- fix 3: every proposed action executes ---------------------------------

def test_autonomous_turn_executes_all_proposed_actions(monkeypatch):
    text = ('```tool\n{"action":"http_probe","target":"http://h.example/a"}\n```\n'
            '```tool\n{"action":"http_probe","target":"http://h.example/b"}\n```')
    loop = _loop([text])
    ran = []
    monkeypatch.setattr(loop, "_run_engine",
                        lambda a: (ran.append(a.parameters.get("target")), "ok")[1])
    terminal, _ = loop._autonomous_turn("http://h.example/", 0)
    assert terminal is None
    assert ran == ["http://h.example/a", "http://h.example/b"]   # BOTH ran, not just the first


# --- fix 4: engine parameter schema in the system prompt -------------------

def test_system_prompt_includes_engine_param_schema():
    sp = _loop()._system_prompt()
    assert "ENGINE PARAMETERS" in sp
    assert "xxe_probe(" in sp
    assert "marker" in sp                                     # the required param name is shown


def test_turn_passes_schema_system_prompt_to_model():
    loop = _loop(["I am done."])
    loop._autonomous_turn("http://h.example/", 0)
    assert loop.chat.system_prompts and "ENGINE PARAMETERS" in loop.chat.system_prompts[0]
