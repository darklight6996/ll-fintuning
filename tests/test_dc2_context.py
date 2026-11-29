"""
tests/test_dc2_context.py

BUILD SPEC v1 workstream DC-2 -- fix prompt/context starvation so the model
actually sees its evidence and methodology.

  DC-D  context window matches the ACTIVE backend (not stuck at Ollama's 16K).
  DC-E  stop dropping citable evidence; pinned obs stay visible; get_observation
        pages in the FULL content of any older observation on demand.
  DC-F  RAG/YAML deliver ACTUAL methodology (steps/tools/payloads), failures are
        visible, and a transient init failure can retry.
  DC-G  the normalizer / reason-then-format tail-slice keeps the ```action block.

MUST-PRESERVE: the blind scrub stays at the storage boundary; get_observation
renders evidence_store content, which base_agent writes already-scrubbed.
"""

import sys
from core.scope import Scope
from core.action_contract import ActionRegistry
from core.ai_planner import AIPlanner, _OPENROUTER_DEFAULT_NUM_CTX, _tail_slice, _TAIL_SLICE_CHARS
from core.investigation import EvidenceStore, Observation
from core.technique_advisor import TechniqueAdvisor


class _FakeLLM:
    def __init__(self, backend=None):
        self._backend = backend


class _FakeChat:
    def __init__(self, backend=None):
        self._svc = _FakeLLM(backend) if backend else None

    def _get_llm_router(self):
        return self._svc


def _planner(backend=None):
    return AIPlanner(ActionRegistry(agent_name="test"), _FakeChat(backend),
                     Scope(target="h.example", in_scope=["h.example"]))


def _clear_ctx_env(monkeypatch):
    for v in ("PLANNER_NUM_CTX", "OPENROUTER_NUM_CTX", "OPENROUTER_API_KEY", "OLLAMA_NUM_CTX"):
        monkeypatch.delenv(v, raising=False)


# ===========================================================================
# DC-D -- context window matches the active backend
# ===========================================================================

def test_dcd_planner_num_ctx_overrides_everything(monkeypatch):
    _clear_ctx_env(monkeypatch)
    monkeypatch.setenv("OLLAMA_NUM_CTX", "16384")
    monkeypatch.setenv("PLANNER_NUM_CTX", "120000")
    assert _planner()._context_tokens() == 120000


def test_dcd_openrouter_backend_not_capped_at_16k(monkeypatch):
    _clear_ctx_env(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    ctx = _planner()._context_tokens()
    assert ctx == _OPENROUTER_DEFAULT_NUM_CTX
    assert ctx != 16384


def test_dcd_openrouter_num_ctx_honored(monkeypatch):
    _clear_ctx_env(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("OPENROUTER_NUM_CTX", "200000")
    assert _planner()._context_tokens() == 200000


def test_dcd_backend_reported_by_chat_assistant(monkeypatch):
    _clear_ctx_env(monkeypatch)
    # No env at all, but the live service reports an openrouter backend.
    assert _planner(backend="openrouter")._context_tokens() == _OPENROUTER_DEFAULT_NUM_CTX


def test_dcd_ollama_default_and_override(monkeypatch):
    _clear_ctx_env(monkeypatch)
    assert _planner()._context_tokens() == 16384
    monkeypatch.setenv("OLLAMA_NUM_CTX", "32768")
    assert _planner()._context_tokens() == 32768


def test_dcd_budgets_scale_with_context(monkeypatch):
    _clear_ctx_env(monkeypatch)
    monkeypatch.setenv("OLLAMA_NUM_CTX", "16384")
    small = _planner()._render_budgets()
    monkeypatch.setenv("PLANNER_NUM_CTX", "131072")
    big = _planner()._render_budgets()
    assert big["observations"] > small["observations"] * 4
    assert big["history"] > small["history"] * 4


# ===========================================================================
# DC-E -- citable evidence stays visible; get_observation pages full content
# ===========================================================================

def _store_with_pinned_recon(n_later=30):
    store = EvidenceStore()
    recon = Observation(action_id="endpoint_discovery", argv=["crawl"],
                        raw_stdout="/a /b /c discovered", raw_stderr="",
                        exit_code=0, phase="recon")
    store.add_observation(recon)
    later = []
    for i in range(n_later):
        o = Observation(action_id="http_probe", argv=["get"],
                        raw_stdout=f"probe result {i}", raw_stderr="",
                        exit_code=0, phase="active_testing")
        store.add_observation(o)
        later.append(o)
    return store, recon, later


def test_dce_pinned_recon_obs_citable_after_many_later(monkeypatch):
    _clear_ctx_env(monkeypatch)
    monkeypatch.setenv("OLLAMA_NUM_CTX", "16384")  # observation window = 16
    store, recon, later = _store_with_pinned_recon(30)
    out = _planner()._format_observations(store)
    # The recon obs_id is far outside the recent window but must remain citable.
    assert recon.obs_id in out
    assert "PINNED" in out
    # A non-pinned observation older than the window is NOT shown.
    assert later[0].obs_id not in out
    # The most recent one IS shown.
    assert later[-1].obs_id in out


def test_dce_get_observation_returns_full_older_content():
    store = EvidenceStore()
    long_body = "HEAD " + ("x" * 4000) + " TAIL_MARKER_7f3a"
    obs = Observation(action_id="http_probe", argv=["get"], raw_stdout=long_body,
                      raw_stderr="", exit_code=0, phase="active_testing")
    store.add_observation(obs)
    raw = (
        "Reasoning about which observation to inspect.\n"
        f"```action\n{{\"action_id\": \"get_observation\", \"parameters\": "
        f"{{\"obs_id\": \"{obs.obs_id}\", \"field\": \"stdout\"}}}}\n```"
    )
    served = _planner()._maybe_serve_get_observation(raw, store)
    assert served is not None
    assert "TAIL_MARKER_7f3a" in served          # full content delivered
    assert obs.obs_id in served


def test_dce_get_observation_unknown_id():
    store = EvidenceStore()
    raw = "```action\n{\"action_id\": \"get_observation\", \"parameters\": {\"obs_id\": \"obs_nope\"}}\n```"
    served = _planner()._maybe_serve_get_observation(raw, store)
    assert served is not None and "UNKNOWN" in served


def test_dce_non_get_observation_block_is_ignored():
    store = EvidenceStore()
    raw = "```action\n{\"decision\": \"propose_completion\"}\n```"
    assert _planner()._maybe_serve_get_observation(raw, store) is None


def test_dce_get_observation_paginates():
    store = EvidenceStore()
    body = "".join(f"[{i}]" for i in range(5000))  # long
    obs = Observation(action_id="http_probe", argv=["get"], raw_stdout=body,
                      raw_stderr="", exit_code=0, phase="active_testing")
    store.add_observation(obs)
    raw = ("```action\n{\"action_id\": \"get_observation\", \"parameters\": "
           f"{{\"obs_id\": \"{obs.obs_id}\", \"offset\": 0, \"limit\": 500}}}}\n```")
    served = _planner()._maybe_serve_get_observation(raw, store)
    assert "offset=500 to continue" in served     # discloses the next page


# ===========================================================================
# DC-F -- RAG/YAML deliver real methodology; failures visible; retry allowed
# ===========================================================================

def test_dcf_yaml_render_includes_steps_tools_payloads():
    template = {
        "name": "SSRF to cloud metadata",
        "tags": ["ssrf", "cloud"],
        "description": "Pivot an SSRF to the instance metadata endpoint.",
        "tools": ["curl", "burp"],
        "steps": [
            {"action": "Hit metadata", "commands": ["curl http://169.254.169.254/latest/meta-data/"]},
            {"action": "Grab creds", "commands": ["curl http://169.254.169.254/latest/meta-data/iam/security-credentials/"]},
        ],
    }
    out = TechniqueAdvisor._render_yaml_template(template)
    assert "SSRF to cloud metadata" in out
    assert "curl" in out                                   # a tool
    assert "169.254.169.254" in out                        # a payload/command
    assert "Hit metadata" in out                           # a step action


def test_dcf_advise_max_chars_raised_above_old_700(monkeypatch):
    adv = TechniqueAdvisor()
    big = "payload " * 200  # ~1600 chars
    monkeypatch.setattr(adv, "_rag_snippets", lambda q, k: [big])
    monkeypatch.setattr(adv, "_yaml_snippets", lambda q, k: [big])
    out = adv.advise("sqli")   # default max_chars is now 3000, not 700
    assert len(out) > 700


def test_dcf_retrieval_failure_is_visible_not_swallowed(monkeypatch):
    adv = TechniqueAdvisor()

    class _Boom:
        def search(self, *a, **k):
            raise RuntimeError("faiss index corrupt")

    monkeypatch.setattr(adv, "_get_yaml", lambda: _Boom())
    monkeypatch.setattr(adv, "_rag_snippets", lambda q, k: [])
    out = adv.advise("request smuggling")
    assert "retrieval unavailable" in out
    assert adv._last_yaml_error and "faiss index corrupt" in adv._last_yaml_error


def test_dcf_transient_rag_init_failure_can_retry(monkeypatch):
    import types
    fake_mod = types.ModuleType("core.rag_engine")

    def _raise():
        raise RuntimeError("model still downloading")

    fake_mod.get_global_rag_engine = _raise
    monkeypatch.setitem(sys.modules, "core.rag_engine", fake_mod)

    adv = TechniqueAdvisor()
    assert adv._get_rag() is None
    assert adv._rag is None          # NOT permanently disabled after one failure
    assert adv._rag_attempts == 1
    adv._get_rag()
    adv._get_rag()
    # Only after _MAX_INIT_ATTEMPTS transient failures do we give up.
    assert adv._rag is False
    assert adv._rag_attempts == adv._MAX_INIT_ATTEMPTS


# ===========================================================================
# DC-G -- long action block at the tail survives normalization
# ===========================================================================

def test_dcg_tail_slice_keeps_the_action_block():
    prose = "x" * 20000
    block = "```action\n{\"decision\": \"propose_action\", \"action_id\": \"raw_http\"}\n```"
    text = prose + "\n" + block
    sliced = _tail_slice(text, _TAIL_SLICE_CHARS)
    assert "```action" in sliced and "raw_http" in sliced
    assert len(sliced) <= _TAIL_SLICE_CHARS + 64


def test_dcg_normalizer_slices_tail_and_raises_output_cap():
    captured = {}

    class _FakeNormalizer:
        def generate_raw(self, prompt, max_new_tokens=None, system_prompt=None):
            captured["prompt"] = prompt
            captured["max_new_tokens"] = max_new_tokens
            return "{\"decision\": \"propose_action\", \"action_id\": \"raw_http\"}"

    planner = _planner()
    planner._normalizer = _FakeNormalizer()
    long_raw = ("y" * 20000) + "\n```action\nraw_request: GET / HTTP/1.1\\nHost: h\n```"
    planner._normalize_with_cheap_model(long_raw)
    assert "```action" in captured["prompt"]        # the tail block reached the normalizer
    assert captured["max_new_tokens"] == 2048        # output cap raised from 512


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
