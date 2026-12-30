# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Cross-model coordination (REQUIRED)
- **Before doing anything, read `work.md` at the repo root** — it is the shared ledger of what every model is doing, the locked design principles, and the MUST-PRESERVE invariants.
- **After every meaningful change, append a Log entry to `work.md`** (format is defined in that file). Never change code without logging it there.
- If a task would require weakening a MUST-PRESERVE item (rigor gate, suspicion gate, blind scrubbing, human-in-the-loop), STOP and log it as `blocked / needs-human`.

`work.md` is very large (~350 KB). Read everything above `## Log`, then the last several entries (`grep -n '^### ' work.md | tail`), and search the rest as needed. Newest entries go at the bottom.

`AGENTS.md` holds the working-style rules shared by all agents. Where docs disagree with the code or `work.md`, trust the latter.

## What this is
A multi-agent security assessment framework for **authorized, in-scope targets only** (mostly PortSwigger labs and bug bounty), plus the RAG corpus and QLoRA training stack behind it.

## Commands
```bash
python -m pytest                                  # full suite (config in pytest.ini)
python -m pytest tests/test_assistant_mode.py     # one file
python -m pytest tests/<file>.py::<test_name>     # one test
python -m pytest --runslow                        # also run the LLM/GPU tests skipped by default

ruff check <changed files>                        # needs: pip install -r requirements-dev.txt

python run_portswigger_lab.py <lab_url> --blind [--max-steps 25]             # lab harness
python run_target.py <url> --authorization-ref "<ref>" --in-scope <host>    # real target
python main.py --agent <key> --autohunt --target <t>                         # any of the 9 agents
python gui/server.py                              # cockpit on 127.0.0.1:8787; needs fastapi + uvicorn
python eval/run_benchmark.py [--compare]          # 13 scenarios, no LLM; writes to eval/results/
```

The repo has a backlog of about 1,000 existing `ruff` findings. Lint only the files you touch, and don't run `--fix` or `ruff format` repo-wide as part of another change.

The full suite is slow when run serially, because a few tests spend 20-30 s each. Test files can run in parallel: split `tests/test_*.py` across several background `pytest` processes, giving each its own `--basetemp` and `-p no:cacheprovider`.

The repo's `.venv` is a Windows venv. Under WSL, use an environment outside the repo.

## Architecture

### `core` is one package spread over two directories
`core/__init__.py` appends `rag/core` to its `__path__`, and root `rag` is a symlink to `ll-finetuning/rag`. As a result:
- Many `core.X` modules exist **only** in `ll-finetuning/rag/core/`: `command_executor`, `session_manager`, `chat_assistant`, `config`, `model_router`, `services/llm_service`.
- `core/{scope,os_detector,tool_manager,agent_router}.py` are 4-line re-exports. Edit the real files in `ll-finetuning/rag/core/`.
- `action_contract`, `investigation`, `ai_planner`, `assistant_loop`, `egress_proxy` and `core/tools/` runners live in root `core/`.
- `rag/...` and `ll-finetuning/rag/...` are the same files, so never apply an edit twice.

### Two planning front-ends, one gated executor
- **Assistant mode (default):** `core/assistant_loop.py`. The model reasons in free text, and tool calls are extracted forgivingly. The operator steers with `/run`, `/auto`, `/manual`, `/hunt`, `/confirm` and similar. It starts manual when an operator is attached and autonomous when headless.
- **Legacy planner (`--legacy-planner`):** `core/ai_planner.py` driven by `BaseAgent.run_autonomous()`. It emits strict JSON, one action per step, and keeps the suspicion-before-firing gate that assistant mode relaxes by explicit operator authorization.

Both send every action through `CommandExecutor.execute_action()`: registry and typed-param validation, scope, policy, retry budget, argv build (no shell), risk-tier approval, then execution behind `core/egress_proxy.py`. New features, including GUI ones, must use this path and never call a runner directly.

Risk tiers: 0 is observational and automatic; 1 is sensitive or high-volume and automatic only on labs; 2 is dangerous and needs human approval everywhere, unless a lab run opts in with `PENTEST_LAB_AUTO_APPROVE_DANGEROUS=1` or `PENTEST_LAB_AUTO_APPROVE=1`. Unclassifiable actions fall to Tier 2. `run_target.py` exits if either flag, or `PENTEST_TARGET_KIND=lab`, is set.

### Evidence and confirmation
`core/investigation.py` (`EvidenceStore`) enforces Observation → Hypothesis → Validation → Finding. A finding's strength is `proven`, `lead` or `milestone`, and completion requires at least one `proven`. `BaseAgent._confirmation_strength()` decides it for both front-ends: engine verdicts are trusted, while model-authored probes (`self_script`, `nuclei_template`) need concrete corroborating content, never a bare response diff. **Execution-class rule (OB-4):** for a model-authored **execution-class** claim (the XSS family — `_EXECUTION_VULN_CLASSES`), concrete-sounding prose is not enough — it must be corroborated by a real engine execution verdict for the **same endpoint** (`browser_exec` / OOB, read from `execution_history`, never from the finding's own text). If an execution engine ran that endpoint and returned `confirmed:false`, or no engine verdict is on record, the claim is demoted to `lead`. This closes a live false positive where the model fabricated a `{marker_seen:true}` object in its own turn text while the real `browser_exec` reported the payload did not execute. Callers pass `execution_history=`/`target=` (assistant-mode `record_finding` does; engine-authored findings and non-execution classes are unaffected).

### Adding a detection action
Action definitions and builders live in `agents/common/*_authoring.py`; the subprocess runners that compute the verdict live in `core/tools/`. For `bug_bounty`, a new action must be wired in all of these places:
1. `registry.register(DEFN, builder)` in **both** `agents/bug_bounty/actions.py` (whole-domain) and `agents/bug_bounty/single_host_mode.py` (used when `Scope.single_host_only` is set, as the lab harness, `run_target.py` and the GUI do), plus the latter's action-to-phase map. Omitting the builder makes the executor reject every call.
2. The dispatch in `agents/bug_bounty/fact_extractors.py::extract_facts`.
3. `DYNAMIC_PROBE_ACTIONS` in `core/action_contract.py`, if retries should be budgeted per endpoint rather than globally.

### GUI
`gui/session.py` holds the logic and is tested without FastAPI. `gui/server.py` is a thin REST/WebSocket layer, and `gui/static/index.html` is a single page with no build step. Approval, traffic and process-kill hooks are callbacks injected into `CommandExecutor`.

## LLM backend
Chosen by environment variables in `ll-finetuning/rag/core/services/llm_service.py`, in this order:
1. **OpenRouter**, if `OPENROUTER_API_KEY` is set (`OPENROUTER_MODEL` is then required). `LLM_BACKEND=ollama` skips it.
2. **Ollama**, if `OLLAMA_BASE_URL` is set (`OLLAMA_MODEL` picks the model). From WSL, use the Windows host's gateway IP, not localhost.
3. **Local transformers**: GPU if CUDA is available, otherwise CPU `flan-t5-large`, whose assessment results are meaningless.

Check the `[+] LLMService ready (...)` startup line before trusting a run. The service is cached, so call `reset_llm_service()` after changing these variables in-process.
