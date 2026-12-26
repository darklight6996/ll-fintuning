"""
gui/server.py

GUI Phase 1 cockpit -- FastAPI backend wrapping the assistant-mode hunt as a
managed, observable session (gui/session.py), plus a single-page vanilla-JS
frontend served from gui/static/.

FastAPI is an OPTIONAL dependency (pure-Python repo, no npm). The backend LOGIC
lives in gui/session.py and is unit-tested without the web stack; this module is
the thin REST+WebSocket presentation layer. Run it with:

    pip install fastapi "uvicorn[standard]"
    python gui/server.py            # or: uvicorn gui.server:app --port 8787

SAFETY UNCHANGED: every action still routes through the gated CommandExecutor
(Scope + egress allowlist + sandbox); a real-target Tier-2 action flows through
the in-GUI approval modal; keys are never logged or committed.
"""

import asyncio
import json
import os
import sys
import threading
import queue
from pathlib import Path
from typing import Any, Dict, Optional

# `python gui/server.py` puts gui/ (not the repo root) on sys.path, so the lazy
# `core.*` / `gui.*` imports below would fail once a hunt starts.
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_STATIC = Path(__file__).resolve().parent / "static"


def build_scope(target: str, engagement: str):
    """Build the scope-locked Scope for a GUI hunt. BUG 8b: a REAL engagement
    defaults stealth=True + allow_scanners=False (matching run_target.py); a LAB may
    run loud (fake data). Shared by start() and resume() so both stay consistent."""
    from core.scope import Scope
    from urllib.parse import urlparse
    lab = (engagement or "lab") == "lab"
    host = urlparse(target if "://" in target else "https://" + target).hostname or target
    return Scope(target=target, in_scope=[host], active_testing_allowed=True,
                 active_network_allowed=True, single_host_only=True,
                 engagement_kind=("lab" if lab else "real"),
                 stealth=(False if lab else True), allow_scanners=(True if lab else False),
                 authorization_ref=f"GUI:{host}")

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    _HAVE_FASTAPI = True
except Exception:  # pragma: no cover - optional dep
    _HAVE_FASTAPI = False


# --- the managed hunt (one active session for Phase 1) --------------------

class _Cockpit:
    def __init__(self):
        self.session = None            # gui.session.GuiSession
        self.loop_thread: Optional[threading.Thread] = None
        self.agent = None
        self.executor = None
        self.cmd_queue: "queue.Queue[str]" = queue.Queue()
        self.config: Dict[str, Any] = {
            "backend": "openrouter", "model": os.environ.get("OPENROUTER_MODEL", ""),
            "engagement": "lab", "max_steps": 25, "start_mode": "manual",
            "rate_limit_policy": "pause",
        }
        self._load_persisted_key()      # BUG 6: survive a restart

    def _load_persisted_key(self) -> None:
        """Load the OpenRouter key from keyring, else the git-ignored gui/.env, into
        the environment on startup -- so a FastAPI restart doesn't lose it. Never logged."""
        if os.environ.get("OPENROUTER_API_KEY"):
            return
        try:
            import keyring  # type: ignore
            k = keyring.get_password("ll-fintuning-gui", "OPENROUTER_API_KEY")
            if k:
                os.environ["OPENROUTER_API_KEY"] = k
                return
        except Exception:
            pass
        env_path = _STATIC.parent / ".env"
        try:
            if env_path.exists():
                for line in env_path.read_text(encoding="utf-8").splitlines():
                    if line.startswith("OPENROUTER_API_KEY=") and "=" in line:
                        os.environ.setdefault("OPENROUTER_API_KEY", line.split("=", 1)[1].strip())
        except Exception:
            pass

    def set_config(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        # The API key is applied to the environment, NEVER stored in config / logged.
        key = cfg.pop("openrouter_key", None)
        if key:
            os.environ["OPENROUTER_API_KEY"] = str(key)
            self._persist_key_env(str(key))
        for k in ("backend", "model", "engagement", "max_steps", "start_mode", "rate_limit_policy", "ollama_model"):
            if k in cfg:
                self.config[k] = cfg[k]
        if self.config.get("backend") == "openrouter":
            os.environ["LLM_BACKEND"] = "openrouter"
            if self.config.get("model"):
                os.environ["OPENROUTER_MODEL"] = str(self.config["model"])
        elif self.config.get("backend") == "ollama":
            os.environ["LLM_BACKEND"] = "ollama"
            if self.config.get("ollama_model"):
                os.environ["OLLAMA_MODEL"] = str(self.config["ollama_model"])
            elif self.config.get("model"):
                os.environ["OLLAMA_MODEL"] = str(self.config["model"])
        # BUG 6: invalidate the cached LLMService so the new provider/model/key takes
        # effect on the next Start instead of reusing the first run's cached model.
        try:
            from core.services.llm_service import reset_llm_service
            reset_llm_service()
        except Exception:
            pass
        return self.masked_config()

    @staticmethod
    def _persist_key_env(key: str) -> None:
        """Store the key in a git-ignored gui/.env (keyring if available), never committed."""
        try:
            import keyring  # type: ignore
            keyring.set_password("ll-fintuning-gui", "OPENROUTER_API_KEY", key)
            return
        except Exception:
            pass
        env_path = _STATIC.parent / ".env"
        try:
            env_path.write_text(f"OPENROUTER_API_KEY={key}\n", encoding="utf-8")
        except Exception:
            pass

    def masked_config(self) -> Dict[str, Any]:
        k = os.environ.get("OPENROUTER_API_KEY", "")
        masked = (k[:6] + "…" + k[-4:]) if len(k) > 12 else ("set" if k else "")
        return {**self.config, "openrouter_key_masked": masked}

    def _start_loop_thread(self, target: str, gs: Any, agent: Any, evidence: Any,
                           start_mode: Optional[str] = None) -> None:
        """Start (or restart on resume) the AssistantLoop background thread."""
        from core.assistant_loop import AssistantLoop
        from core.chat_assistant import ChatAssistant
        try:
            from core.technique_advisor import get_technique_advisor
            advisor = get_technique_advisor()
        except Exception:
            advisor = None

        class _EmittingChat(ChatAssistant):
            def generate_raw(self, *a, **k):
                try:
                    out = super().generate_raw(*a, **k)
                except Exception as exc:
                    decision = gs.handle_llm_error(exc)
                    if decision is None:
                        raise
                    if decision == "switch_ollama":
                        os.environ["LLM_BACKEND"] = "ollama"
                        from core.services.llm_service import reset_llm_service
                        reset_llm_service()
                        self._router = None
                    return ""
                try:
                    router = self._get_llm_router()
                    gs.emit_reasoning(getattr(router, "last_reasoning", None))
                    usage = getattr(router, "last_usage", None)
                    if usage:
                        gs._emit("usage", tokens=usage.get("total_tokens"), cost=usage.get("cost"),
                                 prompt=usage.get("prompt_tokens"), completion=usage.get("completion_tokens"))
                except Exception:
                    pass
                gs.emit_content(out)
                return out

        _STOP_SENTINEL = "__GUI_STOP__"
        self._stop_sentinel = _STOP_SENTINEL
        cmd_q = self.cmd_queue

        def _operator_io(prompt_text: str):
            gs._emit("prompt", text=prompt_text)
            try:
                reply = cmd_q.get(timeout=float(self.config.get("operator_timeout", 300)))
            except queue.Empty:
                return None
            return "/stop" if reply == _STOP_SENTINEL else reply

        loop = AssistantLoop(agent=agent, registry=agent.get_action_registry(),
                             chat_assistant=_EmittingChat(role="planner"), advisor=advisor,
                             max_steps=int(self.config.get("max_steps", 25)),
                             operator_io=_operator_io,
                             start_mode=start_mode or self.config.get("start_mode", "manual"),
                             evidence_store=evidence, event_emitter=gs._emit,
                             stop_check=lambda: gs.stopped,
                             stop_on_first_proven=(self.config.get("engagement", "lab") == "lab"))

        def _run():
            try:
                result = loop.run(target)
                gs.ingest_result(result)
                gs.emit_finding(result={k: v for k, v in result.items() if k != "transcript"})
                gs._emit("done", result={k: v for k, v in result.items() if k != "transcript"})
                if gs.session_id:
                    gs.save(gs.session_id)
            except Exception as exc:
                gs._emit("error", error=f"{type(exc).__name__}: {exc}")

        self.loop_thread = threading.Thread(target=_run, daemon=True)
        self.loop_thread.start()

    def is_running(self) -> bool:
        return bool(self.loop_thread is not None and self.loop_thread.is_alive())

    def start(self, target: str) -> Dict[str, Any]:
        from core.investigation import EvidenceStore
        from core.session_manager import SessionManager
        from agents.bug_bounty.agent import BugBountyAgent
        from gui.session import GuiSession

        # Fix #10: stop any prior live hunt and allocate a fresh cmd_queue so
        # overlapping threads never compete on stale commands.
        if self.loop_thread is not None and self.loop_thread.is_alive():
            if self.session is not None:
                self.session.stop()
            try:
                self.cmd_queue.put(getattr(self, "_stop_sentinel", "__GUI_STOP__"))
            except Exception:
                pass
            self.loop_thread.join(timeout=2.0)
        self.cmd_queue = queue.Queue()

        scope = build_scope(target, self.config.get("engagement", "lab"))
        evidence = EvidenceStore()
        gs = GuiSession(evidence_store=evidence,
                        config={"rate_limit_policy": self.config.get("rate_limit_policy", "pause")})
        self.session = gs
        self.agent = BugBountyAgent(scope=scope, mode="automated", session_manager=SessionManager())
        self.executor = self.agent.executor
        self.executor.approval_callback = gs.approval_callback
        self.executor.traffic_callback = gs.traffic_callback
        self.executor.process_callback = gs.register_process
        gs.bind(self.agent, self.agent.get_action_registry(), target=target)
        gs.target = target
        gs.session_id = self.agent.session_mgr.active_session_name or None

        self._start_loop_thread(target, gs, self.agent, evidence)
        return {"started": True, "target": target, "engagement": scope.engagement_kind,
                "loop_running": self.is_running()}

    def egress_stats(self) -> Dict[str, Any]:
        px = getattr(self.executor, "_last_proxy", None) if self.executor else None
        stats = {}
        if px is not None:
            try:
                stats = px.stats()
            except Exception:
                stats = {}
        # BUG 5: traffic ACCUMULATES on the session across every (ephemeral) proxy,
        # never overwritten per-action.
        traffic = self.session.recent_traffic(300) if self.session else []
        return {"stats": stats, "traffic": traffic, "loop_running": self.is_running()}


COCKPIT = _Cockpit()


def _build_app():
    app = FastAPI(title="ll-fintuning cockpit (GUI Phase 1)")

    @app.get("/", response_class=HTMLResponse)
    def index():
        idx = _STATIC / "index.html"
        return HTMLResponse(idx.read_text(encoding="utf-8")) if idx.exists() else HTMLResponse("<h1>cockpit</h1>")

    @app.post("/api/config")
    async def api_config(cfg: Dict[str, Any]):
        return JSONResponse(COCKPIT.set_config(dict(cfg)))

    @app.get("/api/config")
    def api_get_config():
        return JSONResponse(COCKPIT.masked_config())

    @app.post("/api/start")
    async def api_start(body: Dict[str, Any]):
        return JSONResponse(COCKPIT.start(str(body.get("target", "")).strip()))

    @app.post("/api/command")
    async def api_command(body: Dict[str, Any]):
        COCKPIT.cmd_queue.put(str(body.get("text", "")))
        return JSONResponse({"queued": True})

    @app.post("/api/approve")
    async def api_approve(body: Dict[str, Any]):
        if COCKPIT.session is None:
            return JSONResponse({"ok": False}, status_code=409)
        ok = COCKPIT.session.resolve_approval(body.get("req_id", ""), body.get("decision", "reject"),
                                              argv=body.get("argv"))
        return JSONResponse({"ok": ok})

    @app.post("/api/stop")
    async def api_stop():
        if COCKPIT.session is None:
            return JSONResponse({"ok": False}, status_code=409)
        # BUG 1: unblock a manual-mode operator_io waiting on the queue, set the
        # stop flag, and kill the active subprocess.
        COCKPIT.cmd_queue.put(getattr(COCKPIT, "_stop_sentinel", "__GUI_STOP__"))
        return JSONResponse(COCKPIT.session.stop())

    @app.get("/api/variables")
    def api_get_vars():
        return JSONResponse(COCKPIT.session.get_variables() if COCKPIT.session else {})

    @app.post("/api/variables")
    async def api_set_vars(body: Dict[str, Any]):
        if COCKPIT.session is None:
            return JSONResponse({"ok": False}, status_code=409)
        try:
            return JSONResponse(COCKPIT.session.set_variable(body.get("name", ""), body.get("value")))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @app.get("/api/egress")
    def api_egress():
        return JSONResponse(COCKPIT.egress_stats())

    # ---- Phase 2: workbench endpoints ----
    @app.get("/api/preflight")
    def api_preflight(live: bool = False):
        gs = COCKPIT.session
        from gui.session import GuiSession as _GS
        return JSONResponse((gs or _GS()).preflight(live=bool(live)))

    @app.get("/api/tools")
    def api_tools():
        # BUG 4: return each registered engine WITH its real parameter schema so the
        # frontend renders per-engine forms (bare {} fails Gate 1). Only genuine
        # ActionDefinitions (oob_client is NOT one -> excluded).
        reg = COCKPIT.session.registry if (COCKPIT.session and COCKPIT.session.registry) else None
        engines = []
        if reg is not None:
            try:
                for item in reg.to_prompt_schema():
                    engines.append({"action_id": item["action_id"],
                                    "params": item.get("parameters_schema", {}),
                                    "required": item.get("required_params", [])})
            except Exception:
                pass
        return JSONResponse({"engines": engines})

    @app.post("/api/run_tool")
    async def api_run_tool(body: Dict[str, Any]):
        if COCKPIT.session is None:
            return JSONResponse({"status": "error", "error": "no session"}, status_code=409)
        # BUG 2: blocking execution off the event loop so WS + the approval modal stay live.
        res = await asyncio.to_thread(COCKPIT.session.run_tool,
                                      str(body.get("tool", "")), body.get("params") or {})
        return JSONResponse(res)

    @app.post("/api/test_payload")
    async def api_test_payload(body: Dict[str, Any]):
        if COCKPIT.session is None:
            return JSONResponse({"status": "error", "error": "no session"}, status_code=409)
        res = await asyncio.to_thread(
            lambda: COCKPIT.session.test_payload(
                tool=body.get("tool"), raw=body.get("raw"), params=body.get("params") or {},
                target=body.get("target")))
        return JSONResponse(res)

    @app.post("/api/replay")
    async def api_replay(body: Dict[str, Any]):
        if COCKPIT.session is None:
            return JSONResponse({"status": "error", "error": "no session"}, status_code=409)
        # BUG 5: replay by seq -> look up the FULL stored entry (headers/body), not a
        # summary row, so the resent request is real.
        entry = body.get("entry") or {}
        if body.get("seq") is not None:
            entry = COCKPIT.session.get_traffic_entry(int(body["seq"])) or entry
        res = await asyncio.to_thread(
            lambda: COCKPIT.session.replay_traffic(entry, body.get("edited_raw")))
        return JSONResponse(res)

    @app.get("/api/traffic/{seq}")
    def api_traffic_entry(seq: int):
        if COCKPIT.session is None:
            return JSONResponse({}, status_code=409)
        entry = COCKPIT.session.get_traffic_entry(int(seq))
        if not entry:
            return JSONResponse({}, status_code=404)
        return JSONResponse({"entry": entry, "raw": COCKPIT.session.traffic_entry_to_raw(entry)})

    @app.get("/api/findings")
    def api_findings():
        return JSONResponse(COCKPIT.session.findings() if COCKPIT.session else {})

    @app.get("/api/export")
    def api_export():
        return JSONResponse(COCKPIT.session.export_report() if COCKPIT.session else {})

    @app.get("/api/sessions")
    def api_sessions():
        from gui.session import GuiSession as _GS
        return JSONResponse({"sessions": _GS.list_sessions()})

    @app.post("/api/save")
    async def api_save(body: Dict[str, Any]):
        if COCKPIT.session is None:
            return JSONResponse({"ok": False}, status_code=409)
        return JSONResponse({"path": COCKPIT.session.save(str(body.get("session_id") or COCKPIT.session.session_id or "gui_session"))})

    @app.post("/api/resume")
    async def api_resume(body: Dict[str, Any]):
        # BUG 8a: resume must REBIND agent + registry and restore findings/evidence,
        # else Tool Palette / Test-My-Payload fail with "no agent bound".
        from core.investigation import EvidenceStore
        from core.scope import Scope
        from core.session_manager import SessionManager
        from agents.bug_bounty.agent import BugBountyAgent
        from gui.session import GuiSession
        from urllib.parse import urlparse
        evidence = EvidenceStore()
        gs = GuiSession(evidence_store=evidence)
        try:
            state = gs.load(str(body.get("session_id", "")))   # restores findings into `evidence`
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        target = gs.target or ""
        restarted_loop = False
        if target:
            if COCKPIT.loop_thread is not None and COCKPIT.loop_thread.is_alive():
                if COCKPIT.session is not None:
                    COCKPIT.session.stop()
                try:
                    COCKPIT.cmd_queue.put(getattr(COCKPIT, "_stop_sentinel", "__GUI_STOP__"))
                except Exception:
                    pass
                COCKPIT.loop_thread.join(timeout=2.0)
            COCKPIT.cmd_queue = queue.Queue()
            scope = build_scope(target, gs.config.get("engagement", "lab"))
            agent = BugBountyAgent(scope=scope, mode="automated", session_manager=SessionManager())
            agent.executor.approval_callback = gs.approval_callback
            agent.executor.traffic_callback = gs.traffic_callback
            agent.executor.process_callback = gs.register_process
            gs.bind(agent, agent.get_action_registry(), target=target)
            COCKPIT.agent = agent
            COCKPIT.executor = agent.executor
            COCKPIT._start_loop_thread(target, gs, agent, evidence, start_mode="manual")
            restarted_loop = True
        COCKPIT.session = gs
        return JSONResponse({"ok": True, "state": {k: v for k, v in state.items() if k != "events"},
                             "rebound": bool(target), "loop_running": restarted_loop})

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        since = 0
        try:
            while True:
                if COCKPIT.session is not None:
                    for ev in COCKPIT.session.get_events(since):
                        since = ev["seq"]
                        await sock.send_text(json.dumps(ev, default=str))
                    await sock.send_text(json.dumps({"type": "egress", **COCKPIT.egress_stats()}, default=str))
                await asyncio.sleep(0.5)
        except WebSocketDisconnect:
            return

    if _STATIC.exists():
        app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")
    return app


app = _build_app() if _HAVE_FASTAPI else None


def main():
    if not _HAVE_FASTAPI:
        print("FastAPI is not installed. Install the cockpit deps:\n"
              "  pip install fastapi \"uvicorn[standard]\"\nthen re-run: python gui/server.py")
        return
    import uvicorn
    uvicorn.run(app, host=os.environ.get("GUI_HOST", "127.0.0.1"), port=int(os.environ.get("GUI_PORT", "8787")))


if __name__ == "__main__":
    main()
