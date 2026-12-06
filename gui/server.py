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
import threading
import queue
from pathlib import Path
from typing import Any, Dict, Optional

_STATIC = Path(__file__).resolve().parent / "static"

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

    def set_config(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        # The API key is applied to the environment, NEVER stored in config / logged.
        key = cfg.pop("openrouter_key", None)
        if key:
            os.environ["OPENROUTER_API_KEY"] = str(key)
            self._persist_key_env(str(key))
        for k in ("backend", "model", "engagement", "max_steps", "start_mode", "rate_limit_policy", "ollama_model"):
            if k in cfg:
                self.config[k] = cfg[k]
        if self.config.get("backend") == "openrouter" and self.config.get("model"):
            os.environ["OPENROUTER_MODEL"] = str(self.config["model"])
        elif self.config.get("backend") == "ollama" and self.config.get("ollama_model"):
            os.environ["OLLAMA_MODEL"] = str(self.config["ollama_model"])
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

    def start(self, target: str) -> Dict[str, Any]:
        from core.scope import Scope
        from core.investigation import EvidenceStore
        from core.assistant_loop import AssistantLoop
        from core.chat_assistant import ChatAssistant
        from core.session_manager import SessionManager
        from agents.bug_bounty.agent import BugBountyAgent
        from gui.session import GuiSession
        try:
            from core.technique_advisor import get_technique_advisor
            advisor = get_technique_advisor()
        except Exception:
            advisor = None

        lab = self.config.get("engagement", "lab") == "lab"
        from urllib.parse import urlparse
        host = urlparse(target if "://" in target else "https://" + target).hostname or target
        scope = Scope(target=target, in_scope=[host], active_testing_allowed=True,
                      active_network_allowed=True, single_host_only=True,
                      engagement_kind=("lab" if lab else "real"),
                      authorization_ref=f"GUI:{host}")
        evidence = EvidenceStore()
        gs = GuiSession(evidence_store=evidence, config={"rate_limit_policy": self.config.get("rate_limit_policy", "pause")})
        self.session = gs
        self.agent = BugBountyAgent(scope=scope, mode="automated", session_manager=SessionManager())
        self.executor = self.agent.executor
        self.executor.approval_callback = gs.approval_callback      # IN-GUI Tier-2 modal
        self.executor.traffic_callback = gs.traffic_callback         # live traffic inspector

        # Chat that emits reasoning + content to the cockpit.
        class _EmittingChat(ChatAssistant):
            def generate_raw(self, *a, **k):
                out = super().generate_raw(*a, **k)
                try:
                    gs.emit_reasoning(getattr(self._get_llm_router(), "last_reasoning", None))
                except Exception:
                    pass
                gs.emit_content(out)
                return out

        def _operator_io(prompt_text: str):
            gs._emit("prompt", text=prompt_text)
            try:
                return self.cmd_queue.get(timeout=float(self.config.get("operator_timeout", 300)))
            except queue.Empty:
                return None

        loop = AssistantLoop(agent=self.agent, registry=self.agent.get_action_registry(),
                             chat_assistant=_EmittingChat(role="planner"), advisor=advisor,
                             max_steps=int(self.config.get("max_steps", 25)),
                             operator_io=_operator_io,
                             start_mode=self.config.get("start_mode", "manual"))

        def _run():
            try:
                result = loop.run(target)
                gs.emit_finding(result={k: v for k, v in result.items() if k != "transcript"})
                gs._emit("done", result={k: v for k, v in result.items() if k != "transcript"})
            except Exception as exc:
                gs._emit("error", error=f"{type(exc).__name__}: {exc}")

        self.loop_thread = threading.Thread(target=_run, daemon=True)
        self.loop_thread.start()
        return {"started": True, "target": target, "engagement": scope.engagement_kind}

    def egress_stats(self) -> Dict[str, Any]:
        px = getattr(self.executor, "_last_proxy", None) if self.executor else None
        if px is None:
            return {"stats": {}, "traffic": []}
        try:
            return {"stats": px.stats(), "traffic": px.recent_traffic(100)}
        except Exception:
            return {"stats": {}, "traffic": []}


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
