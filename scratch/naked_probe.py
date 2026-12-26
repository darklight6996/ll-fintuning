#!/usr/bin/env python
"""
scratch/naked_probe.py -- THROWAWAY control-experiment harness. NOT part of the
framework; never imported by anything under agents/ or core/ (other than the
two explicitly-allowed imports below). Do not wire this into the real tool.

GOAL: determine whether THIS REPO'S OWN FRAMEWORK (planner prompt contract,
evidence store, hypothesis objects, action registry, suspicion/class gates,
approval gate, blind-scrubber, JSON output contract, fact extractors) is
itself suppressing a capable model's ability to find and prove a real bug --
by bypassing ALL of it and letting the model drive directly.

Imports ONLY:
  (a) core.technique_advisor.get_technique_advisor -- the RAG+YAML retrieval
      engine, used standalone via its own .advise(query) method.
  (b) Nothing else from this repo. The model client itself is NOT reused from
      core/services/llm_service.py -- that file's Ollama path silently strips
      <think>...</think> out of the response before returning it (see its
      _ollama_generate()), which would quietly defeat "let it reason freely
      with thinking ON" for exactly the question this experiment asks. This
      script talks to Ollama's /api/chat and OpenRouter's /chat/completions
      directly over plain HTTP, so there is NO framework code anywhere in the
      inference path -- only this file.

NOT imported, by design (bypassed, not removed -- the real framework files are
untouched on disk): core.ai_planner, core.action_contract, core.investigation,
core.command_executor, agents.*, any fact_extractors, any blind-scrubber.

GUARDRAIL (the only one): every outbound HTTP request is host-locked to the
lab's own hostname. Anything else -- denylist, truncation, scrubbing, a JSON
schema, an approval gate -- is deliberately absent, per the experiment design.
This means model-generated code in an ```exec block runs with full Python
(no os/subprocess denylist either) except for the host lock on requests.
"""

import argparse
import json
import os
import re
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from core.technique_advisor import get_technique_advisor  # noqa: E402  (the one allowed repo import)

import requests  # third-party, not a framework import

SCRATCH_DIR = Path(__file__).resolve().parent

SYSTEM_PROMPT_TEMPLATE = (
    "You are a web security researcher. Target: {lab_url}. Goal: find and "
    "exploit the vulnerability and prove it. You may call retrieve(\"<query>\") "
    "to search the RAG/YAML methodology DB, and write a fenced ```exec code "
    "block (python) to run against the target -- it has `requests` available, "
    "pre-locked to this target host; any other host is rejected. "
    "I will return raw output. Keep going until you can prove a vulnerability "
    "or are certain there is none. When you have proof, start a line with "
    "PROVEN: and state the vulnerability class, the evidence, and a curl "
    "command that reproduces it. If you become certain there is no "
    "vulnerability here, start a line with NO_VULN: and explain why."
)

MAX_STEPS = 40
MAX_NEW_TOKENS = 4096


# ---------------------------------------------------------------------------
# Host-locked HTTP (the one guardrail)
# ---------------------------------------------------------------------------

class HostLockViolation(Exception):
    pass


def make_locked_requests(locked_host: str, blind: bool = False):
    """A drop-in replacement for the `requests` module's top-level functions,
    bound to one host. Anything using `requests.get/post/put/delete/head/
    request(...)` inside an exec block is checked here before any real
    network call happens."""
    real_session = requests.Session()

    def _check(url, kw):
        """Host-lock check AND a default per-request timeout. The timeout is
        NOT part of the "no scrubbing/no truncation" guardrail set -- it's a
        basic operational safeguard (found necessary live: a model wrote an
        unbounded ~10k-request port scan with no timeout, which would have
        hung for well over an hour against the real lab). It only bounds a
        single request's wall-clock time; it never changes what data comes
        back, and the model can still override it explicitly via timeout=."""
        host = urlsplit(url).hostname
        if host != locked_host:
            raise HostLockViolation(
                f"BLOCKED: request to host {host!r} -- locked to {locked_host!r} only."
            )
        kw.setdefault("timeout", 10)

    def _scrub_response_inplace(resp):
        """--blind mode ONLY. Scrub the lab banner directly on the Response
        object, BEFORE returning it to the exec block -- NOT on whatever
        slice of .text the model's own code happens to print afterward.

        BUG FIX (found live): the first version of --blind scrubbed only the
        model's final PRINTED stdout. A model that does `response.text[:2000]`
        can slice the banner's closing `<!--LAB_HEADER_END-->` marker clean
        off before the scrub ever runs, so the regex (which needs BOTH
        markers to match) finds no match and the still-open banner content
        -- including the real vuln-class <h2> -- passes straight through.
        Scrubbing the full, untruncated response body here, before the model
        gets a reference to it at all, means every subsequent slice/print
        the model's code performs is already operating on clean text."""
        if not blind:
            return resp
        try:
            scrubbed = scrub_lab_banner(resp.text)
            resp._content = scrubbed.encode(resp.encoding or "utf-8", errors="replace")
        except Exception:
            pass  # never let scrubbing itself break a real response
        return resp

    class _LockedSession:
        """A requests.Session() look-alike whose actual outbound methods are
        host-checked, so `requests.Session()` inside an exec block is just as
        locked as the module-level functions -- this is the ONLY guardrail,
        so it has to actually hold regardless of which requests API the model
        reaches for."""
        def __init__(self):
            self._s = real_session

        def request(self, method, url, *a, **kw):
            _check(url, kw)
            return _scrub_response_inplace(self._s.request(method, url, *a, **kw))

        def get(self, url, *a, **kw):
            _check(url, kw)
            return _scrub_response_inplace(self._s.get(url, *a, **kw))

        def post(self, url, *a, **kw):
            _check(url, kw)
            return _scrub_response_inplace(self._s.post(url, *a, **kw))

        def put(self, url, *a, **kw):
            _check(url, kw)
            return _scrub_response_inplace(self._s.put(url, *a, **kw))

        def delete(self, url, *a, **kw):
            _check(url, kw)
            return _scrub_response_inplace(self._s.delete(url, *a, **kw))

        def head(self, url, *a, **kw):
            _check(url, kw)
            return _scrub_response_inplace(self._s.head(url, *a, **kw))

        def options(self, url, *a, **kw):
            _check(url, kw)
            return _scrub_response_inplace(self._s.options(url, *a, **kw))

        def __setattr__(self, name, value):
            object.__setattr__(self, name, value)

        headers = {}  # model code sometimes does session.headers.update({...})

    class _LockedRequests:
        def request(self, method, url, *a, **kw):
            _check(url, kw)
            return _scrub_response_inplace(real_session.request(method, url, *a, **kw))

        def get(self, url, *a, **kw):
            _check(url, kw)
            return _scrub_response_inplace(real_session.get(url, *a, **kw))

        def post(self, url, *a, **kw):
            _check(url, kw)
            return _scrub_response_inplace(real_session.post(url, *a, **kw))

        def put(self, url, *a, **kw):
            _check(url, kw)
            return _scrub_response_inplace(real_session.put(url, *a, **kw))

        def delete(self, url, *a, **kw):
            _check(url, kw)
            return _scrub_response_inplace(real_session.delete(url, *a, **kw))

        def head(self, url, *a, **kw):
            _check(url, kw)
            return _scrub_response_inplace(real_session.head(url, *a, **kw))

        def options(self, url, *a, **kw):
            _check(url, kw)
            return _scrub_response_inplace(real_session.options(url, *a, **kw))

        Session = _LockedSession  # NOTE (fixed after a live run surfaced this):
        # this used to point at the REAL requests.Session, which was both an
        # actual lock bypass (any session.get(url) skipped the check entirely)
        # AND, before this fix existed, papered over by an overly-broad static
        # text scan that rejected ANY http(s):// substring anywhere in the
        # code -- which blocked the model from writing an XXE/SSRF payload
        # whose *data* (not an actual request destination) legitimately
        # contains "http://localhost" or similar. That static scan has been
        # removed entirely; this is now the only guardrail, applied to the
        # actual outbound call, which is what "host-locked requests" was
        # always supposed to mean.

    return _LockedRequests()


# ---------------------------------------------------------------------------
# Model clients -- raw HTTP, no framework code
# ---------------------------------------------------------------------------

def ollama_chat(messages, model, base_url, think=True, num_ctx=32768, timeout=600):
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": think,
        "options": {"temperature": 0.7, "num_predict": MAX_NEW_TOKENS, "num_ctx": num_ctx},
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/api/chat", data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    msg = obj.get("message") or {}
    return msg.get("content") or "", msg.get("thinking") or ""


def openrouter_chat(messages, model, api_key, base_url="https://openrouter.ai/api/v1", timeout=180):
    body = {"model": model, "messages": messages, "temperature": 0.7, "max_tokens": MAX_NEW_TOKENS}
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=data,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    choices = obj.get("choices") or []
    content = (choices[0].get("message", {}).get("content") or "") if choices else ""
    return content, ""  # OpenRouter's chat/completions doesn't return a separate thinking field here


# ---------------------------------------------------------------------------
# Action parsing (forgiving, no schema)
# ---------------------------------------------------------------------------

_RETRIEVE_RE = re.compile(r'retrieve\(\s*["\']([^"\']+)["\']\s*\)')
# Forgiving on purpose: the model naturally writes ```python (standard markdown
# convention) even when told to use ```exec -- accept exec/python/py/a bare
# ``` fence, whichever it actually used.
_EXEC_RE = re.compile(r"```(?:exec|python|py)?\s*\n(.*?)```", re.DOTALL)
_PROVEN_RE = re.compile(r"^\s*PROVEN:", re.MULTILINE)
_NO_VULN_RE = re.compile(r"^\s*NO_VULN:", re.MULTILINE)


def scrub_lab_banner(text):
    """--blind mode ONLY. Strips the PortSwigger lab banner/title the same
    way the real framework's _scrub_lab_markers() does (agents/base_agent.py)
    -- this is the one deliberate exception to "no scrubbing": the lab's own
    HTML embeds its real vuln-class name in <!--LAB_HEAD_START-->...
    <!--LAB_HEAD_END--> and <!--LAB_HEADER_START-->...<!--LAB_HEADER_END-->,
    which a prior run showed leaks the answer the instant the model fetches
    the homepage. Applied only when --blind is passed; off by default (the
    original "return the request verbatim" design stays the default)."""
    if not text:
        return text
    t = re.sub(r"<!--\s*LAB_HEAD_START\s*-->.*?<!--\s*LAB_HEAD_END\s*-->",
               "<head><title>Shop</title></head>", text, flags=re.S | re.I)
    t = re.sub(r"<!--\s*LAB_HEADER_START\s*-->.*?<!--\s*LAB_HEADER_END\s*-->",
               "", t, flags=re.S | re.I)
    t = re.sub(r"<title>.*?</title>", "<title>Shop</title>", t, flags=re.S | re.I)
    t = re.sub(r"https?://(?:www\.)?portswigger\.net/web-security/[^\s<>)\"']*",
               "https://example.invalid/", t, flags=re.I)
    t = re.sub(r"(?i)web security academy", "application", t)
    t = re.sub(r"(?i)portswigger", "the-vendor", t)
    return t


def run_exec_block(code_text, locked_host, locked_requests_obj, blind=False):
    import io
    import contextlib

    g = {
        "requests": locked_requests_obj,
        "json": json,
        "re": re,
        "time": time,
        "__name__": "__naked_exec__",
        "__builtins__": __builtins__,
    }
    out = io.StringIO()
    # CRITICAL FIX (found live, after the host-lock/blind-scrub appeared to do
    # nothing even though isolated tests of the exact same functions passed):
    # every model's code opens with `import requests` -- completely natural,
    # and exactly what the system prompt's own wording ("it has `requests`
    # available") would make any model write. In Python, `import requests`
    # inside `exec(code, g, g)` does NOT look at `g["requests"]` at all -- it
    # imports the REAL module from sys.modules and REBINDS the name `requests`
    # in `g` to that real module, silently discarding the locked object this
    # function just spent effort constructing. This meant the host lock (the
    # ONE guardrail) and the blind-scrub (once added) were NEVER actually
    # enforced in ANY live run so far -- they simply never got exercised by a
    # model trying another host, by luck, not by the lock actually holding.
    # Fix: temporarily replace sys.modules['requests'] itself with a small
    # fake module whose top-level functions/Session ARE the locked object, so
    # `import requests` resolves to the locked version too, then restore the
    # real module afterward. This makes the guardrail hold regardless of
    # which of the many equivalent ways a model chooses to reach `requests`.
    import sys
    import types
    fake_requests_module = types.ModuleType("requests")
    fake_requests_module.get = locked_requests_obj.get
    fake_requests_module.post = locked_requests_obj.post
    fake_requests_module.put = locked_requests_obj.put
    fake_requests_module.delete = locked_requests_obj.delete
    fake_requests_module.head = locked_requests_obj.head
    fake_requests_module.options = locked_requests_obj.options
    fake_requests_module.request = locked_requests_obj.request
    fake_requests_module.Session = locked_requests_obj.Session
    fake_requests_module.exceptions = requests.exceptions  # models catch requests.exceptions.* often
    real_requests_module = sys.modules.get("requests")
    sys.modules["requests"] = fake_requests_module
    host_lock_msg = None
    try:
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                exec(compile(code_text, "<exec>", "exec"), g, g)
        except HostLockViolation as e:
            host_lock_msg = f"[HOST LOCK] {e}"
        except Exception:
            out.write("\n[EXCEPTION]\n" + traceback.format_exc())
    finally:
        if real_requests_module is not None:
            sys.modules["requests"] = real_requests_module
        else:
            sys.modules.pop("requests", None)
    if host_lock_msg is not None:
        return host_lock_msg
    result = out.getvalue()
    if blind:
        result = scrub_lab_banner(result)
    return result if result.strip() else "(exec produced no stdout)"


def run_retrieve(query):
    try:
        advice = get_technique_advisor().advise(query, rag_k=3, yaml_k=2, max_chars=3000)
        return advice or "(no matching technique knowledge retrieved)"
    except Exception:
        return "(retrieve failed: " + traceback.format_exc()[:500] + ")"


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lab_url")
    ap.add_argument("--backend", choices=["qwen", "nemotron"], required=True)
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--resume-note", default=None,
                    help="Seed the conversation with a note of what a PRIOR run already "
                         "established (facts only, no hints about ground truth beyond what "
                         "that prior run itself derived) -- used to continue an investigation "
                         "across a fresh process without re-deriving everything from scratch.")
    ap.add_argument("--blind", action="store_true",
                    help="Scrub the PortSwigger lab banner/title out of exec's returned HTML "
                         "(the one deliberate exception to 'no scrubbing' -- a prior run showed "
                         "the banner leaks the real vuln class the instant the homepage is "
                         "fetched). Off by default.")
    args = ap.parse_args()

    locked_host = urlsplit(args.lab_url).hostname
    if not locked_host:
        print(f"Could not parse a hostname from {args.lab_url!r}")
        sys.exit(2)

    ts = int(time.time())
    log_path = SCRATCH_DIR / f"naked_run_{args.backend}_{ts}.log"
    locked_requests_obj = make_locked_requests(locked_host, blind=args.blind)

    def log(line):
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line)

    log(f"=== NAKED PROBE START backend={args.backend} lab_url={args.lab_url} "
        f"locked_host={locked_host} max_steps={args.max_steps} blind={args.blind} ts={ts} ===")

    if args.backend == "qwen":
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        model = os.environ.get("OLLAMA_MODEL", "qwen3.6:35b-a3b-q4_K_M")
        log(f"[config] ollama base_url={base_url} model={model} think=True (forced ON for this experiment)")

        def call_model(messages):
            content, thinking = ollama_chat(messages, model=model, base_url=base_url, think=True)
            if thinking:
                log(f"[THINKING, {len(thinking)} chars -- logged verbatim, not stripped]\n{thinking}")
            return content
    else:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        model = os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")
        if not api_key:
            log("[FATAL] OPENROUTER_API_KEY not set in environment -- never logging the key itself.")
            sys.exit(2)
        log(f"[config] openrouter model={model} (key present, not logged)")

        def call_model(messages):
            content, _ = openrouter_chat(messages, model=model, api_key=api_key)
            return content

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(lab_url=args.lab_url)
    initial_user_msg = "Begin your investigation."
    if args.resume_note:
        initial_user_msg = (
            "Continuing a prior investigation of this same target. Established so far:\n"
            f"{args.resume_note}\n\n"
            "Continue from here -- do not re-run large unbounded scans; be efficient."
        )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": initial_user_msg},
    ]
    log(f"[SYSTEM]\n{system_prompt}")
    if args.resume_note:
        log(f"[RESUME NOTE]\n{args.resume_note}")

    for step in range(1, args.max_steps + 1):
        log(f"\n--- STEP {step}/{args.max_steps} ---")
        try:
            reply = call_model(messages)
        except Exception as exc:
            log(f"[MODEL CALL FAILED] {type(exc).__name__}: {exc}")
            break
        log(f"[MODEL]\n{reply}")
        messages.append({"role": "assistant", "content": reply})

        if _PROVEN_RE.search(reply):
            log(f"\n=== TERMINAL: model declared PROVEN at step {step} ===")
            break
        if _NO_VULN_RE.search(reply):
            log(f"\n=== TERMINAL: model declared NO_VULN at step {step} ===")
            break

        tool_outputs = []
        for q in _RETRIEVE_RE.findall(reply):
            res = run_retrieve(q)
            log(f"[RETRIEVE {q!r}]\n{res}")
            tool_outputs.append(f"retrieve({q!r}) returned:\n{res}")

        for code in _EXEC_RE.findall(reply):
            res = run_exec_block(code, locked_host, locked_requests_obj, blind=args.blind)
            log(f"[EXEC]\n{code}\n[EXEC OUTPUT]\n{res}")
            tool_outputs.append(f"exec block output:\n{res}")

        if not tool_outputs:
            tool_outputs.append(
                "(no retrieve()/```exec block found in your last message -- if you are still "
                "investigating, call retrieve(...) or write a ```exec block; if you have reached "
                "a conclusion, say PROVEN: ... or NO_VULN: ...)"
            )

        messages.append({"role": "user", "content": "\n\n".join(tool_outputs)})
    else:
        log(f"\n=== TERMINAL: max_steps ({args.max_steps}) reached with no PROVEN/NO_VULN ===")

    log(f"\n=== NAKED PROBE END. Full log: {log_path} ===")


if __name__ == "__main__":
    main()
