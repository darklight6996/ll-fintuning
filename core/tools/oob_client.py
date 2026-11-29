#!/usr/bin/env python3
"""
core/tools/oob_client.py

D2 -- OUT-OF-BAND (OOB) INTERACTION CLIENT.

The general primitive that lets the framework CONFIRM blind/OOB vulnerabilities
the in-band typed engines cannot: the documented ssrf_probe blind gap (a
connection-timeout difference with no in-band marker is only a `lead`), blind
XXE->SSRF, blind RCE -- anything whose only objective proof is that the TARGET
made an outbound request we can observe.

  request a unique token  ->  inject its callback host into the payload  ->
  poll the OOB service for an interaction attributable to that token.

A DNS or HTTP interaction from the target against the token's host is objective
proof the server reached out: evidence, not a heuristic guess.

CLIENT, NOT A SELF-HOSTED LISTENER (deliberate scoping -- D2 spec):
  This tool does NOT bind or stand up a network listener of its own. It is a
  CLIENT to an EXISTING OOB service (interactsh by default). There is therefore
  no bind-address / public-exposure / stored-callback attack surface of ours to
  secure -- the service we talk to owns all of that.

  * Provider/server are configurable so a self-hosted interactsh or Burp
    Collaborator can be swapped in without code changes:
      PENTEST_OOB_PROVIDER   default "interactsh"
      PENTEST_OOB_SERVER      default a PUBLIC interactsh server
      PENTEST_OOB_TOKEN       optional auth token for a private/self-hosted server
  * LABS: the public service is fine -- lab callback data is fake.
  * REAL TARGETS: the operator SHOULD switch PENTEST_OOB_SERVER to a
    self-hosted/private OOB server so live callback data (which can include real
    internal hostnames / metadata) does not transit a third party. That
    self-hosted catcher is a LATER build; this client already supports pointing
    at it via the env vars above.

EGRESS (E2): the OOB server host must be reachable through the mediated egress
proxy. Register it via the EXISTING allowlist hook -- set PENTEST_OOB_HOST (or
PENTEST_COLLABORATOR_HOST) to the server host (core/egress_proxy.py already reads
these). This client routes its own register/poll HTTP through PENTEST_EGRESS_PROXY
when set. We do NOT otherwise widen the allowlist.

CONFIRMATION (D1/F): a probe that sees an interaction emits a trusted-engine
vuln_signal {confirmed: True} -> PROVEN (upgrading a prior blind LEAD on the same
evidence via EvidenceStore.record_finding's strength-upgrade). No interaction
within the poll timeout -> {confirmed: False, strength: "lead"} -> stays a LEAD
(an honest not-yet-proven, never a false negative dressed as proven).

STORE-MINIMAL: we keep only what confirms (token, interaction protocol,
timestamp, source address) -- never arbitrary callback request bodies.

FAIL-SOFT & VISIBLE: if the provider/crypto/network is unavailable, mint() raises
OOBUnavailable with a reason; callers surface that as a visible lead
("OOB channel unavailable (<reason>)"), distinct from an honest "fired, no
callback" lead. The client never silently pretends a channel exists.
"""

import base64
import json
import os
import secrets
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

_DEFAULT_PROVIDER = "interactsh"
# A public interactsh server. Fine for labs (fake data). Switch to a self-hosted
# server for real targets (see module docstring).
_DEFAULT_PUBLIC_SERVER = "oast.pro"

_ALNUM = "abcdefghijklmnopqrstuvwxyz0123456789"


class OOBUnavailable(Exception):
    """The OOB channel could not be established (no crypto lib, registration
    failed, network blocked, provider disabled). Raised by mint() so a probe can
    emit a VISIBLE 'oob unavailable' lead rather than silently behaving as if the
    channel were up and seeing no callback."""


@dataclass
class OOBToken:
    """A single minted correlation handle. `token` is the unique id used to
    attribute interactions; `host` is the callback hostname to inject into a
    payload; `url` is a convenience http:// URL for that host."""
    token: str
    host: str
    url: str


@dataclass
class OOBInteraction:
    """STORE-MINIMAL record of one observed interaction -- enough to confirm,
    nothing more. No raw request/response body is retained."""
    token: str
    protocol: str      # 'dns' | 'http' | 'smtp' | ...
    timestamp: str
    source: str        # remote address that hit the OOB host


def _rand(n: int) -> str:
    return "".join(secrets.choice(_ALNUM) for _ in range(n))


class InteractshClient:
    """Minimal interactsh protocol client (register / poll / decrypt), with all
    network+crypto isolated behind _register() and _fetch_interactions() so tests
    can mock the service without touching the wire or a real server."""

    def __init__(self, server: Optional[str] = None, auth_token: Optional[str] = None,
                 egress_proxy: Optional[str] = None, poll_timeout: int = 20,
                 poll_interval: float = 2.0, verbose: bool = False) -> None:
        self.server = (server or os.environ.get("PENTEST_OOB_SERVER") or _DEFAULT_PUBLIC_SERVER).strip().rstrip("/")
        self.auth_token = auth_token or os.environ.get("PENTEST_OOB_TOKEN") or ""
        self.egress_proxy = egress_proxy if egress_proxy is not None else os.environ.get("PENTEST_EGRESS_PROXY")
        self.poll_timeout = int(os.environ.get("PENTEST_OOB_POLL_TIMEOUT", poll_timeout))
        self.poll_interval = float(poll_interval)
        self.verbose = verbose

        # Lazily populated on first mint().
        self._correlation_id: Optional[str] = None
        self._secret: Optional[str] = None
        self._priv = None            # RSA private key object
        self._registered = False
        self._minted: Dict[str, OOBToken] = {}
        self._seen: set = set()      # dedup interactions across poll loops
        self.last_error: Optional[str] = None

    # -- public interface -------------------------------------------------

    @property
    def base_url(self) -> str:
        srv = self.server
        return srv if srv.startswith("http://") or srv.startswith("https://") else f"https://{srv}"

    @property
    def server_host(self) -> str:
        """The bare host (for the egress allowlist hook: set PENTEST_OOB_HOST to this)."""
        h = self.server
        for pre in ("https://", "http://"):
            if h.startswith(pre):
                h = h[len(pre):]
        return h.split("/")[0]

    def mint(self) -> OOBToken:
        """Mint a UNIQUE correlation token + callback host. Raises OOBUnavailable
        (with a reason) if the channel cannot be established."""
        if os.environ.get("PENTEST_DISABLE_OOB") == "1":
            raise OOBUnavailable("OOB disabled via PENTEST_DISABLE_OOB=1")
        if not self._registered:
            self._ensure_registered()
        # The interactsh server routes any subdomain whose first 20 chars are the
        # correlation id to this session; the random suffix makes each token's
        # host unique so concurrent probes never cross-attribute.
        suffix = _rand(13)
        label = f"{self._correlation_id}{suffix}"
        host = f"{label}.{self.server_host}"
        tok = OOBToken(token=label, host=host, url=f"http://{host}/")
        self._minted[label] = tok
        return tok

    def poll(self, token: str, timeout: Optional[int] = None,
             interval: Optional[float] = None) -> List[OOBInteraction]:
        """Poll until an interaction attributable to `token` is seen or `timeout`
        elapses. Returns ONLY interactions for this token (strict correlation);
        an empty list means no callback was observed in time (-> a lead)."""
        if not self._registered:
            # Nothing was minted/registered -- nothing can have been observed.
            return []
        deadline = time.time() + (self.poll_timeout if timeout is None else int(timeout))
        step = self.poll_interval if interval is None else float(interval)
        out: List[OOBInteraction] = []
        while True:
            for raw in self._fetch_interactions() or []:
                hit = self._match(token, raw)
                if hit is None:
                    continue
                key = (hit.token, hit.protocol, hit.timestamp, hit.source)
                if key in self._seen:
                    continue
                self._seen.add(key)
                out.append(hit)
            if out or time.time() >= deadline:
                return out
            time.sleep(step)

    # -- correlation (pure; the part that matters for cross-attribution) --

    @staticmethod
    def _match(token: str, raw: Dict[str, Any]) -> Optional[OOBInteraction]:
        """Attribute one raw interaction to `token`, or None. STRICT: the token's
        unique label must appear as the interaction's full/unique id -- a
        different token's interaction is never attributed here."""
        if not token or not isinstance(raw, dict):
            return None
        full = str(raw.get("full-id") or raw.get("fullId") or "")
        uniq = str(raw.get("unique-id") or raw.get("uniqueId") or "")
        # Belongs to this token iff the token's unique label is the interaction's
        # id (either direction of containment covers interactsh's full vs unique id).
        if token == full or token == uniq or token in full or token in uniq:
            return OOBInteraction(
                token=token,
                protocol=str(raw.get("protocol") or "unknown").lower(),
                timestamp=str(raw.get("timestamp") or ""),
                source=str(raw.get("remote-address") or raw.get("remoteAddress") or ""),
            )
        return None

    # -- network + crypto (isolated; mocked in tests) ---------------------

    def _requests(self):
        try:
            import requests  # noqa
            return requests
        except Exception as exc:
            raise OOBUnavailable(f"requests not available: {type(exc).__name__}: {exc}")

    def _proxies(self):
        if self.egress_proxy:
            return {"http": self.egress_proxy, "https": self.egress_proxy}
        return None

    def _ensure_registered(self) -> None:
        """Generate an RSA keypair + correlation id and register with the server.
        Isolated so tests can set _registered/_correlation_id directly and never
        hit the wire. Fail-soft: raises OOBUnavailable with a reason."""
        try:
            from cryptography.hazmat.primitives.asymmetric import rsa
            from cryptography.hazmat.primitives import serialization
        except Exception as exc:
            self.last_error = f"cryptography not available: {type(exc).__name__}: {exc}"
            raise OOBUnavailable(self.last_error)

        provider = (os.environ.get("PENTEST_OOB_PROVIDER") or _DEFAULT_PROVIDER).strip().lower()
        if provider != "interactsh":
            self.last_error = (f"OOB provider {provider!r} not implemented by this client "
                               f"(only 'interactsh'); set PENTEST_OOB_PROVIDER=interactsh "
                               f"or point PENTEST_OOB_SERVER at an interactsh-compatible server.")
            raise OOBUnavailable(self.last_error)

        try:
            self._priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
            pub_pem = self._priv.public_key().public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
            self._correlation_id = _rand(20)
            self._secret = str(uuid.uuid4())
            payload = json.dumps({
                "public-key": base64.b64encode(pub_pem).decode("ascii"),
                "secret-key": self._secret,
                "correlation-id": self._correlation_id,
            }).encode("utf-8")
            requests = self._requests()
            headers = {"Content-Type": "application/json"}
            if self.auth_token:
                headers["Authorization"] = self.auth_token
            resp = requests.post(self.base_url + "/register", data=payload, headers=headers,
                                  timeout=15, proxies=self._proxies())
            if resp.status_code != 200:
                self.last_error = f"register failed: HTTP {resp.status_code}"
                raise OOBUnavailable(self.last_error)
            self._registered = True
            if self.verbose:
                print(f"[oob] registered with {self.server_host} (corr={self._correlation_id})")
        except OOBUnavailable:
            raise
        except Exception as exc:
            self.last_error = f"register error: {type(exc).__name__}: {exc}"
            raise OOBUnavailable(self.last_error)

    def _fetch_interactions(self) -> List[Dict[str, Any]]:
        """One poll round-trip: GET /poll, RSA-decrypt the AES key, AES-CFB-decrypt
        each interaction, return raw interaction dicts. THE mock seam for tests."""
        if not self._registered:
            return []
        try:
            from cryptography.hazmat.primitives.asymmetric import padding
            from cryptography.hazmat.primitives import hashes
            from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
        except Exception as exc:
            self.last_error = f"cryptography not available: {type(exc).__name__}: {exc}"
            return []
        try:
            requests = self._requests()
            headers = {}
            if self.auth_token:
                headers["Authorization"] = self.auth_token
            url = f"{self.base_url}/poll?id={self._correlation_id}&secret={self._secret}"
            resp = requests.get(url, headers=headers, timeout=15, proxies=self._proxies())
            if resp.status_code != 200:
                self.last_error = f"poll failed: HTTP {resp.status_code}"
                return []
            body = resp.json()
        except Exception as exc:
            self.last_error = f"poll error: {type(exc).__name__}: {exc}"
            return []

        data = body.get("data") or []
        enc_aes_key = body.get("aes_key")
        if not data or not enc_aes_key:
            return []
        try:
            aes_key = self._priv.decrypt(
                base64.b64decode(enc_aes_key),
                padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()),
                             algorithm=hashes.SHA256(), label=None),
            )
        except Exception as exc:
            self.last_error = f"aes-key decrypt error: {type(exc).__name__}: {exc}"
            return []

        out: List[Dict[str, Any]] = []
        for item in data:
            try:
                blob = base64.b64decode(item)
                iv, ct = blob[:16], blob[16:]
                dec = Cipher(algorithms.AES(aes_key), modes.CFB(iv)).decryptor()
                plain = dec.update(ct) + dec.finalize()
                obj = json.loads(plain.decode("utf-8", "replace"))
                if isinstance(obj, dict):
                    out.append(obj)
            except Exception as exc:
                self.last_error = f"interaction decrypt error: {type(exc).__name__}: {exc}"
                continue
        return out


# -- provider factory + process singleton ---------------------------------

def _build_client(**kw) -> InteractshClient:
    provider = (os.environ.get("PENTEST_OOB_PROVIDER") or _DEFAULT_PROVIDER).strip().lower()
    # Only interactsh (and interactsh-compatible self-hosted/Collaborator-via-proxy)
    # is implemented today; the provider knob exists so another can be slotted in
    # here later without touching callers.
    if provider not in ("interactsh", ""):
        # Unknown provider: still return the interactsh client, but it will raise a
        # clear OOBUnavailable naming the unsupported provider on first mint().
        pass
    return InteractshClient(**kw)


_CLIENT: Optional[InteractshClient] = None


def get_oob_client(**kw) -> InteractshClient:
    """Process-wide OOB client so one registration/session is shared across the
    probes in a single runner invocation. Pass kwargs (or call reset_oob_client())
    in tests to get a fresh, mockable instance."""
    global _CLIENT
    if kw:
        return _build_client(**kw)
    if _CLIENT is None:
        _CLIENT = _build_client()
    return _CLIENT


def reset_oob_client() -> None:
    global _CLIENT
    _CLIENT = None
