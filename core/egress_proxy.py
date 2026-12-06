"""
core/egress_proxy.py

SINGLE MEDIATED EGRESS BOUNDARY for all model-authored code and typed engines.

Every outbound network connection from sandboxed subprocesses (self_script,
http_probe, ssrf_probe, xxe_probe, race_probe, raw_http, browser_probe,
browser_exec, curl/sqlmap/nuclei/dalfox) is routed through this local
allowlisting forward proxy on 127.0.0.1:<ephemeral_port>.

Enforces:
  1. Destination host allowlist derived ONLY from trusted engagement Scope
     (target, in_scope, out_of_scope, single_host_only) + optional D2
     collaborator host (PENTEST_COLLABORATOR_HOST / PENTEST_OOB_HOST).
     Never trusts model-supplied parameters for allowlist decisions.
  2. Real per-HTTP-request counting against max_requests_per_action and
     global_request_cap (not just subprocess count).
  3. Global rate limit (requests per second, sliding 1s window).
  4. Per-request socket/upstream timeout.
  5. Redirect validation: 3xx Location headers pointing to non-allowlisted
     hosts are blocked (403) before reaching the client.
  6. DESTINATION, NOT CONTENT: filters ONLY where our client connects. Never
     inspects or blocks request bodies or query parameter values (an XXE/SSRF
     payload containing http://169.254.169.254/ POSTed to an allowlisted target
     is ALLOWED).
"""

from __future__ import annotations

import collections
import http.client
import http.server
import ipaddress
import os
import select
import socket
import socketserver
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlsplit


def _extract_host(asset: str) -> str:
    """Extract normalized lowercase hostname (without port or brackets) from a URL/host."""
    s = (asset or "").strip().lower()
    if not s or s in ("local", "localhost"):
        return s
    if "://" in s:
        u = urlsplit(s)
        return (u.hostname or "").lower()
    # Handle host:port or host/path without scheme
    if s.startswith("["):
        end = s.find("]")
        if end != -1:
            return s[1:end].lower()
    host_part = s.split("/")[0]
    if host_part.count(":") == 1:
        host_part = host_part.split(":")[0]
    return host_part.lower()


@dataclass
class EgressPolicy:
    """Trusted egress policy derived from Scope + target_kind + config limits."""

    allowed_hosts: Set[str] = field(default_factory=set)
    out_of_scope: List[str] = field(default_factory=list)
    single_host_only: bool = False
    max_requests_per_action: int = 2000
    global_request_cap: int = 10000
    initial_global_count: int = 0
    rate_limit_rps: float = 100.0
    request_timeout: float = 120.0

    @classmethod
    def from_scope(
        cls,
        scope: Any,
        target_kind: str = "real",
        limits: Optional[Dict[str, Any]] = None,
        initial_global_count: int = 0,
    ) -> "EgressPolicy":
        allowed: Set[str] = set()
        target = getattr(scope, "target", "") or ""
        t_host = _extract_host(str(target))
        if t_host and t_host != "local":
            allowed.add(t_host)

        for ins in getattr(scope, "in_scope", []) or []:
            h = _extract_host(str(ins))
            if h and h != "local":
                allowed.add(h)

        # Optional D2 collaborator / OOB polling host (trusted env config only)
        for env_key in ("PENTEST_COLLABORATOR_HOST", "PENTEST_OOB_HOST"):
            collab = _extract_host(os.environ.get(env_key, ""))
            if collab:
                allowed.add(collab)

        # DC-4 PART 4: auto-allowlist the ACTIVE OOB server host so ssrf_probe --oob
        # / xxe_probe --oob can register+poll WITHOUT a manual PENTEST_OOB_HOST (the
        # client defaults to PENTEST_OOB_SERVER / a public interactsh server). An
        # EXPLICIT PENTEST_OOB_SERVER is honored on ANY engagement (the operator
        # chose it); the PUBLIC default is auto-added only on a LAB (fake callback
        # data). On a REAL target with no explicit server, nothing is added -- the
        # operator must name a trusted OOB server so live callback data never
        # transits a third party (the D2 self-hosted boundary). Only this ONE host
        # is added; everything else stays destination-locked. Honors PENTEST_DISABLE_OOB=1.
        if os.environ.get("PENTEST_DISABLE_OOB") != "1":
            explicit_oob = os.environ.get("PENTEST_OOB_SERVER", "")
            if explicit_oob.strip():
                h = _extract_host(explicit_oob)
                if h:
                    allowed.add(h)
            elif target_kind == "lab":
                try:
                    from core.tools.oob_client import InteractshClient
                    h = (InteractshClient().server_host or "").lower()
                    if h:
                        allowed.add(h)
                except Exception:
                    pass

        oos = [str(x).strip().lower() for x in (getattr(scope, "out_of_scope", []) or []) if str(x).strip()]
        single_host = bool(getattr(scope, "single_host_only", False))

        if limits is None:
            limits = default_egress_limits(target_kind)

        return cls(
            allowed_hosts=allowed,
            out_of_scope=oos,
            single_host_only=single_host,
            max_requests_per_action=int(limits.get("max_requests_per_action", 100)),
            global_request_cap=int(limits.get("global_request_cap", 500)),
            initial_global_count=int(initial_global_count),
            rate_limit_rps=float(limits.get("rate_limit_rps", 10.0)),
            request_timeout=float(limits.get("max_request_timeout", 30.0)),
        )

    def is_host_allowed(self, host: str) -> Tuple[bool, str]:
        """Strictly validate destination host against out_of_scope (deny-wins) and allowed_hosts."""
        h = _extract_host(host)
        if not h:
            return False, "Empty destination host blocked by egress policy."

        # 1. Deny-wins against out_of_scope
        for oos in self.out_of_scope:
            oos_host = _extract_host(oos)
            if not oos_host:
                continue
            if h == oos_host or h.endswith("." + oos_host):
                return False, f"Destination host '{h}' matches out-of-scope boundary '{oos}'."
            try:
                ip_val = ipaddress.ip_address(h)
                if "/" in oos:
                    if ip_val in ipaddress.ip_network(oos, strict=False):
                        return False, f"Destination IP '{h}' falls into out-of-scope network '{oos}'."
                elif ip_val == ipaddress.ip_address(oos_host):
                    return False, f"Destination IP '{h}' matches out-of-scope IP '{oos}'."
            except ValueError:
                pass

        if not self.allowed_hosts:
            return False, f"Destination host '{h}' blocked: no authorized hosts in egress allowlist."

        # 2. Check allowed_hosts
        for allowed in self.allowed_hosts:
            if h == allowed:
                return True, "allowed"
            if not self.single_host_only and h.endswith("." + allowed):
                return True, "allowed"
            # IP / CIDR check
            try:
                ip_val = ipaddress.ip_address(h)
                if "/" in allowed:
                    if ip_val in ipaddress.ip_network(allowed, strict=False):
                        return True, "allowed"
                elif ip_val == ipaddress.ip_address(allowed):
                    return True, "allowed"
            except ValueError:
                pass

        return False, (
            f"Destination host '{h}' is NOT in authorized egress allowlist "
            f"{sorted(self.allowed_hosts)}."
        )


def default_egress_limits(target_kind: str) -> Dict[str, Any]:
    """Config-driven egress limits; real-target caps are tighter than lab caps."""
    def _int(name: str, default: int) -> int:
        try:
            return max(1, int(os.environ.get(name, str(default))))
        except (TypeError, ValueError):
            return default

    def _float(name: str, default: float) -> float:
        try:
            return max(0.1, float(os.environ.get(name, str(default))))
        except (TypeError, ValueError):
            return default

    if target_kind == "lab":
        return {
            "max_requests_per_action": _int("PENTEST_LAB_MAX_REQUESTS_PER_ACTION", 2000),
            "global_request_cap": _int("PENTEST_LAB_GLOBAL_REQUEST_CAP", 10000),
            "max_request_timeout": _int("PENTEST_LAB_MAX_REQUEST_TIMEOUT", 120),
            "rate_limit_rps": _float("PENTEST_LAB_RATE_LIMIT_RPS", 100.0),
        }
    return {
        "max_requests_per_action": _int("PENTEST_REAL_MAX_REQUESTS_PER_ACTION", 100),
        "global_request_cap": _int("PENTEST_REAL_GLOBAL_REQUEST_CAP", 500),
        "max_request_timeout": _int("PENTEST_REAL_MAX_REQUEST_TIMEOUT", 30),
        "rate_limit_rps": _float("PENTEST_REAL_RATE_LIMIT_RPS", 10.0),
    }


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class EgressProxy:
    """Local allowlisting HTTP/HTTPS forward proxy for mediated subprocess egress."""

    def __init__(self, policy: EgressPolicy):
        self.policy = policy
        self._lock = threading.Lock()
        self.action_request_count: int = 0
        self.global_request_count: int = policy.initial_global_count
        self._timestamps: Deque[float] = collections.deque()
        self.blocked_events: List[Dict[str, str]] = []
        self.aborted_reason: Optional[str] = None
        self.aborted_category: Optional[str] = None
        self._server: Optional[_ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.host: str = "127.0.0.1"
        self.port: int = 0
        # GUI Phase 1 -- LIVE TRAFFIC INSPECTOR inside the proxy (NOT the 8 runners).
        # A bounded ring buffer of mediated requests, each tagged with the current
        # turn_id, plus an optional callback the GUI subscribes to for live stream.
        self.traffic: Deque[Dict[str, Any]] = collections.deque(maxlen=int(os.environ.get("PENTEST_TRAFFIC_RING", "500")))
        self.traffic_callback: Optional[Any] = None   # callable(entry: dict) -> None
        self._turn_id: Optional[str] = None
        self._traffic_seq: int = 0

    def set_turn(self, turn_id: Optional[str]) -> None:
        """Tag subsequent recorded traffic with this turn/step id (set by the loop)."""
        self._turn_id = turn_id

    def _record_traffic(self, **fields: Any) -> None:
        """Append one mediated request to the ring buffer + notify the live callback.
        Best-effort: never raises into request handling."""
        try:
            self._traffic_seq += 1
            entry = {"seq": self._traffic_seq, "turn_id": self._turn_id, "ts": time.time()}
            entry.update(fields)
            self.traffic.append(entry)
            cb = self.traffic_callback
            if cb is not None:
                try:
                    cb(entry)
                except Exception:
                    pass
        except Exception:
            pass

    def recent_traffic(self, limit: int = 200) -> List[Dict[str, Any]]:
        return list(self.traffic)[-int(limit):]

    @property
    def proxy_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> "EgressProxy":
        proxy_self = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                # Silence noisy stderr HTTP logs from the local proxy
                return

            def _send_blocked(self, code: int, category: str, message: str) -> None:
                body = message.encode("utf-8", errors="replace")
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("X-Egress-Blocked", category)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                except Exception:
                    pass

            def do_CONNECT(self) -> None:
                # Authority format: host:port
                authority = self.path.strip()
                if authority.startswith("["):
                    end = authority.find("]")
                    host = authority[1:end] if end != -1 else authority
                    rest = authority[end + 1:] if end != -1 else ""
                    port = int(rest.lstrip(":")) if rest.startswith(":") else 443
                elif ":" in authority:
                    host, port_s = authority.rsplit(":", 1)
                    try:
                        port = int(port_s)
                    except ValueError:
                        port = 443
                else:
                    host, port = authority, 443

                ok, reason = proxy_self._authorize_request(host)
                if not ok:
                    code, cat, msg = reason
                    self._send_blocked(code, cat, msg)
                    return

                upstream = None
                try:
                    upstream = socket.create_connection(
                        (host, port),
                        timeout=proxy_self.policy.request_timeout,
                    )
                    upstream.settimeout(proxy_self.policy.request_timeout)
                    self.send_response(200, "Connection Established")
                    self.end_headers()
                    # GUI traffic inspector: CONNECT metadata only (the tunnel is
                    # opaque TLS; we record that a host:port tunnel was opened).
                    proxy_self._record_traffic(kind="connect", method="CONNECT",
                                               url=f"{host}:{port}", host=host, port=port, status=200)
                    self._tunnel(self.connection, upstream, proxy_self.policy.request_timeout)
                except socket.timeout:
                    self._send_blocked(504, "egress_timeout", f"Upstream CONNECT to {host}:{port} timed out.")
                except Exception as exc:
                    self._send_blocked(502, "egress_error", f"Upstream CONNECT to {host}:{port} failed: {exc}")
                finally:
                    if upstream is not None:
                        try:
                            upstream.close()
                        except Exception:
                            pass

            @staticmethod
            def _tunnel(client_sock: socket.socket, upstream_sock: socket.socket, timeout: float) -> None:
                client_sock.setblocking(False)
                upstream_sock.setblocking(False)
                sockets = [client_sock, upstream_sock]
                last_active = time.monotonic()
                while True:
                    rlist, _, elist = select.select(sockets, [], sockets, 0.5)
                    if elist:
                        break
                    if not rlist:
                        if time.monotonic() - last_active > timeout:
                            break
                        continue
                    last_active = time.monotonic()
                    for sock in rlist:
                        other = upstream_sock if sock is client_sock else client_sock
                        try:
                            data = sock.recv(65536)
                        except Exception:
                            return
                        if not data:
                            return
                        try:
                            other.sendall(data)
                        except Exception:
                            return

            def _handle_http(self) -> None:
                # Reconstruct target URL (forward-proxy sends full URL in self.path)
                raw_path = self.path
                if raw_path.startswith(("http://", "https://")):
                    u = urlsplit(raw_path)
                    scheme = u.scheme
                    host = u.hostname or ""
                    port = u.port or (443 if scheme == "https" else 80)
                    path_query = u.path or "/"
                    if u.query:
                        path_query += "?" + u.query
                    full_url = raw_path
                else:
                    host_hdr = self.headers.get("Host", "")
                    host = _extract_host(host_hdr)
                    port = 80
                    if ":" in host_hdr and not host_hdr.startswith("["):
                        try:
                            port = int(host_hdr.rsplit(":", 1)[1])
                        except ValueError:
                            port = 80
                    scheme = "http"
                    path_query = raw_path or "/"
                    full_url = f"{scheme}://{host_hdr}{path_query}"

                ok, reason = proxy_self._authorize_request(host)
                if not ok:
                    code, cat, msg = reason
                    self._send_blocked(code, cat, msg)
                    return

                content_length = int(self.headers.get("Content-Length", "0") or "0")
                body = self.rfile.read(content_length) if content_length > 0 else None

                # Forward headers verbatim (strip hop-by-hop proxy headers only)
                fwd_headers: Dict[str, str] = {}
                for k, v in self.headers.items():
                    kl = k.lower()
                    if kl in ("proxy-connection", "proxy-authorization", "connection", "keep-alive"):
                        continue
                    fwd_headers[k] = v
                fwd_headers["Connection"] = "close"

                conn = None
                try:
                    if scheme == "https":
                        conn = http.client.HTTPSConnection(
                            host, port, timeout=proxy_self.policy.request_timeout
                        )
                    else:
                        conn = http.client.HTTPConnection(
                            host, port, timeout=proxy_self.policy.request_timeout
                        )
                    conn.request(self.command, path_query, body=body, headers=fwd_headers)
                    resp = conn.getresponse()
                    resp_body = resp.read()

                    # GUI live traffic inspector: record this mediated request
                    # (turn-tagged) inside the proxy -- one place, not 8 runners.
                    proxy_self._record_traffic(
                        kind="http", method=self.command, url=full_url, host=host, port=port,
                        req_headers=dict(fwd_headers),
                        req_body=(body[:2000].decode("utf-8", "replace") if body else ""),
                        status=resp.status,
                        resp_headers={hk: hv for hk, hv in resp.getheaders()},
                        resp_body=(resp_body[:4000].decode("utf-8", "replace") if resp_body else ""),
                    )

                    # Redirect validation against allowlist (blocks 3xx to foreign hosts)
                    if resp.status in (301, 302, 303, 307, 308):
                        loc = resp.getheader("Location")
                        if loc:
                            resolved_loc = urljoin(full_url, loc)
                            loc_host = urlsplit(resolved_loc).hostname or ""
                            if loc_host:
                                loc_ok, loc_reason = proxy_self.policy.is_host_allowed(loc_host)
                                if not loc_ok:
                                    proxy_self._record_block("redirect_out_of_scope", loc_host, loc_reason)
                                    self._send_blocked(
                                        403,
                                        "redirect_out_of_scope",
                                        f"Egress boundary blocked redirect to non-allowlisted host "
                                        f"'{loc_host}': {loc_reason}",
                                    )
                                    return

                    self.send_response(resp.status, resp.reason)
                    for hk, hv in resp.getheaders():
                        hkl = hk.lower()
                        if hkl in ("transfer-encoding", "connection", "keep-alive"):
                            continue
                        self.send_header(hk, hv)
                    self.send_header("Content-Length", str(len(resp_body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if resp_body and self.command != "HEAD":
                        self.wfile.write(resp_body)
                except (socket.timeout, TimeoutError):
                    self._send_blocked(
                        504,
                        "egress_timeout",
                        f"Upstream request to {host}:{port} timed out after "
                        f"{proxy_self.policy.request_timeout}s.",
                    )
                except Exception as exc:
                    self._send_blocked(502, "egress_error", f"Upstream request failed: {exc}")
                finally:
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass

            def do_GET(self) -> None: self._handle_http()
            def do_POST(self) -> None: self._handle_http()
            def do_PUT(self) -> None: self._handle_http()
            def do_DELETE(self) -> None: self._handle_http()
            def do_HEAD(self) -> None: self._handle_http()
            def do_OPTIONS(self) -> None: self._handle_http()
            def do_PATCH(self) -> None: self._handle_http()

        self._server = _ThreadingHTTPServer((self.host, 0), _Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def _record_block(self, category: str, destination: str, reason: str) -> None:
        with self._lock:
            self.blocked_events.append({
                "category": category,
                "destination": destination,
                "reason": reason,
            })

    def _authorize_request(self, host: str) -> Tuple[bool, Optional[Tuple[int, str, str]]]:
        """Check destination allowlist, blast-radius cap, and global rate limit atomically."""
        allowed, allow_reason = self.policy.is_host_allowed(host)
        if not allowed:
            self._record_block("scope_escape_blocked", host, allow_reason)
            return False, (403, "scope_escape_blocked", f"Egress boundary blocked: {allow_reason}")

        now = time.monotonic()
        with self._lock:
            # 1. Per-action request cap
            if self.action_request_count >= self.policy.max_requests_per_action:
                msg = (
                    f"Blast-radius cap exceeded: action issued > "
                    f"max_requests_per_action={self.policy.max_requests_per_action} HTTP requests."
                )
                self.aborted_category = "blast_radius_exceeded"
                self.aborted_reason = msg
                self.blocked_events.append({
                    "category": "blast_radius_exceeded",
                    "destination": host,
                    "reason": msg,
                })
                return False, (429, "blast_radius_exceeded", msg)

            # 2. Global request cap
            if self.global_request_count >= self.policy.global_request_cap:
                msg = (
                    f"Blast-radius cap exceeded: global_request_cap="
                    f"{self.policy.global_request_cap} HTTP requests exceeded."
                )
                self.aborted_category = "blast_radius_exceeded"
                self.aborted_reason = msg
                self.blocked_events.append({
                    "category": "blast_radius_exceeded",
                    "destination": host,
                    "reason": msg,
                })
                return False, (429, "blast_radius_exceeded", msg)

            # 3. Global rate limit (sliding 1.0-second window)
            while self._timestamps and self._timestamps[0] < now - 1.0:
                self._timestamps.popleft()
            max_rps = max(1, int(self.policy.rate_limit_rps))
            if len(self._timestamps) >= max_rps:
                msg = (
                    f"Global rate limit exceeded: {len(self._timestamps)}/{max_rps} "
                    f"HTTP requests within 1.0s window."
                )
                self.aborted_category = "rate_limit_exceeded"
                self.aborted_reason = msg
                self.blocked_events.append({
                    "category": "rate_limit_exceeded",
                    "destination": host,
                    "reason": msg,
                })
                return False, (429, "rate_limit_exceeded", msg)

            # Authorized: commit counters
            self.action_request_count += 1
            self.global_request_count += 1
            self._timestamps.append(now)

        return True, None

    def env_vars(self) -> Dict[str, str]:
        """Environment variables to force subprocess traffic through this proxy.

        PER-CONSUMER ROUTING GUARANTEE (E2):
          * Python `requests` (ssrf_probe, race_probe) and `urllib` (http_probe)
            honor HTTP_PROXY/HTTPS_PROXY/ALL_PROXY by default -> fully routed, with
            per-HTTP-request counting for plain HTTP (HTTPS is a CONNECT tunnel, so
            the proxy allowlists the host but counts one CONNECT, not each inner
            request -- the weaker-but-still-scope-enforced HTTPS guarantee).
          * self_script (script_runner) and raw_http read PENTEST_EGRESS_PROXY_*
            explicitly and block direct/proxy-bypass sockets -> fully routed.
          * Chromium (browser_probe, browser_exec) ignores these env vars, so those
            runners read PENTEST_EGRESS_PROXY and pass proxy={"server": ...} to
            Playwright launch() explicitly -> routed.
          * External binaries: curl / wget / nuclei honor HTTP(S)_PROXY -> routed
            (host allowlist + CONNECT-level counting for TLS). sqlmap does NOT honor
            HTTP_PROXY (needs its own --proxy flag) -- a KNOWN WEAKER GUARANTEE: a
            sqlmap invocation is not forced through this proxy by env alone; it is
            still bounded by scope-gate + stealth + the subprocess timeout, but its
            individual requests are not host-allowlisted here. Documented, not
            silently assumed routed.
        """
        url = self.proxy_url
        return {
            "HTTP_PROXY": url,
            "HTTPS_PROXY": url,
            "http_proxy": url,
            "https_proxy": url,
            "ALL_PROXY": url,
            "all_proxy": url,
            "NO_PROXY": "",
            "no_proxy": "",
            "PENTEST_EGRESS_PROXY": url,
            "PENTEST_EGRESS_PROXY_HOST": self.host,
            "PENTEST_EGRESS_PROXY_PORT": str(self.port),
            "PENTEST_EGRESS_TIMEOUT": str(int(self.policy.request_timeout)),
        }

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "action_request_count": self.action_request_count,
                "global_request_count": self.global_request_count,
                "blocked_events": list(self.blocked_events),
                "aborted_category": self.aborted_category,
                "aborted_reason": self.aborted_reason,
            }

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
            except Exception:
                pass
            try:
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "EgressProxy":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
