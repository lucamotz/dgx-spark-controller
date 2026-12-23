# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Bounded, unauthenticated network probes of one host.

Every probe has a hard deadline and a byte cap, except ``reverse_dns_lookup``: the
system resolver takes no timeout, so the caller must bound the wait. A failure
reads as "nothing found" and never raises. Results are untrusted, raw data.
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import time
from typing import Any
from urllib.parse import urlsplit

BANNER_MAX_BYTES = 256
HTTP_MAX_BODY_BYTES = 64 * 1024
HTTP_MAX_HEADER_BYTES = 8 * 1024
_STATUS_LINE_RE = re.compile(rb"HTTP/1\.[01] (\d{3})(?: [^\r\n]*)?")


def tcp_connect(address: str, port: int, timeout: float) -> bool:
    try:
        with socket.create_connection((address, port), timeout=timeout):
            return True
    except OSError:
        return False


def read_ssh_banner(address: str, port: int, timeout: float) -> str | None:
    """Read one line or ``BANNER_MAX_BYTES`` of the raw SSH identification.

    Nothing is sent; the connection is closed before key exchange.
    """
    deadline = time.monotonic() + timeout
    buffer = b""
    try:
        with socket.create_connection((address, port), timeout=timeout) as conn:
            while len(buffer) < BANNER_MAX_BYTES and b"\n" not in buffer:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                conn.settimeout(remaining)
                chunk = conn.recv(BANNER_MAX_BYTES - len(buffer))
                if not chunk:
                    break
                buffer += chunk
    except OSError:
        pass
    return buffer.decode("latin-1") if buffer else None


def reverse_dns_lookup(address: str) -> str | None:
    """Return the PTR name from the system resolver, None without one."""
    try:
        name = socket.gethostbyaddr(address)[0]
    except (OSError, UnicodeError):
        return None
    return name if name and name != address else None


def _header_value(head: bytes, wanted: bytes) -> bytes | None:
    for line in head.split(b"\r\n")[1:]:
        key, _, value = line.partition(b":")
        if key.strip().lower() == wanted:
            return value.strip()
    return None


def _response_complete(buffer: bytes) -> bool:
    head, separator, body = buffer.partition(b"\r\n\r\n")
    if not separator:
        return False
    length = _header_value(head, b"content-length")
    if length is not None:
        return length.isdigit() and len(body) >= int(length)
    encoding = _header_value(head, b"transfer-encoding") or b""
    return b"chunked" in encoding.lower() and body.endswith(b"0\r\n\r\n")


def _decode_chunked(body: bytes) -> bytes | None:
    result = bytearray()
    position = 0
    while True:
        line_end = body.find(b"\r\n", position)
        if line_end < 0:
            return None
        size_text = body[position:line_end].split(b";", 1)[0].strip()
        try:
            size = int(size_text, 16)
        except ValueError:
            return None
        position = line_end + 2
        if size == 0:
            return bytes(result)
        if size < 0 or position + size + 2 > len(body):
            return None
        result += body[position : position + size]
        position += size + 2
        if len(result) > HTTP_MAX_BODY_BYTES:
            return None


def _read_response(host: str, port: int, target: str, timeout: float) -> bytes:
    deadline = time.monotonic() + timeout
    request = (
        f"GET {target} HTTP/1.0\r\nHost: {host}:{port}\r\n"
        "Accept: application/json\r\nUser-Agent: dgx-spark-controller-discovery\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii")
    limit = HTTP_MAX_BODY_BYTES + HTTP_MAX_HEADER_BYTES
    buffer = bytearray()
    with socket.create_connection((host, port), timeout=timeout) as conn:
        conn.settimeout(max(0.001, deadline - time.monotonic()))
        conn.sendall(request)
        while not _response_complete(bytes(buffer)):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("HTTP probe deadline exceeded")
            conn.settimeout(remaining)
            chunk = conn.recv(16 * 1024)
            if not chunk:
                break
            buffer += chunk
            if len(buffer) > limit:
                raise ValueError("HTTP response exceeds the size cap")
    return bytes(buffer)


def _http_get_body(host: str, port: int, target: str, timeout: float) -> bytes | None:
    """Return the body of a 200 response from a bounded HTTP/1.0 GET.

    A raw socket is used instead of ``urllib`` so proxy environment variables
    never route LAN probes elsewhere and a slow-drip server cannot hold a worker
    past one overall deadline.
    """
    try:
        raw = _read_response(host, port, target, timeout)
    except (OSError, ValueError):
        return None
    head, separator, body = raw.partition(b"\r\n\r\n")
    status = _STATUS_LINE_RE.fullmatch(head.split(b"\r\n", 1)[0])
    if not separator or len(head) > HTTP_MAX_HEADER_BYTES or status is None:
        return None
    if status.group(1) != b"200":
        return None
    encoding = _header_value(head, b"transfer-encoding") or b""
    length = _header_value(head, b"content-length")
    if b"chunked" in encoding.lower():
        return _decode_chunked(body)
    if length is not None:
        if not length.isdigit() or len(body) < int(length):
            return None
        body = body[: int(length)]
    return body if len(body) <= HTTP_MAX_BODY_BYTES else None


def fetch_json(url: str, timeout: float) -> Any:
    """Return the JSON document at ``http://<IP literal>:<port>/<path>``, or None.

    Host names are refused so the probe never triggers a DNS lookup.
    """
    parts = urlsplit(url)
    try:
        port = parts.port
        ipaddress.ip_address(parts.hostname or "")
    except ValueError:
        return None
    if parts.scheme != "http" or parts.hostname is None or port is None:
        return None
    target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    if any(not 0x21 <= ord(char) <= 0x7E for char in target):
        return None
    body = _http_get_body(parts.hostname, port, target, timeout)
    if body is None:
        return None
    try:
        return json.loads(body.decode("utf-8"))
    # ValueError covers UnicodeDecodeError and JSONDecodeError; deep nesting
    # raises RecursionError.
    except (ValueError, RecursionError):
        return None
