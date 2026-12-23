# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Bounded, allowlisted HTTPS fetches for the read-only catalog.

Safety boundary: this is the only catalog module that opens a network
connection, and it sends only ``GET`` requests.

* ``get_json`` contacts only ``https`` URLs on ``ALLOWED_HOSTS`` without userinfo
  or an explicit port. Every redirect target is checked before it is followed,
  and the final URL again.
* Hugging Face redirects some API and ``config.json`` requests to another path on
  ``huggingface.co``; those are followed. Its CDN hosts (``*.hf.co``) are not
  allowed, so a config file stored in LFS fails closed with ``host_not_allowed``.
* ``get_hf_file_prefix`` is the one exception, because the Hub serves weight files
  only from its CDN: it starts on ``huggingface.co``, but redirects may lead to an
  ``hf.co`` subdomain. It never reads more than the requested prefix of at most
  ``MAX_PREFIX_BYTES``, so a weight file is never downloaded.
* ``Authorization`` is dropped on a redirect to another host, so a Hugging Face
  token never reaches the CDN, GitHub or Docker Hub.
* At most ``max_bytes`` of a JSON body are read. ``Accept-Encoding: identity`` is
  sent, so no compressed body is expanded.
* Header values (tokens) never appear in an error message or exception chain.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterator, Mapping
from email.message import Message
from http.client import HTTPMessage
from typing import Any, TypeGuard, TypeVar

from controller.errors import ControllerError

USER_AGENT = "dgx-spark-controller/0.2"
MAX_JSON_DEPTH = 64
ALLOWED_HOSTS = frozenset({"huggingface.co", "api.github.com", "hub.docker.com"})
HF_HOST = "huggingface.co"
DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_BYTES = 8 * 1024 * 1024
# A safetensors header of at most 16 MiB after its 8-byte length field.
MAX_PREFIX_BYTES = 16 * 1024 * 1024 + 8
MAX_REDIRECTS = 5
MAX_URL_LENGTH = 2048

_HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9-]{1,64}$")
_HF_FILE_HOST_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+hf\.co$")
_UPSTREAM_CODE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
_MAX_HEADER_VALUE_LENGTH = 8192
_V = TypeVar("_V")


class CatalogError(ControllerError):
    """A catalog failure; its message never contains header values.

    ``status`` is the upstream HTTP status and ``upstream_code`` a sanitized
    upstream token such as Hugging Face's ``X-Error-Code: GatedRepo``.
    """

    def __init__(
        self,
        code: str,
        message: str,
        remediation: str = "",
        *,
        status: int | None = None,
        upstream_code: str | None = None,
    ) -> None:
        super().__init__(code, message, remediation)
        self.status = status
        self.upstream_code = upstream_code


def _host_not_allowed(message: str) -> CatalogError:
    return CatalogError(
        "host_not_allowed",
        message,
        "The catalog only contacts huggingface.co, api.github.com and "
        "hub.docker.com over HTTPS, and Hugging Face's hf.co file hosts for "
        "safetensors headers.",
    )


def is_hf_file_host(host: str) -> bool:
    """Whether ``host`` may serve a Hugging Face file: the Hub or an hf.co CDN."""
    return host == HF_HOST or _HF_FILE_HOST_RE.fullmatch(host) is not None


def check_url(
    url: Any, allowed: Callable[[str], bool] = ALLOWED_HOSTS.__contains__
) -> urllib.parse.SplitResult:
    """Split ``url`` if it is an HTTPS URL on a host that ``allowed`` accepts.

    Raises:
        CatalogError: ``host_not_allowed``, also for a malformed URL, credentials
            or an explicit port.

    """
    if not isinstance(url, str) or not url or len(url) > MAX_URL_LENGTH:
        raise _host_not_allowed("Catalog URL is missing or too long.")
    if any(ord(char) <= 0x20 or ord(char) == 0x7F for char in url) or "\\" in url:
        raise _host_not_allowed(
            "Catalog URL contains whitespace, control characters or backslashes."
        )
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:  # For example an unclosed bracket in the host.
        raise _host_not_allowed("Catalog URL is malformed.") from None
    if parts.scheme != "https":
        raise _host_not_allowed("Catalog URLs must use https.")
    if "@" in parts.netloc or ":" in parts.netloc:
        raise _host_not_allowed(
            "Catalog URLs must not contain credentials or an explicit port."
        )
    host = parts.hostname
    if host is None or parts.netloc.lower() != host or not allowed(host):
        raise _host_not_allowed("Catalog URL host is not allowlisted.")
    return parts


class AllowlistRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow redirects only to allowlisted HTTPS hosts; drop auth across hosts."""

    max_redirections = MAX_REDIRECTS
    max_repeats = 2

    def __init__(
        self, allowed: Callable[[str], bool] = ALLOWED_HOSTS.__contains__
    ) -> None:
        self._allowed = allowed

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        """Check the target before it is contacted."""
        try:
            target = check_url(newurl, self._allowed)
        except CatalogError:
            fp.close()
            raise
        new_request = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_request is not None:
            source_host = urllib.parse.urlsplit(req.full_url).hostname
            if target.hostname != source_host:
                new_request.remove_header("Authorization")
        return new_request


def build_opener(
    https_handler: urllib.request.BaseHandler | None = None,
    allowed: Callable[[str], bool] = ALLOWED_HOSTS.__contains__,
) -> urllib.request.OpenerDirector:
    """Build an opener without plain-HTTP, FTP, file or data handlers.

    Args:
        https_handler: Replaces the TLS socket layer in offline tests, which keep
            the real redirect and error processing.
        allowed: Host predicate for redirect targets, as for ``check_url``.

    """
    https = https_handler or urllib.request.HTTPSHandler(
        context=ssl.create_default_context()
    )
    opener = urllib.request.OpenerDirector()
    handlers: tuple[urllib.request.BaseHandler, ...] = (
        urllib.request.ProxyHandler(),
        https,
        urllib.request.HTTPDefaultErrorHandler(),
        AllowlistRedirectHandler(allowed),
        urllib.request.HTTPErrorProcessor(),
    )
    for handler in handlers:
        opener.add_handler(handler)
    return opener


def _header(headers: Message, name: str) -> str:
    return (headers.get(name) or "").strip()


def _http_error(exc: urllib.error.HTTPError, host: str) -> CatalogError:
    status = exc.code
    raw_code = _header(exc.headers, "X-Error-Code")
    # GitHub reports an exhausted rate limit as a 403.
    rate_limited = status == 429 or (
        status == 403 and _header(exc.headers, "X-RateLimit-Remaining") == "0"
    )
    with contextlib.suppress(Exception):
        exc.close()
    if rate_limited:
        code = "upstream_rate_limited"
        message = f"{host} rate-limited the catalog request."
        remediation = "Wait a few minutes and retry, or configure an access token."
    elif status in (401, 403):
        code = "upstream_unauthorized"
        message = f"{host} refused the request without valid access (HTTP {status})."
        remediation = (
            "Check that the resource exists and that a permitted access token "
            "is configured."
        )
    elif status == 404:
        code = "not_found"
        message = f"{host} reported that the resource does not exist (HTTP 404)."
        remediation = "Check the name, tag or revision."
    else:
        code = "upstream_unavailable"
        message = f"{host} returned HTTP {status}."
        remediation = "Retry later. The upstream service may be degraded."
    return CatalogError(
        code,
        message,
        remediation,
        status=status,
        upstream_code=raw_code if _UPSTREAM_CODE_RE.fullmatch(raw_code) else None,
    )


def _unavailable(host: str, detail: str) -> CatalogError:
    return CatalogError(
        "upstream_unavailable",
        f"{host} {detail}",
        "Check this Mac's network connection and retry later.",
    )


def _too_large(host: str, max_bytes: int) -> CatalogError:
    return CatalogError(
        "response_too_large",
        f"{host} response exceeds the {max_bytes}-byte catalog limit.",
        "The upstream document is unexpectedly large. Inspect it manually.",
    )


def is_int(value: Any) -> TypeGuard[int]:
    """Whether ``value`` is an ``int`` and not a ``bool``, which subclasses it."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value: Any) -> TypeGuard[int | float]:
    """Whether ``value`` is an ``int`` or ``float`` and not a ``bool``."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def bearer_header(token: Any, *, service: str, env_name: str) -> dict[str, str]:
    """Build an ``Authorization`` header for a well-formed single-line token.

    Raises:
        CatalogError: ``invalid_token``, naming ``service`` and ``env_name`` but
            never the token.

    """
    if (
        not isinstance(token, str)
        or not 1 <= len(token) <= 512
        or any(ord(char) <= 0x20 or ord(char) >= 0x7F for char in token)
    ):
        raise CatalogError(
            "invalid_token",
            f"The configured {service} token is malformed.",
            f"Set {env_name} to a single-line {service} access token.",
        )
    return {"Authorization": f"Bearer {token}"}


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name}")


def _request(url: str, headers: Mapping[str, str] | None) -> urllib.request.Request:
    request = urllib.request.Request(url, method="GET")
    request.add_header("User-Agent", USER_AGENT)
    request.add_header("Accept", "application/json")
    request.add_header("Accept-Encoding", "identity")
    for name, value in (headers or {}).items():
        if not isinstance(name, str) or not _HEADER_NAME_RE.fullmatch(name):
            raise CatalogError("invalid_request", "A request header name is invalid.")
        if (
            not isinstance(value, str)
            or len(value) > _MAX_HEADER_VALUE_LENGTH
            or any(char in value for char in "\r\n\0")
        ):
            raise CatalogError(
                "invalid_request", f"Request header {name!r} has an invalid value."
            )
        request.add_header(name, value)
    return request


def _open(
    opener: Any, request: urllib.request.Request, service: str, timeout: float
) -> Any:
    try:
        return opener.open(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise _http_error(exc, service) from None
    except (OSError, http.client.HTTPException, ValueError) as exc:
        # urllib wraps a timeout while connecting, but not one while waiting.
        cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        detail = (
            "did not respond in time."
            if isinstance(cause, TimeoutError)
            else "could not be reached."
        )
        raise _unavailable(service, detail) from None


@contextlib.contextmanager
def _reading(response: Any, service: str) -> Iterator[None]:
    """Map a failure while reading ``response`` to ``CatalogError``; close it."""
    try:
        yield
    except TimeoutError:
        raise _unavailable(service, "did not finish the response in time.") from None
    except (OSError, http.client.HTTPException, ValueError, AttributeError):
        raise _unavailable(service, "sent an incomplete response.") from None
    finally:
        with contextlib.suppress(Exception):
            response.close()


def _nests_too_deeply(value: Any) -> bool:
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, dict):
            children: Any = item.values()
        elif isinstance(item, list):
            children = item
        else:
            continue
        if depth > MAX_JSON_DEPTH:
            return True
        stack.extend((child, depth + 1) for child in children)
    return False


def get_json(
    url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_MAX_BYTES,
    headers: Mapping[str, str] | None = None,
    opener: Any = None,
) -> Any:
    """GET a URL on ``ALLOWED_HOSTS`` and decode its JSON body.

    ``headers`` may carry ``Authorization``; tests inject ``opener``.

    Raises:
        CatalogError: ``host_not_allowed``, ``invalid_request``,
            ``upstream_unauthorized``, ``not_found``, ``upstream_rate_limited``,
            ``response_too_large`` or ``upstream_unavailable``.
        ValueError: If ``timeout`` or ``max_bytes`` is out of range.

    """
    if not is_number(timeout) or not 0 < timeout <= 300:
        raise ValueError("timeout must be between 0 and 300 seconds")
    if not is_int(max_bytes) or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer")
    host = check_url(url).hostname or "upstream"
    request = _request(url, headers)
    response = _open(opener or build_opener(), request, host, timeout)
    with _reading(response, host):
        if response.status != 200:
            raise _unavailable(
                host, f"returned unexpected HTTP status {response.status}."
            )
        check_url(response.geturl())
        declared = _header(response.headers, "Content-Length")
        # More than 18 digits is over every limit, and int() refuses thousands.
        if declared.isdecimal() and (len(declared) > 18 or int(declared) > max_bytes):
            raise _too_large(host, max_bytes)
        body = response.read(max_bytes + 1)
    if len(body) > max_bytes:
        raise _too_large(host, max_bytes)
    try:
        value = json.loads(bytes(body), parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise _unavailable(host, "returned a response that is not JSON.") from None
    # Whether json raises RecursionError depends on the interpreter's C stack,
    # so bound nesting explicitly for identical behaviour on every platform.
    if _nests_too_deeply(value):
        raise _unavailable(host, "returned JSON nested too deeply.")
    return value


def get_hf_file_prefix(
    url: str,
    length: int,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    headers: Mapping[str, str] | None = None,
    opener: Any = None,
) -> bytes:
    """GET exactly the first ``length`` bytes of a file on ``huggingface.co``.

    Redirects may lead to an HTTPS subdomain of ``hf.co``.

    Raises:
        CatalogError: As for ``get_json``; ``upstream_unavailable`` also for a file
            shorter than ``length`` or a response for another range.
        ValueError: If ``timeout`` or ``length`` is out of range.

    """
    if not is_number(timeout) or not 0 < timeout <= 300:
        raise ValueError("timeout must be between 0 and 300 seconds")
    if not is_int(length) or not 1 <= length <= MAX_PREFIX_BYTES:
        raise ValueError(f"length must be from 1 to {MAX_PREFIX_BYTES}")
    if check_url(url).hostname != HF_HOST:
        raise _host_not_allowed("File prefixes are read only from huggingface.co.")
    request = _request(url, headers)
    request.add_header("Accept", "*/*")
    request.add_header("Range", f"bytes=0-{length - 1}")
    opener = opener or build_opener(allowed=is_hf_file_host)
    # The failing response may come from the CDN, so errors name the service.
    service = "Hugging Face"
    response = _open(opener, request, service, timeout)
    with _reading(response, service):
        check_url(response.geturl(), is_hf_file_host)
        # A server that ignores Range answers 200 with the file from byte 0.
        status = response.status
        content_range = _header(response.headers, "Content-Range")
        if status != 200 and not (
            status == 206 and content_range.startswith(f"bytes 0-{length - 1}/")
        ):
            raise _unavailable(service, f"answered a byte range with HTTP {status}.")
        body = response.read(length)
    if len(body) != length:
        raise _unavailable(service, "sent fewer bytes than requested.")
    return bytes(body)


class TTLCache:
    """A small thread-safe cache whose entries expire ``ttl_seconds`` after storing.

    When full, it evicts the least recently used entry. Never use a secret such as
    a token in a key.
    """

    _MISSING: Any = object()

    def __init__(
        self,
        ttl_seconds: float,
        *,
        max_entries: int = 128,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not is_number(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if not is_int(max_entries) or max_entries < 1:
            raise ValueError("max_entries must be a positive integer")
        self.ttl_seconds = float(ttl_seconds)
        self.max_entries = max_entries
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()

    def _lookup(self, key: Hashable, now: float) -> Any:
        entry = self._entries.get(key)
        if entry is None:
            return self._MISSING
        expires_at, value = entry
        if now >= expires_at:
            del self._entries[key]
            return self._MISSING
        self._entries.move_to_end(key)
        return value

    def _store(self, key: Hashable, value: Any) -> None:
        with self._lock:
            now = self._clock()
            self._entries.pop(key, None)
            expired = [
                item
                for item, (expires_at, _) in self._entries.items()
                if now >= expires_at
            ]
            for item in expired:
                del self._entries[item]
            self._entries[key] = (now + self.ttl_seconds, value)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def get_or_compute(self, key: Hashable, compute: Callable[[], _V]) -> _V:
        """Return the cached value, or compute and store it.

        ``compute`` runs outside the lock: concurrent misses may compute twice, but
        a slow upstream never blocks other keys. Its exceptions are not cached.
        """
        with self._lock:
            cached = self._lookup(key, self._clock())
        if cached is not self._MISSING:
            return cached
        value = compute()
        self._store(key, value)
        return value
