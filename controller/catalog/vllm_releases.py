# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""vLLM release discovery and digest-pinned ``linux/arm64`` runtime images.

Release tags come from GitHub and image digests from Docker Hub; both are
untrusted. An image is returned only as ``vllm/vllm-openai@sha256:<digest>`` of its
arm64 manifest, not of the multi-arch index or a mutable tag, so every Spark node
pulls byte-identical content.

Upstream builds and tests the wheels and images for other targets than the GB10 of
a DGX Spark. A resolved image is therefore only a candidate until a live readiness
check and a completion canary pass on the actual nodes.
"""

from __future__ import annotations

import re
import urllib.parse
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, TypeGuard

from controller.catalog import http
from controller.catalog.http import CatalogError
from controller.domain import DIGEST_RE, RELEASE_TAG_RE

GITHUB_RELEASES_URL = "https://api.github.com/repos/vllm-project/vllm/releases"
RELEASE_HTML_PREFIX = "https://github.com/vllm-project/vllm/releases/tag/"
RELEASE_DOWNLOAD_PREFIX = "https://github.com/vllm-project/vllm/releases/download/"
IMAGE_REPOSITORY = "vllm/vllm-openai"
DOCKER_HUB_TAG_URL = "https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags/"
CUDA_VARIANTS = ("default", "cu129", "cu130")
RELEASE_LIMIT = 15
MAX_WHEEL_BYTES = 2**40
RELEASES_MAX_BYTES = 8 * 1024 * 1024
TAG_MAX_BYTES = 1024 * 1024

_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?Z$")
_WHEEL_RE = re.compile(
    r"^vllm-(?P<version>\d+\.\d+\.\d+(?:\.post\d+)?(?:rc\d+)?)"
    r"(?:\+(?P<local>[A-Za-z0-9.]+))?"
    r"-(?P<python>cp\d+)-(?P<abi>abi3|cp\d+|none)"
    r"-(?P<platform>[A-Za-z0-9_.]+)\.whl$"
)
_AARCH64_PLATFORM_RE = re.compile(r"^manylinux(?:_\d+_\d+|2014)_aarch64$")
_CUDA_LOCAL_RE = re.compile(r"^cu\d{3}$")
_ARM64_VARIANTS = (None, "", "v8")


@dataclass(frozen=True)
class WheelAsset:
    """One manylinux aarch64 CUDA wheel attached to a GitHub release.

    ``sha256`` is ``None`` for older releases without asset digests, and
    ``cuda_variant`` is ``default`` for the plain wheel or e.g. ``cu129``.
    """

    name: str
    size_bytes: int
    sha256: str | None
    cuda_variant: str
    download_url: str


@dataclass(frozen=True)
class VllmRelease:
    """A published vLLM release and its aarch64 CUDA wheels."""

    tag: str
    version: str
    name: str
    published_at: str
    prerelease: bool
    html_url: str
    aarch64_wheels: tuple[WheelAsset, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "aarch64_wheels": [asdict(wheel) for wheel in self.aarch64_wheels],
        }


@dataclass(frozen=True)
class RuntimeImage:
    """A ``vllm/vllm-openai`` tag resolved to ``reference``, its arm64 manifest."""

    repository: str
    tag: str
    release_tag: str
    cuda_variant: str
    index_digest: str
    arm64_digest: str
    reference: str
    last_updated: str | None

    def to_dict(self) -> dict[str, Any]:
        """Every field, ready for JSON."""
        return asdict(self)


def _github_shape_error(detail: str) -> CatalogError:
    return CatalogError(
        "upstream_unavailable",
        f"GitHub returned unusable vLLM release data: {detail}.",
        "Retry later. If this persists, inspect the vLLM releases on github.com.",
    )


def _docker_shape_error(detail: str) -> CatalogError:
    return CatalogError(
        "upstream_unavailable",
        f"Docker Hub returned unusable image data: {detail}.",
        "Retry later. If this persists, inspect the tag on hub.docker.com.",
    )


def _is_digest(value: Any) -> TypeGuard[str]:
    return isinstance(value, str) and DIGEST_RE.fullmatch(value) is not None


def _is_utc_timestamp(value: Any) -> TypeGuard[str]:
    if not isinstance(value, str) or not _TIMESTAMP_RE.fullmatch(value):
        return False
    try:
        datetime.fromisoformat(value[:19])
    except ValueError:
        return False
    return True


def _display_name(value: Any, fallback: str) -> str:
    if not isinstance(value, str):
        return fallback
    cleaned = "".join(char for char in value if char.isprintable()).strip()
    return cleaned[:200] or fallback


def _wheel_variant(name: str, version: str) -> str | None:
    """The CUDA variant of an aarch64 wheel of ``version``, or ``None`` for others."""
    match = _WHEEL_RE.fullmatch(name)
    if match is None or match["version"] != version:
        return None
    platforms = match["platform"].split(".")
    if not all(_AARCH64_PLATFORM_RE.fullmatch(item) for item in platforms):
        return None
    local = match["local"]
    if local is None:
        return "default"
    # Skip +cpu, +xpu, +rocm and other non-CUDA builds.
    return local if _CUDA_LOCAL_RE.fullmatch(local) else None


def _wheel(asset: dict[str, Any], tag: str, version: str) -> WheelAsset | None:
    name = asset.get("name")
    if not isinstance(name, str):
        raise _github_shape_error("a release asset has no name")
    cuda_variant = _wheel_variant(name, version)
    if cuda_variant is None:
        return None
    state = asset.get("state")
    if state is not None and state != "uploaded":
        return None
    size = asset.get("size")
    if not http.is_int(size) or not 0 < size <= MAX_WHEEL_BYTES:
        raise _github_shape_error("a wheel asset has an implausible size")
    digest = asset.get("digest")
    sha256: str | None = None
    if digest is not None:
        if not _is_digest(digest):
            raise _github_shape_error("a wheel asset has a malformed digest")
        sha256 = digest.split(":", 1)[1]
    url = asset.get("browser_download_url")
    prefix = f"{RELEASE_DOWNLOAD_PREFIX}{tag}/"
    if (
        not isinstance(url, str)
        or not url.startswith(prefix)
        or urllib.parse.unquote(url[len(prefix) :]) != name
    ):
        raise _github_shape_error("a wheel asset has an unexpected download URL")
    return WheelAsset(
        name=name,
        size_bytes=size,
        sha256=sha256,
        cuda_variant=cuda_variant,
        download_url=url,
    )


def _wheels(assets: Any, tag: str, version: str) -> tuple[WheelAsset, ...]:
    if assets is None:
        return ()
    if not isinstance(assets, list):
        raise _github_shape_error("release assets are not a list")
    wheels: list[WheelAsset] = []
    for asset in assets:
        if not isinstance(asset, dict):
            raise _github_shape_error("a release asset is not an object")
        wheel = _wheel(asset, tag, version)
        if wheel is not None:
            wheels.append(wheel)
    wheels.sort(key=lambda item: (item.cuda_variant != "default", item.cuda_variant))
    return tuple(wheels)


def _release_flag(entry: dict[str, Any], key: str) -> bool:
    value = entry.get(key)
    if value is not None and not isinstance(value, bool):
        raise _github_shape_error(f"a release has a malformed {key} flag")
    return bool(value)


def _release(entry: Any, include_prereleases: bool) -> VllmRelease | None:
    """The release in a GitHub API entry, or ``None`` if it is not to be listed."""
    if not isinstance(entry, dict):
        raise _github_shape_error("a release is not an object")
    tag = entry.get("tag_name")
    if not isinstance(tag, str):
        raise _github_shape_error("a release has no tag")
    if _release_flag(entry, "draft") or not RELEASE_TAG_RE.fullmatch(tag):
        return None
    prerelease = _release_flag(entry, "prerelease") or "rc" in tag
    if prerelease and not include_prereleases:
        return None
    published_at = entry.get("published_at")
    if not _is_utc_timestamp(published_at):
        raise _github_shape_error(f"release {tag} has a malformed publication time")
    html_url = entry.get("html_url")
    if html_url != f"{RELEASE_HTML_PREFIX}{tag}":
        raise _github_shape_error(f"release {tag} has an unexpected page URL")
    version = tag[1:]
    return VllmRelease(
        tag=tag,
        version=version,
        name=_display_name(entry.get("name"), tag),
        published_at=published_at,
        prerelease=prerelease,
        html_url=html_url,
        aarch64_wheels=_wheels(entry.get("assets"), tag, version),
    )


def list_releases(
    *,
    include_prereleases: bool = False,
    token: str | None = None,
    get_json: Callable[..., Any] = http.get_json,
) -> list[VllmRelease]:
    """List up to ``RELEASE_LIMIT`` published vLLM releases, newest first.

    Drafts and tags that do not match ``RELEASE_TAG_RE`` (nightlies, branches) are
    skipped, as are prereleases unless requested. ``token`` raises GitHub's rate
    limit.

    Raises:
        CatalogError: ``invalid_token``, ``upstream_unavailable`` for unusable
            response shapes, or a transport error from ``get_json``.

    """
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token is not None:
        headers.update(
            http.bearer_header(token, service="GitHub", env_name="GITHUB_TOKEN")
        )
    url = f"{GITHUB_RELEASES_URL}?per_page=30"
    try:
        data = get_json(url, headers=headers, max_bytes=RELEASES_MAX_BYTES)
    except CatalogError as exc:
        if exc.code == "upstream_unauthorized" and token is not None:
            raise CatalogError(
                "upstream_unauthorized",
                "GitHub rejected the configured token.",
                "Replace GITHUB_TOKEN or unset it to use anonymous access.",
                status=exc.status,
            ) from None
        raise
    if not isinstance(data, list):
        raise _github_shape_error("the release list is not an array")
    releases: dict[str, VllmRelease] = {}
    for entry in data:
        release = _release(entry, include_prereleases)
        if release is not None:
            releases.setdefault(release.tag, release)
    # UTC timestamps sort as text; [:19] drops the optional fraction.
    newest_first = sorted(
        releases.values(),
        key=lambda release: (release.published_at[:19], release.tag),
        reverse=True,
    )
    return newest_first[:RELEASE_LIMIT]


def _image_unavailable(message: str, *, status: int | None = None) -> CatalogError:
    return CatalogError(
        "runtime_image_unavailable",
        message,
        "Choose another vLLM release or CUDA variant. Official linux/arm64 images "
        "exist only for recent releases.",
        status=status,
    )


def _arm64_digest(images: Any, docker_tag: str) -> str:
    """The digest of the tag's one linux/arm64 manifest."""
    if not isinstance(images, list):
        raise _docker_shape_error("the platform image list is missing")
    candidates: set[str] = set()
    for image in images:
        if not isinstance(image, dict):
            raise _docker_shape_error("a platform image entry is not an object")
        if image.get("architecture") != "arm64" or image.get("os") != "linux":
            continue
        if image.get("variant") not in _ARM64_VARIANTS:
            continue
        digest = image.get("digest")
        if not _is_digest(digest):
            raise _docker_shape_error("the linux/arm64 digest is missing or malformed")
        candidates.add(digest)
    if not candidates:
        raise _image_unavailable(
            f"{IMAGE_REPOSITORY}:{docker_tag} has no linux/arm64 image."
        )
    if len(candidates) > 1:
        raise _image_unavailable(
            f"{IMAGE_REPOSITORY}:{docker_tag} lists several linux/arm64 images, "
            "so no unique pin exists."
        )
    return candidates.pop()


def resolve_release_image(
    release_tag: str,
    *,
    cuda_variant: str = "default",
    get_json: Callable[..., Any] = http.get_json,
) -> RuntimeImage:
    """Resolve an official vLLM image tag to its pinned arm64 manifest.

    A ``cuda_variant`` other than ``default`` is a suffix of the image tag, for
    example ``v0.31.0-cu129``.

    Raises:
        CatalogError: ``invalid_release_tag``, ``invalid_cuda_variant``,
            ``runtime_image_unavailable`` for a missing tag or no unique
            linux/arm64 image, ``upstream_unavailable`` for malformed digests or
            shapes, or a transport error from ``get_json``.

    """
    if not isinstance(release_tag, str) or not RELEASE_TAG_RE.fullmatch(release_tag):
        raise CatalogError(
            "invalid_release_tag",
            "The vLLM release tag must look like v0.31.0, v0.11.0.post1 or v0.12.0rc1.",
            "Choose a release from the vLLM release list.",
        )
    if cuda_variant not in CUDA_VARIANTS:
        raise CatalogError(
            "invalid_cuda_variant",
            f"The CUDA variant must be one of {', '.join(CUDA_VARIANTS)}.",
            "Use 'default' unless a specific CUDA build is required.",
        )
    if cuda_variant == "default":
        docker_tag = release_tag
    else:
        docker_tag = f"{release_tag}-{cuda_variant}"
    try:
        data = get_json(f"{DOCKER_HUB_TAG_URL}{docker_tag}", max_bytes=TAG_MAX_BYTES)
    except CatalogError as exc:
        if exc.code == "not_found":
            raise _image_unavailable(
                f"Docker Hub has no {IMAGE_REPOSITORY}:{docker_tag} image.",
                status=exc.status,
            ) from None
        raise
    if not isinstance(data, dict):
        raise _docker_shape_error("the tag document is not an object")
    name = data.get("name")
    if name is not None and name != docker_tag:
        raise _docker_shape_error("the tag document names a different tag")
    index_digest = data.get("digest")
    if not _is_digest(index_digest):
        raise _docker_shape_error("the tag digest is missing or malformed")
    arm64_digest = _arm64_digest(data.get("images"), docker_tag)
    last_updated = data.get("last_updated")
    return RuntimeImage(
        repository=IMAGE_REPOSITORY,
        tag=docker_tag,
        release_tag=release_tag,
        cuda_variant=cuda_variant,
        index_digest=index_digest,
        arm64_digest=arm64_digest,
        reference=f"{IMAGE_REPOSITORY}@{arm64_digest}",
        last_updated=last_updated if _is_utc_timestamp(last_updated) else None,
    )
