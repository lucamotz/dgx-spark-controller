# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Operator-pinned local vLLM images for the recipe builder.

The operator lists them in ``<config>/local-images.json``; the browser only
names one by id. Each entry builds on a digest-pinned release image from a
context directory below the controller home whose every file is pinned by
SHA-256. Whenever the builder pins a runtime or prepares a recipe it reads
the files again, refuses any file outside the context or with another hash,
and requires the Dockerfile to build on exactly the pinned base image. Only
the pinned files reach a node, packed into a deterministic archive.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from controller.config import ConfigError, load_local_images
from controller.domain import LocalImage
from controller.recipes.spec import (
    LOCAL_IMAGE_ID_RE,
    RecipeError,
    RecipeRuntime,
)

MAX_FILE_BYTES = 1024 * 1024
# Parser directives other than syntax= change how Docker reads the lines below.
_ESCAPE_DIRECTIVE_RE = re.compile(r"#\s*escape\s*=", re.IGNORECASE)
_PLAIN_TEXT_RE = re.compile(rb"[\t\n\x20-\x7e]*")
# A whole-word ``$NAME`` or ``${NAME}``; any other expansion stays unresolved.
_ARG_REFERENCE_RE = re.compile(r"\$\{(\w+)\}|\$(\w+)")


@dataclass(frozen=True)
class LocalBuild:
    """What prepare needs to build a pinned local image on the head node."""

    archive: bytes
    dockerfile: str


class LocalImageCatalog:
    """Reads ``local-images.json`` afresh on every use; nothing is cached."""

    def __init__(self, path: Path, root: Path) -> None:
        self.path = path
        self.root = root

    def items(self) -> list[dict[str, Any]]:
        """The entries the recipe form offers, without paths or hashes."""
        return [
            {
                "id": image.image_id,
                "display_name": image.display_name,
                "release_tag": image.release_tag,
                "base_image": image.base_image,
                "features": sorted(image.features),
            }
            for image in self._images().values()
        ]

    def runtime(self, image_id: Any) -> RecipeRuntime:
        """Pin a draft runtime to a local image after verifying its files.

        Raises:
            RecipeError: The id is unknown, the entry is invalid, or a file
                is missing, outside the context or no longer matches its hash.

        """
        image = self._image(image_id)
        self._contents(image)
        return _runtime(image)

    def build(self, runtime: RecipeRuntime) -> LocalBuild:
        """Verify a draft's local image again and pack its build context.

        Raises:
            RecipeError: ``local_image_changed`` when the configured entry no
                longer matches what the draft pinned, or any error of
                :meth:`runtime`.

        """
        image = self._image(runtime.local_image)
        if _runtime(image) != runtime:
            raise RecipeError(
                "local_image_changed",
                f"Local image {image.image_id!r} changed since the recipe was saved.",
                "Choose the local image again and save the recipe.",
            )
        archive = _archive(self._contents(image))
        return LocalBuild(archive=archive, dockerfile=image.dockerfile)

    def _image(self, image_id: Any) -> LocalImage:
        if not isinstance(image_id, str) or not LOCAL_IMAGE_ID_RE.fullmatch(image_id):
            raise RecipeError("local_image_unknown", "Choose a local image by its id.")
        image = self._images().get(image_id)
        if image is None:
            raise RecipeError(
                "local_image_unknown",
                f"No local image {image_id!r} is configured.",
                f"Add it to {self.path.name} in the controller's config directory.",
            )
        return image

    def _images(self) -> dict[str, LocalImage]:
        try:
            images = load_local_images(self.path)
        except ConfigError as error:
            raise RecipeError(
                "local_images_invalid",
                f"{self.path.name} is invalid: {error.path}: {error.message}",
                f"Fix {self.path.name} in the controller's config directory.",
            ) from error
        return {image.image_id: image for image in images}

    def _contents(self, image: LocalImage) -> dict[str, bytes]:
        """Read every pinned file, refusing any that left the context."""
        root = self.root.resolve()
        context = (root / image.context).resolve()
        if not context.is_relative_to(root) or not context.is_dir():
            raise _invalid(
                image, f"its context {image.context!r} is no directory in the home"
            )
        contents: dict[str, bytes] = {}
        for name, digest in sorted(image.files.items()):
            path = (context / name).resolve()
            if (
                not path.is_relative_to(context)
                or not path.is_file()
                or path.stat().st_size > MAX_FILE_BYTES
            ):
                raise _invalid(image, f"{name} is not a regular file in its context")
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise RecipeError(
                    "local_image_changed",
                    f"{name} of local image {image.image_id!r} no longer matches "
                    "its pinned SHA-256.",
                    "Review the file, then pin its new hash in "
                    f"{self.path.name}, or restore it.",
                )
            contents[name] = data
        _require_base(image, contents[image.dockerfile])
        return contents


def _runtime(image: LocalImage) -> RecipeRuntime:
    pinned = {
        "base_image": image.base_image,
        "dockerfile": image.dockerfile,
        "files": dict(sorted(image.files.items())),
    }
    return RecipeRuntime(
        release_tag=image.release_tag,
        reference=image.base_image,
        arm64_digest=image.base_image.partition("@")[2],
        local_image=image.image_id,
        build_sha256=hashlib.sha256(
            json.dumps(pinned, sort_keys=True).encode()
        ).hexdigest(),
        features=tuple(sorted(image.features)),
    )


def _require_base(image: LocalImage, dockerfile: bytes) -> None:
    """Require every ``FROM`` to name the pinned base or an earlier stage.

    Lines are joined as Docker joins them: comments dropped, ``\\`` at a line
    end continuing it. A ``FROM`` may name the base through an ``ARG`` default
    declared before the first ``FROM``; prepare never passes build arguments.
    A Dockerfile with characters other than printable ASCII, tabs and line
    feeds, that changes the escape character, or that has no ``FROM`` is
    refused, so that Docker cannot split its lines differently.
    """
    if not _PLAIN_TEXT_RE.fullmatch(dockerfile):
        raise _invalid(image, f"{image.dockerfile} is not plain ASCII text")
    lines: list[str] = []
    pending = ""
    for line in dockerfile.decode("ascii").split("\n"):
        if line.lstrip(" \t").startswith("#"):
            if _ESCAPE_DIRECTIVE_RE.match(line.strip()):
                raise _invalid(
                    image, f"{image.dockerfile} changes the escape character"
                )
            continue
        if line.rstrip(" \t").endswith("\\"):
            pending += line.rstrip(" \t")[:-1]
            continue
        lines.append(pending + line)
        pending = ""
    lines.append(pending)
    global_args: dict[str, str] = {}
    stages: set[str] = set()
    found = False
    for line in lines:
        words = line.split()
        if not found and words and words[0].upper() == "ARG":
            global_args |= dict(word.partition("=")[::2] for word in words[1:])
        if not words or words[0].upper() != "FROM":
            continue
        named = len(words) == 4 and words[2].upper() == "AS"
        match = _ARG_REFERENCE_RE.fullmatch(words[1])
        reference = global_args.get(match[1] or match[2], "") if match else words[1]
        if (len(words) != 2 and not named) or (
            reference != image.base_image and reference.lower() not in stages
        ):
            raise _invalid(image, f"{image.dockerfile} must build FROM its base image")
        found = True
        if named:
            stages.add(words[3].lower())
    if not found:
        raise _invalid(image, f"{image.dockerfile} must build FROM its base image")


def _archive(contents: dict[str, bytes]) -> bytes:
    """A gzip tar of ``contents`` whose bytes depend on the contents only."""
    buffer = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as tar,
    ):
        for name, data in sorted(contents.items()):
            member = tarfile.TarInfo(name)
            member.size = len(data)
            member.mode = 0o644
            tar.addfile(member, io.BytesIO(data))
    return buffer.getvalue()


def _invalid(image: LocalImage, detail: str) -> RecipeError:
    return RecipeError(
        "local_image_invalid",
        f"Local image {image.image_id!r} cannot be built: {detail}.",
        "Fix the entry in local-images.json or its build context.",
    )
