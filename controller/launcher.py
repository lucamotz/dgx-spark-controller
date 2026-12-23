# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""Desktop launcher: run the local controller and show its web UI.

``dgx-spark-controller-app`` (or ``python -m controller.launcher``) prefers a native
pywebview window (Cocoa on macOS, GTK or Qt on Linux) over the system browser.

Ownership rules (a core project invariant):

* The launcher owns only the local controller child it started itself; closing the
  window, Cmd-Q, Ctrl-C, SIGTERM and SIGHUP stop that child and nothing else.
* App exit never unloads a remote model. The only request the launcher sends to the
  controller is the read-only ``GET /api/health`` probe.
* A healthy controller that already listens on the port, for example the systemd user
  service, is reused and keeps running when the window closes.
* The child exits by itself when the launcher is killed
  (``DGX_CONTROLLER_EXIT_WITH_PARENT=1``).
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import sys
import webbrowser
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from controller.launcher_service import (
    DEFAULT_PORT,
    LaunchError,
    LocalService,
    StopSignals,
)
from controller.launcher_window import GuiUnavailable, run_window


@dataclass(frozen=True)
class UiChoice:
    """How to present the UI, and why not in a native window if that was not asked."""

    mode: str  # "window", "browser", "url" (print the URL only) or "none"
    reason: str = ""


def _module_available(name: str, find_spec: Callable[[str], Any]) -> bool:
    try:
        return find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def choose_ui(
    *,
    force_browser: bool = False,
    no_open: bool = False,
    platform: str | None = None,
    env: Mapping[str, str] | None = None,
    find_spec: Callable[[str], Any] = importlib.util.find_spec,
) -> UiChoice:
    """Pick the UI backend without importing or starting a GUI toolkit."""
    system = sys.platform if platform is None else platform
    environment = os.environ if env is None else env
    if no_open:
        return UiChoice("none")
    if force_browser:
        return UiChoice("browser")
    unix_desktop = system.startswith("linux") or "bsd" in system
    has_display = any(
        environment.get(name, "").strip() for name in ("DISPLAY", "WAYLAND_DISPLAY")
    )
    if unix_desktop and not has_display:
        # webbrowser could pick a console browser that takes over the terminal.
        return UiChoice(
            "url", "no graphical display (DISPLAY and WAYLAND_DISPLAY are unset)"
        )
    if not _module_available("webview", find_spec):
        return UiChoice(
            "browser",
            "pywebview is not installed (install the 'desktop' extra)",
        )
    if unix_desktop and not (
        _module_available("gi", find_spec) or _module_available("qtpy", find_spec)
    ):
        return UiChoice(
            "browser",
            "pywebview needs GTK (PyGObject) or Qt bindings; install the "
            "'desktop-gtk' or 'desktop-qt' extra",
        )
    return UiChoice("window")


def _print(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def run_browser(
    service: LocalService,
    *,
    mode: str = "browser",
    open_browser: Callable[[str], bool] = webbrowser.open,
    poll_interval: float = 0.5,
) -> int:
    """Run the service in the foreground and return the process exit code.

    ``mode`` is a :class:`UiChoice` mode other than ``window``.
    """
    signals = StopSignals(service.cancel)
    signals.install()
    try:
        if not service.start():
            return 0
        url = service.url + "/"
        _present_url(url, mode, open_browser)
        if not service.owns_child:
            _print(f"Using the DGX Spark Controller already running at {url}.")
            return 0
        _print(
            f"DGX Spark Controller is running at {url} (log: {service.log_path}).\n"
            "Press Ctrl-C to stop the local service. Remote models keep running."
        )
        exit_code = service.wait_for_child_exit(poll_interval)
        if exit_code is None:
            return 0
        _print(
            "error: the local controller stopped unexpectedly "
            f"(exit code {exit_code}). {service.log_hint()}"
        )
        return 1
    except LaunchError as error:
        _print(f"error: {error}")
        return 1
    finally:
        signals.restore()
        service.stop()


def _present_url(url: str, mode: str, open_browser: Callable[[str], bool]) -> None:
    if mode == "browser" and not open_browser(url):
        _print(f"Could not open a browser automatically; open {url}")
    elif mode == "url":
        _print(f"Open {url} in a browser on this machine or via SSH forwarding.")


def _port(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("port must be an integer") from None
    if not 0 < number < 65536:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return number


def _interpreter(value: str) -> str:
    """Make a relative path absolute: the service child runs in another directory."""
    return str(Path(value).absolute()) if "/" in value else value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse launcher command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="dgx-spark-controller-app",
        description=(
            "Start the local DGX Spark Controller service and open its UI in a "
            "native window (or the system browser). Closing it stops only the "
            "local service; it never unloads a remote model."
        ),
    )
    parser.add_argument(
        "--port",
        type=_port,
        default=DEFAULT_PORT,
        help=f"loopback port (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--browser",
        action="store_true",
        help="use the system browser instead of a native window",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="run the local service without opening any UI",
    )
    parser.add_argument(
        "--python",
        type=_interpreter,
        default=sys.executable,
        help="interpreter for the local service child (default: this one)",
    )
    return parser.parse_args(argv)


def _import_webview() -> Any:
    try:
        return importlib.import_module("webview")
    except Exception as error:
        raise GuiUnavailable(f"pywebview failed to import ({error})") from error


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``dgx-spark-controller-app``; returns the process exit code."""
    args = parse_args(argv)
    service = LocalService(port=args.port, python=args.python)
    choice = choose_ui(force_browser=args.browser, no_open=args.no_open)
    if choice.mode == "window":
        try:
            return run_window(service, webview=_import_webview())
        except GuiUnavailable as error:
            choice = UiChoice("browser", str(error))
    if choice.reason:
        suffix = "; using the system browser" if choice.mode == "browser" else ""
        _print(f"Native window unavailable: {choice.reason}{suffix}.")
    return run_browser(service, mode=choice.mode)


if __name__ == "__main__":
    raise SystemExit(main())
