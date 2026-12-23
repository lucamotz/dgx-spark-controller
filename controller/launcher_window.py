# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the DGX Spark Controller project

"""The native pywebview window of the desktop launcher.

This is the only module that uses a GUI toolkit; ``launcher`` only imports pywebview.
"""

from __future__ import annotations

import contextlib
import functools
import html
import importlib
import inspect
import sys
from collections.abc import Callable
from typing import Any

from controller.assets import ICON_PNG, ICON_PNG_256
from controller.launcher_service import LaunchError, LocalService, StopSignals

APP_TITLE = "DGX Spark Controller"
WINDOW_SIZE = (1360, 900)
WINDOW_MIN_SIZE = (980, 640)
WINDOW_BACKGROUND = "#F5F7F8"

_PAGE_STYLE = """
html,body{height:100%;margin:0}
body{display:flex;align-items:center;justify-content:center;background:#f5f7f8;
color:#50616b;font:15px -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,
Arial,sans-serif}
.wrap{max-width:640px;padding:24px;text-align:center}
.brand{display:inline-flex;align-items:center;gap:10px;color:#29483f;
font-size:28px;font-weight:700;letter-spacing:-.03em}
.mark{display:grid;width:36px;height:36px;place-items:center;border-radius:50%;
border:1px solid rgba(61,100,86,.23);background:#e2eee7;color:#3d6456;
font-size:17px}
.accent{color:#53717c}.status{margin-top:14px}
.dot{display:inline-block;width:7px;height:7px;border-radius:50%;margin:0 2px;
background:#3d6456;animation:p 1s infinite}
.dot:nth-child(2){animation-delay:.15s}.dot:nth-child(3){animation-delay:.3s}
@keyframes p{0%,100%{opacity:.3}50%{opacity:1}}
@media (prefers-reduced-motion:reduce){.dot{animation:none}}
.error{margin-top:16px;color:#b4473a;font-weight:600}
pre{margin:14px 0 0;padding:12px;max-height:45vh;overflow:auto;text-align:left;
border:1px solid #dfe6e9;border-radius:8px;background:#fff;color:#19282f;
white-space:pre-wrap;font:12px ui-monospace,SFMono-Regular,Menlo,monospace}
.note{margin-top:12px;color:#657782;font-size:13px}
"""

_BRAND = (
    '<div class="brand"><span class="mark" aria-hidden="true">&#9638;</span>'
    '<span>DGX Spark <span class="accent">Controller</span></span></div>'
)


class GuiUnavailable(RuntimeError):
    """The native window failed before the service was started; says why."""


def _page(body: str) -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{APP_TITLE}</title><style>{_PAGE_STYLE}</style></head>"
        f'<body><div class="wrap">{_BRAND}{body}</div></body></html>'
    )


def loading_page() -> str:
    """Return the HTML shown while the local service starts."""
    dots = '<span class="dot"></span>' * 3
    return _page(
        f'<div class="status" role="status">Starting the local controller {dots}</div>'
    )


def error_page(message: str) -> str:
    """Return escaped HTML for a summary, optionally with details after a blank line."""
    summary, _, detail = message.partition("\n\n")
    body = f'<div class="error" role="alert">{html.escape(summary)}</div>'
    if detail:
        body += f"<pre>{html.escape(detail)}</pre>"
    body += (
        '<div class="note">Close this window, fix the problem, and reopen the '
        "app. Remote models were not touched.</div>"
    )
    return _page(body)


# The notification center does not retain its observers.
_MACOS_OBSERVERS: list[Any] = []


@functools.cache  # Objective-C accepts each class name only once.
def _macos_observer_class(foundation: Any) -> Any:
    """Return an NSObject subclass that forwards app termination to ``callback``."""

    def will_terminate(self: Any, _notification: object) -> None:
        callback = getattr(self, "callback", None)
        if callback is not None:
            callback()

    return type(
        "DGXControllerTerminateObserver",
        (foundation.NSObject,),
        {"applicationWillTerminate_": will_terminate},
    )


def _prepare_macos_app(on_terminate: Callable[[], object]) -> None:
    """Name the app in the menu bar and stop the child on Cmd-Q.

    ``[NSApp terminate:]`` exits without unwinding Python, so only a notification
    observer can stop the child. This is best-effort: the child's own parent
    watchdog remains the fallback.
    """
    try:
        appkit = importlib.import_module("AppKit")
        foundation = importlib.import_module("Foundation")
    except ImportError:
        return
    with contextlib.suppress(Exception):
        foundation.NSProcessInfo.processInfo().setProcessName_(APP_TITLE)
        info = foundation.NSBundle.mainBundle().infoDictionary()
        if info is not None:
            info["CFBundleName"] = APP_TITLE
        observer = _macos_observer_class(foundation).alloc().init()
        observer.callback = on_terminate
        center = foundation.NSNotificationCenter.defaultCenter()
        center.addObserver_selector_name_object_(
            observer,
            "applicationWillTerminate:",
            appkit.NSApplicationWillTerminateNotification,
            None,
        )
        _MACOS_OBSERVERS.append(observer)


def _create_window(webview: Any) -> Any:
    return webview.create_window(
        APP_TITLE,
        html=loading_page(),
        width=WINDOW_SIZE[0],
        height=WINDOW_SIZE[1],
        min_size=WINDOW_MIN_SIZE,
        background_color=WINDOW_BACKGROUND,
        text_select=True,
        zoomable=True,
    )


class _ServiceWindow:
    """A pywebview window and the local service it shows."""

    def __init__(self, service: LocalService, window: Any) -> None:
        self.booted = False
        self.error: str | None = None
        self._service = service
        self._window = window
        # Never block the GUI thread; the main thread stops the child.
        window.events.closed += service.cancel

    def close(self) -> None:
        self._service.cancel()
        with contextlib.suppress(Exception):
            self._window.destroy()

    def record_error(self, message: str) -> None:
        self.error = message
        print(f"error: {message}", file=sys.stderr, flush=True)

    def _show_error(self, message: str) -> None:
        self.record_error(message)
        with contextlib.suppress(Exception):
            self._window.load_html(error_page(message))

    def boot(self) -> None:
        """Start the service, show its UI and report when it stops by itself.

        pywebview runs this in its own thread once the GUI loop starts.
        """
        self.booted = True
        try:
            ready = self._service.start()
        except LaunchError as error:
            self._show_error(str(error))
            return
        if not ready:
            self.close()
            return
        try:
            self._window.load_url(self._service.url + "/")
        except Exception:  # closed while the service was starting
            return
        exit_code = self._service.wait_for_child_exit(1.0)
        if exit_code is not None:
            self._show_error(
                "The local controller stopped unexpectedly "
                f"(exit code {exit_code}). {self._service.log_hint()}"
            )


def _icon_option(webview: Any, system: str) -> dict[str, str]:
    """Return ``webview.start``'s icon argument; older versions do not take one."""
    try:
        parameters = inspect.signature(webview.start).parameters
    except (TypeError, ValueError):
        return {}
    icon = ICON_PNG if system == "darwin" else ICON_PNG_256
    return {"icon": str(icon)} if "icon" in parameters and icon.is_file() else {}


def _start_failure(error: Exception) -> GuiUnavailable:
    detail = str(error) or type(error).__name__
    return GuiUnavailable(f"the window failed to start ({detail})")


def run_window(
    service: LocalService, *, webview: Any, platform: str | None = None
) -> int:
    """Show the UI in a pywebview window and return the process exit code.

    Raises:
        GuiUnavailable: If the GUI failed before any child was started, so the
            caller can fall back to the system browser.

    """
    system = sys.platform if platform is None else platform
    try:
        native_window = _create_window(webview)
    except Exception as error:
        raise _start_failure(error) from error
    window = _ServiceWindow(service, native_window)
    icon_option = _icon_option(webview, system)
    if system == "darwin":
        _prepare_macos_app(service.stop)
    signals = StopSignals(window.close)
    signals.install()
    try:
        webview.start(window.boot, **icon_option)
    except Exception as error:
        if not window.booted:
            raise _start_failure(error) from error
        window.record_error(window.error or f"The native window failed: {error}")
    finally:
        signals.restore()
        if window.booted:
            service.stop()
    return 1 if window.error else 0
