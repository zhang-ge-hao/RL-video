from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import objc


_menu_controller = None


def _is_macos() -> bool:
    return sys.platform == "darwin"


def configure_macos_app(checkpoint_dir: Path) -> None:
    if not _is_macos():
        return

    try:
        from AppKit import NSApplication, NSApplicationActivationPolicyRegular
    except ImportError:
        return

    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
    _install_main_menu(app, checkpoint_dir)


def activate_macos_app() -> None:
    if not _is_macos():
        return

    try:
        from AppKit import NSApplication
    except ImportError:
        return

    NSApplication.sharedApplication().activateIgnoringOtherApps_(True)


def _install_main_menu(app, checkpoint_dir: Path) -> None:
    from AppKit import NSMenu, NSMenuItem
    from Foundation import NSObject

    global _menu_controller

    class _MenuController(NSObject):
        def initWithCheckpointDir_(self, selected_checkpoint_dir):
            self = objc.super(_MenuController, self).init()
            if self is None:
                return None
            self.checkpoint_dir = Path(str(selected_checkpoint_dir))
            return self

        def openCheckpointFolder_(self, _sender) -> None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["open", str(self.checkpoint_dir)], check=False)

        def quitApp_(self, _sender) -> None:
            app.terminate_(None)

    _menu_controller = _MenuController.alloc().initWithCheckpointDir_(str(checkpoint_dir))

    main_menu = NSMenu.alloc().initWithTitle_("MainMenu")
    app_menu_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("RL Stick Walker", None, "")
    main_menu.addItem_(app_menu_item)

    app_menu = NSMenu.alloc().initWithTitle_("RL Stick Walker")

    open_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
        "Open Checkpoint Folder",
        "openCheckpointFolder:",
        "o",
    )
    open_item.setTarget_(_menu_controller)
    app_menu.addItem_(open_item)

    app_menu.addItem_(NSMenuItem.separatorItem())

    quit_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
        "Quit RL Stick Walker",
        "quitApp:",
        "q",
    )
    quit_item.setTarget_(_menu_controller)
    app_menu.addItem_(quit_item)

    main_menu.setSubmenu_forItem_(app_menu, app_menu_item)
    app.setMainMenu_(main_menu)
