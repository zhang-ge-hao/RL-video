# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs


binaries = collect_dynamic_libs("torch") + collect_dynamic_libs("pygame")
icon_path = Path("assets") / "app_icon.icns"
app_icon = str(icon_path) if icon_path.exists() else None


a = Analysis(
    ["main.py"],
    pathex=[],
    binaries=binaries,
    datas=[],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    name="RL Stick Walker",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    exclude_binaries=True,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="RL Stick Walker",
)

app = BUNDLE(
    coll,
    name="RL Stick Walker.app",
    icon=app_icon,
    bundle_identifier="com.githubcopilot.rlstickwalker",
    info_plist={
        "CFBundleDisplayName": "RL Stick Walker",
        "CFBundleName": "RL Stick Walker",
        "NSHighResolutionCapable": True,
    },
)