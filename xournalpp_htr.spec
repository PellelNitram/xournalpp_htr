# -*- mode: python ; coding: utf-8 -*-
# One-dir build of the `xournalpp_htr` command (ADR 009). Build from the
# repository root:
#
#     pyinstaller xournalpp_htr.spec
#
# Models are not bundled; they are downloaded from the HF Hub on first use.
from PyInstaller.utils.hooks import copy_metadata

a = Analysis(
    ['xournalpp_htr/__main__.py'],
    pathex=[],
    binaries=[],
    datas=copy_metadata('xournalpp-htr'),  # for `--version`
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # tkinter: with a display, matplotlib would pick its Tk backend and crash.
    # hf_xet: optional download backend of huggingface_hub; plain HTTP is enough
    # for our small models.
    excludes=['tkinter', 'hf_xet'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='xournalpp_htr',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name='xournalpp_htr',
)
