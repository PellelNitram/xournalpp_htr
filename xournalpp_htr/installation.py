"""Find the user's Xournal++ and install the plugin into it (ADR 009).

Shared by ``xournalpp_htr setup``, ``download`` and ``doctor``. Only the standard
library is imported here, so that these commands start quickly.

Xournal++ can be installed natively, as Flatpak or as snap. The sandboxed ones
keep their files elsewhere and restrict what the plugin may do, see the ADR's
section "Flatpak and snap".
"""

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from xournalpp_htr.utils import child_env

NATIVE = "native"
FLATPAK = "flatpak"
SNAP = "snap"

FLATPAK_APP_ID = "com.github.xournalpp.xournalpp"
PLUGIN_NAME = "xournalpp_htr"
PLUGIN_FILES = ("main.lua", "plugin.ini")


class SetupError(Exception):
    """Something the user has to fix; the message says what."""


@dataclass(frozen=True)
class Installation:
    """One Xournal++ install and the places that matter to us."""

    kind: str
    # Xournal++'s `plugins` directory, which holds one folder per plugin.
    plugins_dir: Path
    # The HF Hub cache that programs started by this Xournal++ read; `None` is
    # the default cache of the host.
    hf_cache: Path | None = None

    @property
    def plugin_folder(self) -> Path:
        return self.plugins_dir / PLUGIN_NAME


def is_frozen() -> bool:
    """Whether this is the PyInstaller binary rather than developer mode."""
    return getattr(sys, "frozen", False)


def htr_executable() -> Path:
    """The ``xournalpp_htr`` command the plugin shall call."""
    if is_frozen():
        return _through_current_link(Path(sys.executable))
    name = "xournalpp_htr.exe" if os.name == "nt" else "xournalpp_htr"
    # Not resolved: a venv's `python` is a symlink that leads out of the venv.
    executable = Path(sys.executable).absolute().parent / name
    if not executable.exists():
        raise SetupError(
            f"{executable} does not exist. Install the package first, e.g. `uv sync`."
        )
    return executable


def _through_current_link(executable: Path) -> Path:
    """The binary's path via the `current` symlink that `install.sh` makes.

    That path stays valid when an update replaces the version folder.
    """
    bundle = executable.parent
    current = bundle.parent.parent / "current" / bundle.name / executable.name
    if current.is_file() and current.samefile(executable):
        return current
    return executable


def plugin_source() -> Path:
    """The folder with the plugin files that `setup` copies."""
    if is_frozen():
        # Release layout: `plugin/` next to the bundle folder.
        source = Path(sys.executable).resolve().parent.parent / "plugin"
    else:
        source = Path(__file__).resolve().parent.parent / "plugin"
    missing = [name for name in PLUGIN_FILES if not (source / name).is_file()]
    if missing:
        raise SetupError(f"Plugin files {', '.join(missing)} not found in {source}.")
    return source


def native_plugins_dir(home: Path) -> Path:
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local) if local else home / "AppData" / "Local"
    else:
        config = os.environ.get("XDG_CONFIG_HOME")
        base = Path(config) if config else home / ".config"
    return base / "xournalpp" / "plugins"


def flatpak_data_dir(home: Path) -> Path:
    return home / ".var" / "app" / FLATPAK_APP_ID


def snap_data_dir(home: Path) -> Path:
    return home / "snap" / "xournalpp"


def make_installation(kind: str, home: Path) -> Installation:
    if kind == FLATPAK:
        data = flatpak_data_dir(home)
        return Installation(
            FLATPAK,
            data / "config" / "xournalpp" / "plugins",
            data / "cache" / "huggingface" / "hub",
        )
    if kind == SNAP:
        data = snap_data_dir(home)
        return Installation(
            SNAP,
            data / "current" / ".config" / "xournalpp" / "plugins",
            data / "common" / ".cache" / "huggingface" / "hub",
        )
    return Installation(NATIVE, native_plugins_dir(home))


def run_command(command: list[str]) -> str | None:
    """Output of a system command, or `None` if it is missing or fails."""
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, env=child_env(), timeout=30
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def native_executable() -> str | None:
    """A natively installed ``xournalpp`` on ``PATH``."""
    path = shutil.which("xournalpp")
    if path is None or path.startswith("/snap/"):
        return None
    return path


def detect_installations(home: Path | None = None) -> list[Installation]:
    """All Xournal++ installs of this user."""
    home = home or Path.home()
    found = []
    # The config folder also covers installs not on `PATH`, e.g. an AppImage.
    if native_executable() or native_plugins_dir(home).parent.is_dir():
        found.append(make_installation(NATIVE, home))
    if flatpak_data_dir(home).is_dir() or (
        shutil.which("flatpak") and run_command(["flatpak", "info", FLATPAK_APP_ID])
    ):
        found.append(make_installation(FLATPAK, home))
    if snap_data_dir(home).is_dir() or Path("/snap/xournalpp/current").exists():
        found.append(make_installation(SNAP, home))
    return found


def installation_for_plugins_dir(
    plugins_dir: Path, home: Path | None = None
) -> Installation:
    """The install that a ``--plugin-dir`` belongs to, judging by its path."""
    home = home or Path.home()
    plugins_dir = plugins_dir.expanduser().absolute()
    for kind, data in ((FLATPAK, flatpak_data_dir(home)), (SNAP, snap_data_dir(home))):
        if plugins_dir.is_relative_to(data):
            known = make_installation(kind, home)
            return Installation(kind, plugins_dir, known.hf_cache)
    return Installation(NATIVE, plugins_dir)


def select_installations(
    plugins_dir: Path | None = None, home: Path | None = None
) -> list[Installation]:
    """The installs to act on: the given one, or all detected ones."""
    if plugins_dir is not None:
        return [installation_for_plugins_dir(plugins_dir, home)]
    return detect_installations(home)


def snap_binary_dir(home: Path) -> Path:
    """Where snap Xournal++ gets its own copy of the binary.

    A snap cannot execute from hidden folders such as ``~/.local/share``.
    """
    return snap_data_dir(home) / "common" / "xournalpp-htr"


def _link_or_copy(source: str, destination: str) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def copy_binary_for_snap(home: Path) -> Path:
    """(Re)create the snap copy of the bundle and return its executable."""
    executable = Path(sys.executable).resolve()
    target = snap_binary_dir(home)
    if executable.parent == target.resolve():
        return executable
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(
        executable.parent, target, symlinks=True, copy_function=_link_or_copy
    )
    return target / executable.name


def _lua_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def read_config(path: Path) -> dict[str, str]:
    """The ``_M.<key> = <value>`` lines of a ``config.lua``, strings unquoted."""
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("_M.") or "=" not in line:
            continue
        key, value = (part.strip() for part in line[3:].split("=", 1))
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        values[key] = value
    return values


def write_config(path: Path, executable: Path) -> None:
    """Write ``config.lua``, keeping the user's settings from a previous one."""
    previous = read_config(path) if path.is_file() else {}
    pipeline = previous.get("pipeline", "")
    if pipeline == "dummy":  # placeholder of the old, shipped config.lua
        pipeline = ""
    debug = "true" if previous.get("debug_HTR_command") == "true" else "false"
    # Forward slashes work on Windows too and need no escaping.
    path.write_text(
        "-- Written by `xournalpp_htr setup`.\n"
        "local _M = {}\n\n"
        f"_M.htr_executable = {_lua_string(executable.as_posix())}\n"
        "-- Empty means the default pipeline.\n"
        f"_M.pipeline = {_lua_string(pipeline)}\n"
        "-- Print the command instead of running it.\n"
        f"_M.debug_HTR_command = {debug}\n\n"
        "return _M\n",
        encoding="utf-8",
    )


def is_supported(installation: Installation) -> bool:
    """Whether the plugin can work in this install: no snap in developer mode."""
    return installation.kind != SNAP or is_frozen()


def install_plugin(installation: Installation, home: Path | None = None) -> Path:
    """Install the plugin into one Xournal++ and return the plugin folder.

    :raises SetupError: if the plugin cannot work in this install.
    """
    home = home or Path.home()
    source = plugin_source()
    if installation.kind == SNAP:
        if not is_supported(installation):
            raise SetupError(
                "Snap Xournal++ is not supported in developer mode. Use the native "
                "or Flatpak Xournal++, or the released binary."
            )
        if not (snap_data_dir(home) / "current").exists():
            raise SetupError("Start snap Xournal++ once, then run `setup` again.")
        executable = copy_binary_for_snap(home)
    else:
        executable = htr_executable()

    folder = installation.plugin_folder
    folder.mkdir(parents=True, exist_ok=True)
    for name in PLUGIN_FILES:
        shutil.copyfile(source / name, folder / name)
    write_config(folder / "config.lua", executable)
    return folder


def remove_plugin(installation: Installation, home: Path | None = None) -> bool:
    """Delete the plugin (and the snap copy of the binary); `True` if any existed."""
    home = home or Path.home()
    targets = [installation.plugin_folder]
    if installation.kind == SNAP:
        targets.append(snap_binary_dir(home))
    removed = False
    for target in targets:
        if target.is_symlink():
            target.unlink()
            removed = True
        elif target.is_dir():
            shutil.rmtree(target)
            removed = True
    return removed
