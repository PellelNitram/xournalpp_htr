"""Install test of the release zip (ADR 009), used by `make install-test`.

Runs the install script the way users do, in a throwaway home directory: a
download install, an aborted one with a wrong checksum, an update, an install
with a local zip and the uninstall. The release is served from local files.
`install.sh` on Linux, `install.ps1` on Windows.
"""

import os
import re
import subprocess
import sys
import tempfile
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from prepare_release import prepare
from release_assets import asset_name

from xournalpp_htr.installation import read_config

REPOSITORY = Path(__file__).resolve().parent.parent
PACKAGING = REPOSITORY / "packaging"
ASSET = asset_name()
ZIP = REPOSITORY / "dist" / ASSET
WINDOWS = os.name == "nt"
SCRIPT = "install.ps1" if WINDOWS else "install.sh"
EXECUTABLE = "xournalpp_htr.exe" if WINDOWS else "xournalpp_htr"


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Install test failed: {message}")
    print(f"  ok: {message}")


class Sandbox:
    def __init__(self, root: Path) -> None:
        self.releases = root / "releases"
        self.home = root / "home"
        self.home.mkdir()
        self.env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("XDG_", "HF_"))
            # Windows PowerShell started from PowerShell 7 would load its modules.
            and key != "PSModulePath"
        }
        if WINDOWS:
            self.local = self.home / "AppData" / "Local"
            self.env.update(
                USERPROFILE=str(self.home),
                LOCALAPPDATA=str(self.local),
                APPDATA=str(self.home / "AppData" / "Roaming"),
            )
            # As left by a native Xournal++ that was started once.
            (self.local / "xournalpp").mkdir(parents=True)
            self.share = self.local / "xournalpp-htr"
            self.plugin = self.local / "xournalpp/plugins/xournalpp_htr"
            self.command = None
            self.serve(root)
        else:
            (self.home / ".config" / "xournalpp").mkdir(parents=True)
            self.share = self.home / ".local" / "share" / "xournalpp-htr"
            self.plugin = self.home / ".config/xournalpp/plugins/xournalpp_htr"
            self.command = self.home / ".local" / "bin" / "xournalpp_htr"
            self.env["HOME"] = str(self.home)
            self.env["PATH"] = f"{self.command.parent}{os.pathsep}{self.env['PATH']}"
            self.env["XOURNALPP_HTR_BASE_URL"] = self.releases.as_uri()
        self.binary = self.share / "current" / "xournalpp_htr" / EXECUTABLE

    def serve(self, root: Path) -> None:
        """Serve the releases over HTTP, which Windows PowerShell can download."""
        self.releases.mkdir()
        handler = partial(SimpleHTTPRequestHandler, directory=str(self.releases))
        handler.log_message = lambda *args: None
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.env["XOURNALPP_HTR_BASE_URL"] = f"http://127.0.0.1:{server.server_port}"

    def publish(self, version: str, checksum: str | None = None) -> Path:
        """A release, made like a published one; returns its install script."""
        release = self.releases / version
        prepare(version, ZIP.parent, release)
        if checksum is not None:
            (release / "SHA256SUMS").write_text(f"{checksum}  {ASSET}\n")
        return release / SCRIPT

    def run(
        self,
        script: Path,
        plugin_dir: Path | None = None,
        from_zip: Path | None = None,
        uninstall: bool = False,
        modify_path: bool = False,
    ) -> int:
        if WINDOWS:
            return self.run_windows(
                script, plugin_dir, from_zip, uninstall, modify_path
            )
        arguments = []
        if plugin_dir:
            arguments += ["--plugin-dir", str(plugin_dir)]
        if from_zip:
            arguments += ["--from-zip", str(from_zip)]
        if uninstall:
            arguments += ["--uninstall"]
        # Piped into bash, as with `curl ... | bash`.
        return subprocess.run(
            ["bash", "-s", "--", *arguments], input=script.read_bytes(), env=self.env
        ).returncode

    def run_windows(self, script, plugin_dir, from_zip, uninstall, modify_path) -> int:
        """Run `install.ps1` as the docs tell users: downloaded, not as a file.

        The server sends it as binary, like GitHub does.
        """
        powershell = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass"]
        arguments = []
        if plugin_dir:
            arguments += ["-PluginDir", f"'{plugin_dir}'"]
        if uninstall:
            arguments += ["-Uninstall"]
        if not modify_path:
            arguments += ["-NoModifyPath"]
        if from_zip:  # a local file, `-File` as nothing is downloaded
            file_arguments = ["-FromZip", str(from_zip), "-NoModifyPath"]
            command = ["-File", str(script), *file_arguments]
        else:
            url = f"{self.env['XOURNALPP_HTR_BASE_URL']}/{script.parent.name}/{SCRIPT}"
            download = f"(New-Object Net.WebClient).DownloadString('{url}')"
            if arguments:
                text = f"& ([scriptblock]::Create({download})) {' '.join(arguments)}"
            else:
                text = f"iex ({download})"  # the install command of the docs
            command = ["-Command", text]
        env = dict(self.env)
        if not modify_path:
            env["XOURNALPP_HTR_NO_MODIFY_PATH"] = "1"  # for the form without options
        return subprocess.run(powershell + command, env=env).returncode

    def check_install(self, version: str) -> None:
        current = self.share / "current"
        check(
            Path(os.path.realpath(current)) == (self.share / version).resolve(),
            f"`current` points at {version}",
        )
        versions = sorted(p.name for p in self.share.iterdir() if p.name != "current")
        check(versions == [version], f"only {version} is left: {versions}")
        for name in ("main.lua", "plugin.ini", "config.lua"):
            check((self.plugin / name).is_file(), f"plugin has {name}")
        configured = read_config(self.plugin / "config.lua")["htr_executable"]
        check(
            Path(configured) == self.binary and self.binary.is_file(),
            f"plugin calls {self.binary}",
        )
        if self.command is not None:
            # By name, as a user would: the link on PATH.
            check(self.command.resolve() == self.binary.resolve(), "command is linked")
        name = "xournalpp_htr" if self.command is not None else str(self.binary)
        # Only the native install: what else this machine has must not matter.
        doctor = subprocess.run(
            [name, "doctor", "--plugin-dir", self.plugin.parent], env=self.env
        )
        check(doctor.returncode == 0, "`doctor` passes")
        setup = subprocess.run([name, "setup"], env=self.env)
        again = read_config(self.plugin / "config.lua")["htr_executable"]
        check(
            setup.returncode == 0 and again == configured,
            "`setup` by name keeps the plugin's path",
        )


def check_windows_path(sandbox: Sandbox, script: Path) -> None:
    """The user PATH in the registry; only on CI, as it changes the real one."""
    import winreg

    def user_path() -> str:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            try:
                return winreg.QueryValueEx(key, "Path")[0]
            except FileNotFoundError:
                return ""

    folder = str(sandbox.binary.parent)
    before = user_path()
    check(sandbox.run(script, modify_path=True) == 0, "install.ps1 succeeds")
    check(folder in user_path().split(";"), "the program is on the user PATH")
    check(sandbox.run(script, uninstall=True) == 0, "uninstall succeeds")
    check(user_path() == before, "the user PATH is as before")


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)  # keep order with the script
    if not ZIP.is_file():
        raise SystemExit(f"{ZIP} not found; run `make build-binary` first.")

    with tempfile.TemporaryDirectory() as directory:
        sandbox = Sandbox(Path(directory))

        print("Install")
        first = sandbox.publish("2000.01.0")
        check(sandbox.run(first) == 0, f"{SCRIPT} succeeds")
        sandbox.check_install("2000.01.0")
        printed = subprocess.check_output(
            [sandbox.binary, "--version"], text=True, env=sandbox.env
        ).strip()
        # The version of the build, not the one of the fake release.
        check(
            bool(re.fullmatch(r"\S+ \([0-9a-f]{7,}\)", printed)),
            f"version {printed}",
        )

        print("Wrong checksum")
        broken = sandbox.publish("2000.01.1", "0" * 64)
        check(sandbox.run(broken) != 0, f"{SCRIPT} aborts")
        sandbox.check_install("2000.01.0")

        print("Update")
        second = sandbox.publish("2000.02.0")
        check(sandbox.run(second) == 0, f"{SCRIPT} succeeds")
        sandbox.check_install("2000.02.0")

        print("Install from a local zip")
        check(sandbox.run(PACKAGING / SCRIPT, from_zip=ZIP) == 0, "succeeds")
        sandbox.check_install("local")

        print("Install into a given plugin directory")
        custom = sandbox.home / "my plugins"
        check(sandbox.run(second, plugin_dir=custom) == 0, f"{SCRIPT} succeeds")
        check((custom / "xournalpp_htr" / "config.lua").is_file(), "plugin is there")

        print("Uninstall")
        check(sandbox.run(second, uninstall=True) == 0, f"{SCRIPT} succeeds")
        check(not sandbox.share.exists(), "the binary is gone")
        check(not sandbox.plugin.exists(), "the plugin is gone")

        if WINDOWS:
            if os.environ.get("GITHUB_ACTIONS"):
                print("User PATH")
                check_windows_path(sandbox, second)
        else:
            check(not sandbox.command.is_symlink(), "the command link is gone")

            print("Another `xournalpp_htr` on PATH")
            sandbox.command.write_text("not ours")
            check(sandbox.run(second) == 0, f"{SCRIPT} succeeds")
            check(sandbox.command.read_text() == "not ours", "it is not overwritten")
            check(sandbox.run(second, uninstall=True) == 0, "uninstall succeeds")
            check(sandbox.command.read_text() == "not ours", "it is not removed")

    print("Install test passed.")


if __name__ == "__main__":
    main()
