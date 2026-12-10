"""Install test of the release zip (ADR 009), used by `make install-test`.

Runs `packaging/install.sh` the way users do, in a throwaway home directory: a
download install, an aborted one with a wrong checksum, an update, an install
with `--from-zip` and the uninstall. The release is served from local files.
"""

import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from xournalpp_htr.installation import read_config

REPOSITORY = Path(__file__).resolve().parent.parent
INSTALL_SH = REPOSITORY / "packaging" / "install.sh"
PREPARE_RELEASE = REPOSITORY / "packaging" / "prepare_release.sh"
ASSET = f"xournalpp-htr-linux-{platform.machine()}.zip"
ZIP = REPOSITORY / "dist" / ASSET


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Install test failed: {message}")
    print(f"  ok: {message}")


class Sandbox:
    def __init__(self, root: Path) -> None:
        self.releases = root / "releases"
        self.home = root / "home"
        # As left by a native Xournal++ that was started once.
        (self.home / ".config" / "xournalpp").mkdir(parents=True)
        self.share = self.home / ".local" / "share" / "xournalpp-htr"
        self.plugin = self.home / ".config/xournalpp/plugins/xournalpp_htr"
        self.command = self.home / ".local" / "bin" / "xournalpp_htr"
        self.env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("XDG_", "HF_"))
        }
        self.env["HOME"] = str(self.home)
        self.env["PATH"] = f"{self.command.parent}{os.pathsep}{self.env['PATH']}"
        self.env["XOURNALPP_HTR_BASE_URL"] = self.releases.as_uri()

    def publish(self, version: str, checksum: str | None = None) -> Path:
        """A release, made like a published one; returns its `install.sh`."""
        release = self.releases / version
        subprocess.run(
            [PREPARE_RELEASE, version, ZIP.parent, release],
            check=True,
        )
        if checksum is not None:
            (release / "SHA256SUMS").write_text(f"{checksum}  {ASSET}\n")
        return release / "install.sh"

    def run(self, script: Path, *arguments: str) -> int:
        # Piped into bash, as with `curl ... | bash`.
        return subprocess.run(
            ["bash", "-s", "--", *arguments], input=script.read_bytes(), env=self.env
        ).returncode

    def check_install(self, version: str) -> None:
        current = self.share / "current"
        check(os.readlink(current) == version, f"`current` points at {version}")
        versions = sorted(p.name for p in self.share.iterdir() if p != current)
        check(versions == [version], f"only {version} is left: {versions}")
        for name in ("main.lua", "plugin.ini", "config.lua"):
            check((self.plugin / name).is_file(), f"plugin has {name}")
        executable = current / "xournalpp_htr" / "xournalpp_htr"
        configured = read_config(self.plugin / "config.lua")["htr_executable"]
        check(configured == str(executable), f"plugin calls {executable}")
        # By name, as a user would: the link on PATH.
        check(self.command.resolve() == executable.resolve(), "command is linked")
        # Only the native install: what else this machine has must not matter.
        doctor = subprocess.run(
            ["xournalpp_htr", "doctor", "--plugin-dir", self.plugin.parent],
            env=self.env,
        )
        check(doctor.returncode == 0, "`doctor` passes")
        setup = subprocess.run(["xournalpp_htr", "setup"], env=self.env)
        again = read_config(self.plugin / "config.lua")["htr_executable"]
        check(
            setup.returncode == 0 and again == configured,
            "`setup` through the link keeps the plugin's path",
        )


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)  # keep order with install.sh
    if not ZIP.is_file():
        raise SystemExit(f"{ZIP} not found; run `make build-binary` first.")
    with tempfile.TemporaryDirectory() as directory:
        sandbox = Sandbox(Path(directory))

        print("Install")
        first = sandbox.publish("2000.01.0")
        check(sandbox.run(first) == 0, "install.sh succeeds")
        sandbox.check_install("2000.01.0")
        binary = sandbox.share / "current" / "xournalpp_htr" / "xournalpp_htr"
        printed = subprocess.check_output([binary, "--version"], text=True).strip()
        # The version of the build, not the one of the fake release.
        check(
            bool(re.fullmatch(r"\S+ \([0-9a-f]{7,}\)", printed)), f"version {printed}"
        )

        print("Wrong checksum")
        broken = sandbox.publish("2000.01.1", "0" * 64)
        check(sandbox.run(broken) != 0, "install.sh aborts")
        sandbox.check_install("2000.01.0")

        print("Update")
        second = sandbox.publish("2000.02.0")
        check(sandbox.run(second) == 0, "install.sh succeeds")
        sandbox.check_install("2000.02.0")

        print("Install from a local zip")
        check(sandbox.run(INSTALL_SH, "--from-zip", str(ZIP)) == 0, "succeeds")
        sandbox.check_install("local")

        print("Install into a given plugin directory")
        custom = sandbox.home / "my plugins"
        code = sandbox.run(second, "--plugin-dir", str(custom))
        check(code == 0, "install.sh succeeds")
        check((custom / "xournalpp_htr" / "config.lua").is_file(), "plugin is there")

        print("Uninstall")
        check(sandbox.run(second, "--uninstall") == 0, "install.sh succeeds")
        check(not sandbox.share.exists(), "the binary is gone")
        check(not sandbox.plugin.exists(), "the plugin is gone")
        check(not sandbox.command.is_symlink(), "the command link is gone")

        print("Another `xournalpp_htr` on PATH")
        sandbox.command.write_text("not ours")
        check(sandbox.run(second) == 0, "install.sh succeeds")
        check(sandbox.command.read_text() == "not ours", "it is not overwritten")
        check(sandbox.run(second, "--uninstall") == 0, "uninstall succeeds")
        check(sandbox.command.read_text() == "not ours", "it is not removed")

    print("Install test passed.")


if __name__ == "__main__":
    main()
