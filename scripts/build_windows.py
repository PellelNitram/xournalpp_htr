"""Build the Windows release zip in `dist/` (ADR 009), for `make build-binary`.

Counterpart of `packaging/build_linux.sh`, which runs in a container; Windows
builds natively. Set `RELEASE_VERSION` to name the build (default `dev`).
"""

import os
import shutil
import subprocess
import zipfile
from pathlib import Path

from release_assets import asset_name

REPOSITORY = Path(__file__).resolve().parent.parent
WORK = REPOSITORY / "build" / "windows"


def run(command, **kwargs) -> None:
    subprocess.run([str(part) for part in command], check=True, **kwargs)


def main() -> None:
    version = os.environ.get("RELEASE_VERSION", "dev")
    commit = subprocess.check_output(
        ["git", "rev-parse", "--short=7", "HEAD"], text=True, cwd=REPOSITORY
    ).strip()

    # A copy, so that the build writes nothing into the repository but the result.
    shutil.rmtree(WORK, ignore_errors=True)
    source = WORK / "source"
    source.mkdir(parents=True)
    for name in ("pyproject.toml", "uv.lock", "README.md", "xournalpp_htr.spec"):
        shutil.copy(REPOSITORY / name, source)
    ignore = shutil.ignore_patterns("__pycache__")
    for name in ("xournalpp_htr", "plugin"):
        shutil.copytree(REPOSITORY / name, source / name, ignore=ignore)
    (source / "xournalpp_htr" / "_version.py").write_text(
        f'VERSION = "{version}"\nCOMMIT = "{commit}"\n'
    )

    environment = {
        key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"
    }
    environment["UV_PROJECT_ENVIRONMENT"] = str(WORK / "venv")
    environment["UV_PYTHON"] = "3.11"
    run(
        ["uv", "sync", "--frozen", "--no-dev", "--group", "build", "--no-editable"],
        cwd=source,
        env=environment,
    )
    run(
        [WORK / "venv" / "Scripts" / "pyinstaller.exe", "--noconfirm"]
        + ["--log-level", "WARN", "xournalpp_htr.spec"],
        cwd=source,
        env=environment,
    )

    # Release layout (ADR 009): the bundle and the plugin next to each other.
    bundle = source / "dist" / "xournalpp_htr"
    zip_path = REPOSITORY / "dist" / asset_name()
    zip_path.parent.mkdir(exist_ok=True)
    partial = zip_path.with_name(zip_path.name + ".part")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(bundle.rglob("*")):
            archive.write(file, Path("xournalpp_htr") / file.relative_to(bundle))
        for name in ("main.lua", "plugin.ini"):
            archive.write(source / "plugin" / name, Path("plugin") / name)
    partial.replace(zip_path)
    print(f"Built {zip_path.relative_to(REPOSITORY)}")


if __name__ == "__main__":
    main()
