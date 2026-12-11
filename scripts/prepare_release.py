"""Put the assets of a release into a folder (ADR 009).

The zips, their checksums and the `install.sh` and `install.ps1` that install
this version.

    prepare_release.py <version> <folder with the zips> <new folder>
"""

import hashlib
import shutil
import sys
from pathlib import Path

PACKAGING = Path(__file__).resolve().parent.parent / "packaging"
INSTALL_SCRIPTS = ("install.sh", "install.ps1")
PLACEHOLDER = "__VERSION__"


def prepare(version: str, zips: Path, assets: Path) -> None:
    assets.mkdir(parents=True)
    sums = []
    for zip_path in sorted(zips.glob("xournalpp-htr-*.zip")):
        shutil.copy(zip_path, assets)
        digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        sums.append(f"{digest}  {zip_path.name}\n")
    (assets / "SHA256SUMS").write_text("".join(sums))
    for name in INSTALL_SCRIPTS:
        script = (PACKAGING / name).read_text(encoding="utf-8")
        # Only the first one, the version of the script itself.
        with (assets / name).open("w", encoding="utf-8", newline="") as file:
            file.write(script.replace(PLACEHOLDER, version, 1))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    prepare(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
