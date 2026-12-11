"""Names of the release zip of this machine (ADR 009)."""

import platform

OPERATING_SYSTEMS = {"Linux": "linux", "Windows": "windows"}
ARCHITECTURES = {"x86_64": "x86_64", "AMD64": "x86_64"}


def asset_name() -> str:
    """E.g. `xournalpp-htr-linux-x86_64.zip`."""
    system = OPERATING_SYSTEMS[platform.system()]
    machine = ARCHITECTURES.get(platform.machine(), platform.machine())
    return f"xournalpp-htr-{system}-{machine}.zip"
