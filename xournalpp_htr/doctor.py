"""``xournalpp_htr doctor``: health check of an installation (ADR 009)."""

import re
import urllib.error
import urllib.request
from pathlib import Path

from xournalpp_htr import installation as inst
from xournalpp_htr.download import missing_files
from xournalpp_htr.run_log import LOG_NAME, last_failure
from xournalpp_htr.utils import DEFAULT_PIPELINE

OK = "OK"
WARN = "WARN"
FAIL = "FAIL"

MINIMUM_XOURNALPP = (1, 2)  # first version with `app.export`

Finding = tuple[str, str]


def xournalpp_version(kind: str) -> str | None:
    """Version of the installed Xournal++, if it can be told."""
    if kind == inst.NATIVE:
        executable = inst.native_executable()
        output = executable and inst.run_command([executable, "--version"])
        pattern = r"[Xx]ournal(?:pp|\+\+)\s+(\d+(?:\.\d+)+)"
    elif kind == inst.FLATPAK:
        output = inst.run_command(["flatpak", "info", inst.FLATPAK_APP_ID])
        pattern = r"Version:\s*(\d+(?:\.\d+)+)"
    else:
        output = inst.run_command(["snap", "list", "xournalpp"])
        pattern = r"^xournalpp\s+(\d+(?:\.\d+)+)"
    match = re.search(pattern, output or "", re.MULTILINE)
    return match.group(1) if match else None


def hub_reachable() -> bool:
    try:
        urllib.request.urlopen("https://huggingface.co", timeout=10).close()
    except urllib.error.HTTPError:
        return True  # it answered
    except OSError:
        return False
    return True


def check_xournalpp(installation: inst.Installation) -> Finding:
    kind = installation.kind
    version = xournalpp_version(kind)
    if version is None:
        return WARN, f"{kind}: cannot tell the Xournal++ version (need >= 1.2)."
    if tuple(int(part) for part in version.split(".")[:2]) < MINIMUM_XOURNALPP:
        return FAIL, f"{kind}: Xournal++ {version} is too old; update to 1.2 or later."
    return OK, f"{kind}: Xournal++ {version}."


def check_plugin(installation: inst.Installation, home: Path) -> list[Finding]:
    kind = installation.kind
    if not inst.is_supported(installation):
        return [(WARN, "snap: not supported in developer mode.")]

    folder = installation.plugin_folder
    fix = "run `xournalpp_htr setup`"
    missing = [
        name
        for name in (*inst.PLUGIN_FILES, "config.lua")
        if not (folder / name).is_file()
    ]
    if missing:
        return [(FAIL, f"{kind}: {', '.join(missing)} missing in {folder}; {fix}.")]

    findings = [(OK, f"{kind}: plugin installed in {folder}.")]
    executable = inst.read_config(folder / "config.lua").get("htr_executable")
    if not executable:
        findings.append((FAIL, f"{kind}: config.lua has no htr_executable; {fix}."))
    elif not Path(executable).is_file():
        findings.append((FAIL, f"{kind}: {executable} does not exist; {fix}."))
    elif kind == inst.SNAP and not Path(executable).is_relative_to(
        inst.snap_binary_dir(home)
    ):
        findings.append((FAIL, f"snap: cannot execute {executable}; {fix}."))
    else:
        findings.append((OK, f"{kind}: plugin calls {executable}."))
    return findings


def check_last_run(installation: inst.Installation) -> list[Finding]:
    """The end of the log of the plugin's last run, if that run failed."""
    log_file = installation.plugin_folder / LOG_NAME
    failure = last_failure(log_file)
    if failure is None:
        return []
    kind = installation.kind
    return [(WARN, f"{kind}: the last run failed ({log_file}):\n{failure}")]


def check_models(installation: inst.Installation) -> Finding:
    kind = installation.kind
    config = installation.plugin_folder / "config.lua"
    values = inst.read_config(config) if config.is_file() else {}
    pipeline = values.get("pipeline")
    if not pipeline or pipeline == "dummy":  # the old config.lua's placeholder
        pipeline = DEFAULT_PIPELINE
    try:
        missing = missing_files(pipeline, installation.hf_cache)
    except NotImplementedError:
        return FAIL, f"{kind}: unknown pipeline {pipeline!r} in {config}."
    if not missing:
        return OK, f"{kind}: models of {pipeline} are cached."
    command = f"`xournalpp_htr download -p {pipeline}`"
    if kind == inst.FLATPAK:
        # No network in the sandbox: the plugin cannot fetch them itself.
        return FAIL, f"flatpak: models of {pipeline} are missing; run {command}."
    return (
        WARN,
        f"{kind}: models of {pipeline} download on first use, or run {command}.",
    )


def diagnose(
    plugins_dir: Path | None = None, home: Path | None = None
) -> list[Finding]:
    home = home or Path.home()
    installations = inst.select_installations(plugins_dir, home)
    findings = []
    if not installations:
        findings.append((WARN, "No Xournal++ found; install version 1.2 or later."))
        installations = [inst.make_installation(inst.NATIVE, home)]
    else:
        findings += [check_xournalpp(i) for i in installations]
    for installation in installations:
        findings += check_plugin(installation, home)
        findings += check_last_run(installation)
        if inst.is_supported(installation):
            findings.append(check_models(installation))
    if hub_reachable():
        findings.append((OK, "Hugging Face Hub is reachable."))
    else:
        findings.append((WARN, "Hugging Face Hub is not reachable; check the network."))
    return findings
