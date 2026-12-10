"""The ``xournalpp_htr`` command (ADR 009).

Imports of the heavy libraries happen inside the subcommands that need them, so
that e.g. ``--help`` and ``setup`` start quickly.
"""

import argparse
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from xournalpp_htr.utils import DEFAULT_PIPELINE, add_run_arguments


def get_version() -> str:
    """Release and commit of the binary, or the package version otherwise."""
    try:
        # Written by the build of the binary.
        from xournalpp_htr._version import COMMIT, VERSION
    except ImportError:
        try:
            return version("xournalpp-htr")
        except PackageNotFoundError:
            return "unknown"
    return f"{VERSION} ({COMMIT})"


def command_run(args: dict) -> int:
    import matplotlib

    # `run` only writes files. A windowing backend would crash where there is no
    # usable X display, e.g. in Flatpak Xournal++ on Wayland.
    matplotlib.use("Agg")

    from xournalpp_htr.shortcuts import export_xournalpp_to_pdf_with_htr

    export_xournalpp_to_pdf_with_htr(args)
    return 0


def command_setup(args: dict) -> int:
    from xournalpp_htr import installation as inst

    plugins_dir = args["plugin_dir"]
    installations = inst.select_installations(plugins_dir)

    if args["remove"]:
        if plugins_dir is None:
            # Also look where we may have installed before Xournal++ was removed.
            home = Path.home()
            kinds = {i.kind for i in installations}
            installations += [
                inst.make_installation(kind, home)
                for kind in (inst.NATIVE, inst.FLATPAK, inst.SNAP)
                if kind not in kinds
            ]
        for installation in installations:
            if inst.remove_plugin(installation):
                print(f"{installation.kind}: removed the plugin.")
        return 0

    if not installations:
        installations = [inst.make_installation(inst.NATIVE, Path.home())]
        print("No Xournal++ found; installing the plugin for a native Xournal++.")

    failed = False
    for installation in installations:
        try:
            folder = inst.install_plugin(installation)
        except inst.SetupError as error:
            print(f"{installation.kind}: {error}", file=sys.stderr)
            # An unsupported install does not fail the others.
            failed = failed or len(installations) == 1
            continue
        print(f"{installation.kind}: installed the plugin in {folder}.")
        if installation.kind == inst.FLATPAK:
            print(
                "flatpak: Xournal++ has no network access, downloading the models now."
            )
            config = inst.read_config(folder / "config.lua")
            failed |= (
                _download(config.get("pipeline") or DEFAULT_PIPELINE, [installation])
                != 0
            )
    return int(failed)


def _download(pipeline: str, installations: list) -> int:
    from xournalpp_htr.download import cache_dirs, download_pipeline

    try:
        for cache_dir in cache_dirs(installations):
            download_pipeline(pipeline, cache_dir)
    except Exception as error:  # network, disk, unknown pipeline
        print(f"Download failed: {error}", file=sys.stderr)
        return 1
    return 0


def command_download(args: dict) -> int:
    from xournalpp_htr.installation import detect_installations

    return _download(args["pipeline"], detect_installations())


def command_doctor(args: dict) -> int:
    from xournalpp_htr.doctor import FAIL, diagnose

    print(f"xournalpp_htr {get_version()}")
    findings = diagnose(args["plugin_dir"])
    for status, message in findings:
        print(f"[{status:4}] {message}")
    return int(any(status == FAIL for status, _ in findings))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xournalpp_htr",
        description="Handwritten text recognition for Xournal++.",
    )
    parser.add_argument("--version", action="version", version=get_version())
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add(name: str, function, help_text: str) -> argparse.ArgumentParser:
        sub = subparsers.add_parser(
            name,
            help=help_text,
            description=help_text,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        sub.set_defaults(function=function)
        return sub

    add_run_arguments(add("run", command_run, "Create a searchable PDF."))

    setup = add("setup", command_setup, "Install the plugin into Xournal++.")
    setup.add_argument(
        "--remove", action="store_true", help="Remove the plugin instead."
    )

    download = add("download", command_download, "Download a pipeline's models.")
    download.add_argument(
        "-p", "--pipeline", default=DEFAULT_PIPELINE, help="The pipeline."
    )

    doctor = add("doctor", command_doctor, "Check the installation.")
    for sub in (setup, doctor):
        sub.add_argument(
            "--plugin-dir",
            type=Path,
            help="Xournal++'s plugins directory, if it is not found automatically.",
        )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = vars(build_parser().parse_args(argv))
    sys.exit(args["function"](args))
