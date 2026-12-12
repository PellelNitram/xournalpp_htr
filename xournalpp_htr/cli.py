"""The ``xournalpp_htr`` command (ADR 009).

Imports of the heavy libraries happen inside the subcommands that need them, so
that e.g. ``--help`` and ``setup`` start quickly.
"""

import argparse
import sys
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from xournalpp_htr.utils import (
    DEFAULT_PIPELINE,
    ISSUES_URL,
    REPORT_HINT,
    add_run_arguments,
)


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

    from xournalpp_htr.run_log import run_logged
    from xournalpp_htr.shortcuts import export_xournalpp_to_pdf_with_htr

    return run_logged(
        lambda: export_xournalpp_to_pdf_with_htr(args),
        args.get("log_file"),
        f"xournalpp_htr {get_version()}, pipeline {args['pipeline']}",
    )


def command_benchmark(args: dict) -> int:
    import contextlib
    import json

    import matplotlib

    matplotlib.use("Agg")

    from xournalpp_htr.benchmark import (
        format_result,
        result_as_dict,
        run_benchmark,
        write_html_report,
    )

    # The pipelines print progress; only the result belongs on stdout, so that
    # `--format json` can be parsed.
    with contextlib.redirect_stdout(sys.stderr):
        result = run_benchmark(
            args["pipeline"],
            collect_details=args["html_report"] is not None,
            dataset_version=args["dataset_version"],
            crop_analysis_dir=args["crop_analysis"],
        )
    if args["html_report"] is not None:
        write_html_report(result, args["html_report"])

    if args["format"] == "json":
        output = {
            "pipeline": args["pipeline"],
            "dataset_version": args["dataset_version"],
            **result_as_dict(result),
            "html_report": str(args["html_report"]) if args["html_report"] else None,
            "crop_analysis": (
                str(args["crop_analysis"]) if args["crop_analysis"] else None
            ),
        }
        print(json.dumps(output, indent=2))
        return 0

    print(f"Pipeline : {args['pipeline']}")
    print(f"Dataset  : {args['dataset_version'] or 'latest'}")
    print(format_result(result))
    if args["html_report"] is not None:
        print(f"Report   : {args['html_report']}")
    if args["crop_analysis"] is not None:
        print(f"Crops    : {args['crop_analysis'] / 'index.html'}")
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
    from xournalpp_htr.doctor import FAIL, OK, diagnose

    print(f"xournalpp_htr {get_version()}")
    findings = diagnose(args["plugin_dir"])
    for status, message in findings:
        print(f"[{status:4}] {message}")
    if any(status != OK for status, _ in findings):
        print(f"\nStill stuck? Report it with this output at {ISSUES_URL}")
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

    benchmark = add(
        "benchmark",
        command_benchmark,
        "Score a pipeline on the xournalpp_htr_benchmark dataset.",
    )
    benchmark.add_argument(
        "-p", "--pipeline", default=DEFAULT_PIPELINE, help="The pipeline to benchmark."
    )
    benchmark.add_argument(
        "-f", "--format", choices=["human", "json"], default="human", help="Output."
    )
    benchmark.add_argument(
        "-d",
        "--dataset-version",
        help=(
            "Git tag or commit hash selecting the dataset revision. "
            "Defaults to the latest version."
        ),
    )
    benchmark.add_argument(
        "-o",
        "--html-report",
        type=Path,
        help=(
            "Write a self-contained HTML report with page renders, prediction "
            "overlays and per-word analysis to this file. Slower, as it enables "
            "the extra analysis."
        ),
    )
    benchmark.add_argument(
        "--crop-analysis",
        type=Path,
        help=(
            "Write the crop analysis to this directory: every detector crop, the "
            "recognizer network input made from it and the ground truth box, plus "
            "page overviews, manifest.csv and index.html. Only for detector + word "
            "recognizer pipelines."
        ),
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
    try:
        code = args["function"](args)
    except Exception:
        traceback.print_exc()
        print(REPORT_HINT, file=sys.stderr)
        code = 1
    sys.exit(code)
