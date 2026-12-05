"""Script to benchmark HTR pipeline against the xournalpp_htr_benchmark dataset."""

import argparse
import json
from pathlib import Path

from xournalpp_htr.benchmark import run_benchmark, write_html_report


def parse_arguments(cli_string: None | str = None):
    """Parse arguments from command line."""
    parser = argparse.ArgumentParser(
        description="Benchmark an HTR pipeline against the xournalpp_htr_benchmark dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-p",
        "--pipeline",
        type=str,
        required=False,
        default="2026-11-23_online_word_detector_hub_simple_htr_ondb_beam_vocab",
        help="The pipeline to benchmark.",
    )
    parser.add_argument(
        "-f",
        "--format",
        type=str,
        choices=["human", "json"],
        default="human",
        help="Output format.",
    )
    parser.add_argument(
        "-d",
        "--dataset-version",
        type=str,
        required=False,
        default=None,
        help=(
            "Git tag or commit hash selecting the benchmark dataset revision. "
            "Defaults to the latest version."
        ),
    )
    parser.add_argument(
        "-o",
        "--html-report",
        type=Path,
        required=False,
        default=None,
        help=(
            "Write a self-contained HTML report with page renders, prediction "
            "overlays and per-word analysis to this file. Passing it enables the "
            "extra analysis, which is slower; omitting it keeps the plain run."
        ),
    )
    parser.add_argument(
        "--crop-analysis",
        type=Path,
        required=False,
        default=None,
        help=(
            "Write the crop analysis to this directory: every detector crop, "
            "the recognizer network input made from it and the ground truth box, "
            "plus page overviews, manifest.csv and index.html. Only for "
            "detector + word recognizer pipelines; omitting it skips the analysis."
        ),
    )
    return vars(
        parser.parse_args(cli_string.split() if cli_string is not None else None)
    )


if __name__ == "__main__":
    args = parse_arguments()
    result = run_benchmark(
        args["pipeline"],
        collect_details=args["html_report"] is not None,
        dataset_version=args["dataset_version"],
        crop_analysis_dir=args["crop_analysis"],
    )

    if args["html_report"] is not None:
        write_html_report(result, args["html_report"])

    if args["format"] == "json":
        print(
            json.dumps(
                {
                    "pipeline": args["pipeline"],
                    "dataset_version": args["dataset_version"],
                    "precision": result.precision,
                    "recall": result.recall,
                    "cer": result.cer,
                    "cer_case_insensitive": result.cer_case_insensitive,
                    "recall_times_accuracy": result.recall_times_accuracy,
                    "word_accuracy": result.word_accuracy,
                    "exact_recall": result.exact_recall,
                    "exact_recall_ci": result.exact_recall_ci,
                    "within_one_edit_recall": result.within_one_edit_recall,
                    "within_one_edit_recall_ci": result.within_one_edit_recall_ci,
                    "n_exact": result.n_exact,
                    "n_within_one_edit": result.n_within_one_edit,
                    "n_gt_words": result.n_gt_words,
                    "n_predicted_words": result.n_predicted_words,
                    "n_matched": result.n_matched,
                    "html_report": str(args["html_report"])
                    if args["html_report"]
                    else None,
                    "crop_analysis": str(args["crop_analysis"])
                    if args["crop_analysis"]
                    else None,
                },
                indent=2,
            )
        )
    else:
        print(f"Pipeline : {args['pipeline']}")
        print(f"Dataset  : {args['dataset_version'] or 'latest'}")
        print(
            f"Precision: {result.precision:.1%}  ({result.n_matched}/{result.n_predicted_words} predictions matched)"
        )
        print(
            f"Recall   : {result.recall:.1%}  ({result.n_matched}/{result.n_gt_words} GT words matched)"
        )
        print(f"CER      : {result.cer:.1%}  (case-sensitive)")
        print(f"CER      : {result.cer_case_insensitive:.1%}  (case-insensitive)")
        print(f"R×(1-CER): {result.recall_times_accuracy:.1%}  (recall × (1 − CER_ci))")
        print(
            f"Word Acc : {result.word_accuracy:.1%}  ({round(result.word_accuracy * result.n_matched)}/{result.n_matched} matched words)"
        )
        print(
            f"Exact rec: {result.exact_recall:.1%}  ({result.n_exact}/{result.n_gt_words} GT words found and read "
            f"exactly, case-insensitive; 95% CI {result.exact_recall_ci[0]:.1%}-{result.exact_recall_ci[1]:.1%})"
        )
        print(
            f"≤1 edit  : {result.within_one_edit_recall:.1%}  ({result.n_within_one_edit}/{result.n_gt_words} GT words "
            f"found and read within one edit; 95% CI {result.within_one_edit_recall_ci[0]:.1%}-{result.within_one_edit_recall_ci[1]:.1%})"
        )
        if args["html_report"] is not None:
            print(f"Report   : {args['html_report']}")
        if args["crop_analysis"] is not None:
            print(f"Crops    : {args['crop_analysis'] / 'index.html'}")
