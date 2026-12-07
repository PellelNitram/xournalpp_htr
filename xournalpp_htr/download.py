"""``xournalpp_htr download``: fetch a pipeline's models ahead of use."""

import logging
from pathlib import Path

from xournalpp_htr.installation import Installation, is_supported


def _pipeline_files(pipeline: str) -> list[tuple[str, str]]:
    # Importing the models warns that `kenlm` is missing, which is irrelevant here.
    logging.getLogger("pyctcdecode").setLevel(logging.ERROR)
    from xournalpp_htr.models import pipeline_files

    return pipeline_files(pipeline)


def cache_dirs(installations: list[Installation]) -> list[Path | None]:
    """The HF Hub caches to fill; `None` is the host's default cache."""
    supported = [i for i in installations if is_supported(i)]
    return list(dict.fromkeys(i.hf_cache for i in supported)) or [None]


def missing_files(pipeline: str, cache_dir: Path | None) -> list[tuple[str, str]]:
    """The pipeline's files that are not in the cache."""
    from huggingface_hub import try_to_load_from_cache

    return [
        (repo_id, filename)
        for repo_id, filename in _pipeline_files(pipeline)
        if not isinstance(
            try_to_load_from_cache(repo_id, filename, cache_dir=cache_dir), str
        )
    ]


def download_pipeline(pipeline: str, cache_dir: Path | None) -> None:
    """Download the pipeline's files into the cache."""
    from huggingface_hub import hf_hub_download

    for repo_id, filename in _pipeline_files(pipeline):
        hf_hub_download(repo_id, filename, cache_dir=cache_dir)
    print(
        f"Models of {pipeline} are in {cache_dir or 'the default Hugging Face cache'}."
    )
