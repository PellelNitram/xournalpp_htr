"""The `xournalpp_htr` command: plugin installation, download and doctor."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import matplotlib
import numpy as np
import pymupdf
import pytest

from xournalpp_htr import cli, doctor, inference_models, models
from xournalpp_htr import installation as inst
from xournalpp_htr.documents import StrokesDocument
from xournalpp_htr.download import cache_dirs
from xournalpp_htr.utils import (
    DEFAULT_PIPELINE,
    child_env,
    export_to_pdf_with_xournalpp,
)


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An empty home directory on a machine without any Xournal++."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(inst.shutil, "which", lambda name: None)
    real_exists = Path.exists
    monkeypatch.setattr(
        Path,
        "exists",
        lambda self: not str(self).startswith("/snap/") and real_exists(self),
    )
    return home


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    """Pretend to be the released binary, unpacked as in the release layout."""
    release = tmp_path / "release"
    bundle = release / "xournalpp_htr"
    (bundle / "_internal").mkdir(parents=True)
    (bundle / "_internal" / "lib.so").write_text("lib")
    executable = bundle / "xournalpp_htr"
    executable.write_text("binary")
    (release / "plugin").mkdir()
    for name in inst.PLUGIN_FILES:
        (release / "plugin" / name).write_text(name)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))
    return executable


def kinds(installations):
    return [i.kind for i in installations]


def test_detects_nothing_on_an_empty_home(home):
    assert inst.detect_installations() == []


def test_detects_native_flatpak_and_snap(home):
    (home / ".config" / "xournalpp").mkdir(parents=True)
    inst.flatpak_data_dir(home).mkdir(parents=True)
    inst.snap_data_dir(home).mkdir(parents=True)

    found = inst.detect_installations()

    assert kinds(found) == [inst.NATIVE, inst.FLATPAK, inst.SNAP]
    assert found[0].plugins_dir == home / ".config/xournalpp/plugins"
    assert found[0].hf_cache is None
    assert found[1].plugins_dir == (
        home / ".var/app/com.github.xournalpp.xournalpp/config/xournalpp/plugins"
    )
    assert found[2].plugins_dir == (
        home / "snap/xournalpp/current/.config/xournalpp/plugins"
    )


@pytest.mark.parametrize("kind", [inst.NATIVE, inst.FLATPAK, inst.SNAP])
def test_plugin_dir_override_keeps_the_kind(home, kind):
    plugins_dir = inst.make_installation(kind, home).plugins_dir

    assert kinds(inst.select_installations(plugins_dir)) == [kind]


def test_setup_in_developer_mode_and_remove(home):
    (home / ".config" / "xournalpp").mkdir(parents=True)
    folder = home / ".config/xournalpp/plugins/xournalpp_htr"

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["setup"])

    assert exit_info.value.code == 0
    assert {p.name for p in folder.iterdir()} == {*inst.PLUGIN_FILES, "config.lua"}
    executable = inst.read_config(folder / "config.lua")["htr_executable"]
    assert executable == inst.htr_executable().as_posix()

    with pytest.raises(SystemExit):
        cli.main(["setup", "--remove"])
    assert not folder.exists()


def test_setup_keeps_the_users_settings(home, tmp_path):
    config = tmp_path / "config.lua"
    config.write_text('_M.pipeline = "my_pipeline"\n_M.debug_HTR_command = true\n')

    inst.write_config(config, Path('/a path/with "quotes"/xournalpp_htr'))

    values = inst.read_config(config)
    assert values["pipeline"] == "my_pipeline"
    assert values["debug_HTR_command"] == "true"
    assert values["htr_executable"] == '/a path/with "quotes"/xournalpp_htr'


def test_setup_drops_the_old_placeholder_pipeline(tmp_path):
    config = tmp_path / "config.lua"
    config.write_text('_M.pipeline = "dummy"\n')

    inst.write_config(config, Path("/bin/xournalpp_htr"))

    assert inst.read_config(config)["pipeline"] == ""


def test_setup_for_flatpak_downloads_into_its_cache(home, monkeypatch):
    inst.flatpak_data_dir(home).mkdir(parents=True)
    calls = []
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        lambda repo_id, filename, cache_dir=None: calls.append(cache_dir),
    )

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["setup"])

    assert exit_info.value.code == 0
    assert len(calls) == len(models.pipeline_files(DEFAULT_PIPELINE))
    assert set(calls) == {inst.make_installation(inst.FLATPAK, home).hf_cache}


def test_setup_for_snap_is_refused_in_developer_mode(home, capsys):
    inst.snap_data_dir(home).mkdir(parents=True)

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["setup"])

    assert exit_info.value.code == 1
    assert "not supported in developer mode" in capsys.readouterr().err


def test_download_skips_snap_in_developer_mode(home):
    snap = inst.make_installation(inst.SNAP, home)
    flatpak = inst.make_installation(inst.FLATPAK, home)

    assert cache_dirs([snap, flatpak]) == [flatpak.hf_cache]
    assert cache_dirs([snap]) == [None]


def test_setup_for_snap_copies_the_binary(home, frozen):
    (inst.snap_data_dir(home) / "current").mkdir(parents=True)
    snap = inst.make_installation(inst.SNAP, home)
    copy_dir = inst.snap_binary_dir(home)

    folder = inst.install_plugin(snap)
    inst.install_plugin(snap)  # an update refreshes the copy

    assert (copy_dir / "_internal" / "lib.so").read_text() == "lib"
    assert inst.read_config(folder / "config.lua")["htr_executable"] == (
        (copy_dir / "xournalpp_htr").as_posix()
    )
    assert inst.remove_plugin(snap)
    assert not folder.exists() and not copy_dir.exists()
    assert frozen.exists()  # the installed binary itself stays


def test_doctor_healthy_and_broken(home, monkeypatch):
    (home / ".config" / "xournalpp").mkdir(parents=True)
    monkeypatch.setattr(doctor, "hub_reachable", lambda: True)
    monkeypatch.setattr(doctor, "xournalpp_version", lambda kind: "1.3.8")
    monkeypatch.setattr(doctor, "missing_files", lambda pipeline, cache: [])
    native = inst.make_installation(inst.NATIVE, home)

    broken = doctor.diagnose()
    assert any(s == doctor.FAIL and "xournalpp_htr setup" in m for s, m in broken)

    inst.install_plugin(native)
    assert {status for status, _ in doctor.diagnose()} == {doctor.OK}


def test_doctor_fails_for_flatpak_without_models(home, monkeypatch):
    monkeypatch.setattr(doctor, "missing_files", lambda pipeline, cache: [("r", "f")])
    flatpak = inst.make_installation(inst.FLATPAK, home)

    status, message = doctor.check_models(flatpak)

    assert status == doctor.FAIL
    assert "xournalpp_htr download" in message


@pytest.mark.parametrize(
    "version, status", [("1.1.1", "FAIL"), ("1.2.0", "OK"), (None, "WARN")]
)
def test_doctor_checks_the_xournalpp_version(home, monkeypatch, version, status):
    monkeypatch.setattr(doctor, "xournalpp_version", lambda kind: version)

    assert doctor.check_xournalpp(inst.make_installation("native", home))[0] == status


@pytest.mark.parametrize(
    "kind, output",
    [
        ("native", "xournalpp 1.3.7\n\u251c\u2500\u2500libgtk: 3.24.33\n"),
        ("native", "Xournal++ 1.1.1\n"),
        ("flatpak", "         Ref: app/x\n     Version: 1.3.8\n"),
        ("snap", "Name       Version  Rev\nxournalpp  1.3.8    126\n"),
    ],
)
def test_doctor_reads_the_version_output(monkeypatch, kind, output):
    monkeypatch.setattr(inst, "native_executable", lambda: "/usr/bin/xournalpp")
    monkeypatch.setattr(inst, "run_command", lambda command: output)

    assert doctor.xournalpp_version(kind) in ("1.3.7", "1.1.1", "1.3.8")


@pytest.mark.parametrize("pipeline", sorted(models.PIPELINE_MODELS))
def test_pipeline_files_match_what_the_pipeline_loads(pipeline, monkeypatch):
    loaded = set()
    model_classes = {
        m for classes, _ in models.PIPELINE_MODELS.values() for m in classes
    }
    uses_vocabulary = []

    for model_class in model_classes:
        mock = MagicMock()
        mock.from_pretrained.side_effect = (
            lambda m=model_class: loaded.add(m) or MagicMock()
        )
        mock.load_vocabulary.side_effect = lambda: uses_vocabulary.append(True) or []
        monkeypatch.setattr(models, model_class.__name__, mock)

    x = np.linspace(10, 90, 20)
    document = StrokesDocument([(x, np.full_like(x, 30.0))], width=100, height=60)
    models.compute_predictions(pipeline, document)

    expected_classes, expected_vocabulary = models.PIPELINE_MODELS[pipeline]
    assert loaded == set(expected_classes)
    assert bool(uses_vocabulary) == expected_vocabulary


@pytest.mark.parametrize(
    "model_class",
    sorted(
        {m for classes, _ in models.PIPELINE_MODELS.values() for m in classes},
        key=lambda m: m.__name__,
    ),
)
def test_declared_files_match_what_the_model_fetches(
    model_class, monkeypatch, tmp_path
):
    fetched = []
    monkeypatch.setattr(
        inference_models,
        "hf_hub_download",
        lambda repo_id, filename, revision=None: (
            fetched.append(filename) or str(tmp_path / "absent")
        ),
    )

    with pytest.raises(Exception):  # noqa: B017 - loading the absent file fails
        model_class.from_pretrained()

    assert tuple(fetched) == model_class.HF_FILES


def test_run_uses_a_backend_that_needs_no_display(monkeypatch):
    backends = []
    monkeypatch.setattr(
        "xournalpp_htr.shortcuts.export_xournalpp_to_pdf_with_htr",
        lambda args: backends.append(matplotlib.get_backend().lower()),
    )
    previous = matplotlib.get_backend()
    matplotlib.use("template")  # stands in for a backend that needs a display
    try:
        with pytest.raises(SystemExit):
            cli.main(["run", "-if", "notes.xopp", "-of", "notes.pdf"])
    finally:
        matplotlib.use(previous)

    assert backends == ["agg"]


@pytest.mark.slow  # runs the default pipeline, which needs its models
@pytest.mark.skipif(os.name == "nt", reason="the `xournalpp` stub is a shell script")
def test_run_end_to_end_on_wayland_without_x_display(
    get_path_to_minimal_test_data, tmp_path
):
    """The conditions inside Flatpak Xournal++ on Wayland (issue #201)."""
    exported = tmp_path / "exported.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page(width=612, height=792)
        pdf.save(exported)
    # Stands in for `xournalpp <input> -p <output>`.
    stub = tmp_path / "xournalpp"
    stub.write_text(
        f'#!/bin/sh\ncp "{exported}" "$3" && echo "PDF file successfully created" >&2\n'
    )
    stub.chmod(0o755)

    env = dict(os.environ)
    env.pop("DISPLAY", None)
    env.pop("MPLBACKEND", None)
    env["WAYLAND_DISPLAY"] = "wayland-0"
    env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"
    output = tmp_path / "searchable.pdf"

    result = subprocess.run(
        [sys.executable, "-m", "xournalpp_htr", "run"]
        + ["-if", str(get_path_to_minimal_test_data), "-of", str(output)],
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    with pymupdf.open(output) as pdf:
        assert pdf[0].get_text("words"), "the output has no text layer"


def test_run_with_input_pdf_does_not_call_xournalpp(
    get_path_to_minimal_test_data, tmp_path, monkeypatch
):
    rendered = tmp_path / "rendered.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page(width=612, height=792)
        pdf.save(rendered)
    monkeypatch.setattr(
        "xournalpp_htr.shortcuts.export_to_pdf_with_xournalpp",
        lambda *args: pytest.fail("xournalpp was called"),
    )
    monkeypatch.setattr(
        "xournalpp_htr.shortcuts.compute_predictions",
        lambda pipeline_name, document: {
            0: [models.WordPrediction("hello", xmin=10, xmax=90, ymin=10, ymax=30)]
        },
    )
    output = tmp_path / "searchable.pdf"

    with pytest.raises(SystemExit) as exit_info:
        cli.main(
            ["run", "-if", str(get_path_to_minimal_test_data), "-of", str(output)]
            + ["--input-pdf", str(rendered)]
        )

    assert exit_info.value.code == 0
    with pymupdf.open(output) as pdf:
        assert "hello" in pdf[0].get_text()


def test_xournalpp_gets_the_original_library_path(tmp_path, monkeypatch):
    # In the PyInstaller binary, `xournalpp` must not load the bundled libraries.
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/bundle/_internal")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/usr/local/lib")
    environments = []

    def fake_run(command, **kwargs):
        environments.append(kwargs["env"])
        (tmp_path / "out.pdf").touch()
        return subprocess.CompletedProcess(
            command, 0, stderr=b"PDF file successfully created"
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    (tmp_path / "in.xopp").touch()

    export_to_pdf_with_xournalpp(tmp_path / "in.xopp", tmp_path / "out.pdf")

    assert environments[0]["LD_LIBRARY_PATH"] == "/usr/local/lib"


def test_setup_points_the_plugin_at_the_current_link(frozen, tmp_path):
    # The layout of `install.sh`: <root>/<version>/ and <root>/current.
    root = tmp_path / "share"
    version = root / "2026.12.0"
    root.mkdir()
    frozen.parent.parent.rename(version)
    (root / "current").symlink_to(version.name)
    sys.executable = str(version / "xournalpp_htr" / "xournalpp_htr")

    assert inst.htr_executable() == root / "current/xournalpp_htr/xournalpp_htr"


def test_child_env_restores_the_library_path(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/bundle")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/system")

    assert child_env()["LD_LIBRARY_PATH"] == "/system"


def test_temporary_files_are_not_made_in_a_fixed_directory(monkeypatch, tmp_path):
    # `/tmp` does not exist on Windows.
    from xournalpp_htr import xio

    monkeypatch.setattr(xio.tempfile, "tempdir", str(tmp_path))

    assert xio.get_temporary_filename().parent == tmp_path


def _fake_result():
    from xournalpp_htr.benchmark import BenchmarkResult

    return BenchmarkResult(
        precision=0.9,
        recall=0.8,
        cer=0.2,
        cer_case_insensitive=0.1,
        recall_times_accuracy=0.72,
        word_accuracy=0.9,
        n_gt_words=10,
        n_predicted_words=9,
        n_matched=8,
        n_exact=6,
        n_within_one_edit=7,
        exact_recall_ci=(0.4, 0.8),
        within_one_edit_recall_ci=(0.5, 0.9),
    )


def test_benchmark_prints_json_with_the_score_of_the_gate(monkeypatch, capsys):
    calls = []

    def fake_run_benchmark(pipeline, **kwargs):
        calls.append((pipeline, kwargs))
        print("Page 1 is empty. Skipping HTR.")  # progress of the pipelines
        return _fake_result()

    monkeypatch.setattr("xournalpp_htr.benchmark.run_benchmark", fake_run_benchmark)

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["benchmark", "-p", "some_pipeline", "-f", "json", "-d", "v1"])

    assert exit_info.value.code == 0
    output = json.loads(capsys.readouterr().out)
    assert output["pipeline"] == "some_pipeline"
    assert output["dataset_version"] == "v1"
    assert output["recall_times_accuracy"] == 0.72
    assert output["exact_recall_ci"] == [0.4, 0.8]
    assert calls == [
        (
            "some_pipeline",
            {
                "collect_details": False,
                "dataset_version": "v1",
                "crop_analysis_dir": None,
            },
        )
    ]


def test_benchmark_prints_text_by_default(monkeypatch, capsys):
    monkeypatch.setattr(
        "xournalpp_htr.benchmark.run_benchmark", lambda *a, **k: _fake_result()
    )

    with pytest.raises(SystemExit):
        cli.main(["benchmark"])

    output = capsys.readouterr().out
    assert f"Pipeline : {DEFAULT_PIPELINE}" in output
    assert "R×(1-CER): 72.0%" in output
