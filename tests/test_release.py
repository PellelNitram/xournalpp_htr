"""The release scripts of ADR 009; GitHub itself is replaced by a stub."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(os.name == "nt", reason="bash scripts, Linux release")


def run(command, cwd, **env):
    return subprocess.run(
        command,
        cwd=cwd,
        env=os.environ | env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def repository(tmp_path):
    """A git repository with one commit."""
    path = tmp_path / "repository"
    path.mkdir()
    run(["git", "init", "-q"], path)
    commit(path)
    return path


def commit(repository):
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    options = ["--allow-empty", "--no-gpg-sign", "-q", "-m", "commit"]
    run(["git", *identity, "commit", *options], repository)


def tag(repository, name):
    run(["git", "-c", "tag.gpgSign=false", "tag", name], repository)


def next_calver(repository, month="2026.12"):
    script = REPOSITORY / "scripts" / "next_calver.sh"
    return run([script], repository, CALVER_MONTH=month)


def test_first_release(repository):
    tag(repository, "v1.0.0")  # not a CalVer tag
    assert next_calver(repository) == "2026.12.0"


def test_same_month_bumps_the_patch(repository):
    for patch in (0, 2, 10):
        tag(repository, f"2026.12.{patch}")
    commit(repository)
    assert next_calver(repository) == "2026.12.11"


def test_new_month_starts_at_zero(repository):
    tag(repository, "2026.12.3")
    commit(repository)
    assert next_calver(repository, "2027.01") == "2027.01.0"


def test_no_release_without_new_commits(repository):
    tag(repository, "2026.12.0")
    tag(repository, "nightly")
    assert next_calver(repository, "2027.01") == ""


def test_prepare_release(tmp_path):
    (tmp_path / "xournalpp-htr-linux-x86_64.zip").write_text("zip")
    (tmp_path / "xournalpp-htr-windows-x86_64.zip").write_text("other zip")
    assets = tmp_path / "assets"
    script = REPOSITORY / "scripts" / "prepare_release.py"

    run([sys.executable, script, "2026.12.0", tmp_path, assets], tmp_path)

    assert 'VERSION="2026.12.0"' in (assets / "install.sh").read_text()
    assert "$Version = '2026.12.0'" in (assets / "install.ps1").read_text()
    run(["sha256sum", "--check", "SHA256SUMS"], assets)
    assert len((assets / "SHA256SUMS").read_text().splitlines()) == 2


@pytest.fixture
def publish(repository, tmp_path):
    """Run `publish_release.sh` with a stub `gh`; return the calls of `gh`."""
    run(["git", "init", "-q", "--bare", tmp_path / "origin"], tmp_path)
    run(["git", "remote", "add", "origin", tmp_path / "origin"], repository)
    log = tmp_path / "gh.log"
    stub = tmp_path / "bin" / "gh"
    stub.parent.mkdir()
    # `release view` fails unless the release "exists".
    stub.write_text(
        f'#!/bin/sh\necho "$1 $2 $3 $*" >> "{log}"\n'
        '[ "$2" != view ] || [ -n "$RELEASE_EXISTS" ]\n'
    )
    stub.chmod(0o755)
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "install.sh").touch()

    def publish(version, release_exists=False):
        log.write_text("")
        run(
            [REPOSITORY / "packaging" / "publish_release.sh", version, assets],
            repository,
            PATH=f"{stub.parent}{os.pathsep}{os.environ['PATH']}",
            GITHUB_REPOSITORY="owner/project",
            RELEASE_EXISTS="yes" if release_exists else "",
        )
        return log.read_text()

    return publish


def test_publish_nightly_moves_the_tag_and_replaces_the_assets(
    publish, repository, tmp_path
):
    assert "release create nightly" in publish("nightly")
    commit(repository)

    calls = publish("nightly", release_exists=True)

    assert "release upload nightly" in calls and "--clobber" in calls
    assert "release edit nightly" in calls and "--prerelease" in calls
    head = run(["git", "rev-parse", "HEAD"], repository)
    assert run(["git", "rev-parse", "nightly"], tmp_path / "origin") == head


def test_publish_release(publish, repository):
    tag(repository, "2026.11.0")
    commit(repository)

    calls = publish("2026.12.0")

    assert "release create 2026.12.0" in calls
    download = "https://github.com/owner/project/releases/download/2026.12.0"
    assert f"curl -fsSL {download}/install.sh | bash" in calls
    assert f"DownloadString('{download}/install.ps1'))\"" in calls
    assert f"--target {run(['git', 'rev-parse', 'HEAD'], repository)}" in calls
    assert "--notes-start-tag 2026.11.0" in calls
    assert "--prerelease" not in calls
