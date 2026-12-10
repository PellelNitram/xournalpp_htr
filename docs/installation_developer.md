# Development installation

1. Perform the same installation steps as described in the [user installation manual](installation_user.md).
2. Then, install developer dependencies: `uv sync --extra dev`.

## Building the release binary

On Linux, with Docker installed:

```bash
make build-binary        # dist/xournalpp-htr-linux-<arch>.zip
make smoke-test-binary   # runs it in a container without Python and Xournal++
make install-test        # installs, updates and uninstalls it in a temporary home
```

`make install-local` installs the built zip for your own user, as a release
would; the plugin then calls the binary instead of your checkout until you run
`uv run xournalpp_htr setup` again. Undo it with
`bash packaging/install.sh --uninstall`, which also removes the plugin.

CI runs the same targets (except `install-local`) and `make check-plugin-syntax` on every pull request;
the zip is attached to the workflow run
([ADR 009](ADRs/009_distribution_via_prebuilt_binary_and_curl_installer.md)).

## Releases

| What | When | How |
|---|---|---|
| `nightly` pre-release | Every push to `master` that passes the checks | Automatic |
| Release `YYYY.MM.PATCH` | 1st of the month, if there are new commits | Automatic |
| Hotfix release | On demand | GitHub → *Actions* → *Release* → *Run workflow* on `master` |

`scripts/next_calver.sh` prints the version the next release would get (run
`git fetch --tags` first). To roll back, install an older release with its own
`install.sh`. GitHub pauses scheduled workflows of a repository without activity
for 60 days; re-enable the workflow on the *Actions* page then.

