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
