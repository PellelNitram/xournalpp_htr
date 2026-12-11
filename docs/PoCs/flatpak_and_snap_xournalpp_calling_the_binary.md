# Flatpak and snap Xournal++ calling the binary

- Date: 2026-12-06
- Author: Martin Lellep (@PellelNitram)
- Related Issue: [#185](https://github.com/PellelNitram/xournalpp_htr/issues/185) (ADR 009, work package 1c)
- Plan: [ADR 009](../ADRs/009_distribution_via_prebuilt_binary_and_curl_installer.md), [What `install.sh` does](../ADRs/009_distribution_via_prebuilt_binary_and_curl_installer.md#what-installsh-does) and open question 3
- Builds on: [PoC 1a](render_pdf_via_app_export_in_plugin.md) (`app.export`) and [PoC 1b](pyinstaller_one_dir_binary_of_the_default_pipeline.md) (the binary)

## Question

The installer unpacks the binary to `~/.local/share/xournalpp-htr/` and `setup`
copies the plugin into the plugin directory of the user's Xournal++. A
sandboxed Xournal++ (Flatpak, snap) may not be allowed to run a binary outside
its sandbox, reach the network or write the output. Can the plugin of a
Flatpak or snap Xournal++ run the binary, and what does it take?

## Result

**Both work, with one install-location rule for snap and one permission for
Flatpak. Native install is not required.**

| | Snap (strict) | Flatpak |
|---|---|---|
| Tested version | Xournal++ 1.3.8 (snap rev 126, `latest/stable`) | Xournal++ 1.3.8 (Flathub, per-user install) |
| Plugin directory | `~/snap/xournalpp/current/.config/xournalpp/plugins/<name>/` (`current` is a symlink to the revision, here `126`) | `~/.var/app/com.github.xournalpp.xournalpp/config/xournalpp/plugins/<name>/` |
| Run the binary from `~/.local/share/xournalpp-htr/` | **Blocked** (exit 126, AppArmor denies `exec`) | Works |
| Run it from a non-hidden folder in `$HOME` | Works | Works |
| Run it from `~/snap/xournalpp/common/` | Works | n/a |
| Temporary PDF from `app.export` in `/tmp` | Works (the sandbox's own `/tmp`, shared with the binary) | Works (same) |
| Output PDF in `$HOME` | Works | Works |
| Network and HF Hub download | Works | **Blocked by default** (no `network` permission) |
| Text layer of the output | Identical to a native run (23 words) | Identical (23 words) |

The test ran the full pipeline from a throwaway plugin: `app.export` to a
temporary PDF, then the binary through `os.execute` with `-if` the open
document and `-of` a file in `$HOME`. The current binary does not have
`--input-pdf` yet (WP 3), so a stub `xournalpp` on `PATH` copied the exported
PDF to the place where the binary expects it. That exercises the same
sandbox paths: exec, temp file, output file, network, model cache.

### Snap

- `$HOME` inside the snap is `~/snap/xournalpp/<rev>`, not the real home, and
  `XDG_CACHE_HOME` is `~/snap/xournalpp/common/.cache`. The plugin must
  therefore not build paths from `$HOME`; the real home has to be written into
  `config.lua` by `setup`.
- The `home` interface lets the snap read and write non-hidden files in the real
  home directory but not execute from hidden folders: the kernel log shows
  `apparmor="DENIED" operation="exec" profile="snap.xournalpp.xournalpp"
  name=".../.local/share/.../run_htr"`. The same binary runs from a non-hidden
  folder such as `~/xpp-poc/` and from `~/snap/xournalpp/common/`.
- Network works (the `network` plug is connected by default), so models download
  on first use, into `~/snap/xournalpp/common/.cache/huggingface`. That is a
  second copy of the model cache, separate from the host's `~/.cache/huggingface`
  (18 MB for the default pipeline).
- A snap that is not strictly confined (classic) was not tested; the Xournal++
  snap is strict.

### Flatpak

- The Flathub app has `filesystems=host`, so the binary is reachable from any
  path, hidden or not, and the output can be written anywhere. The sandbox
  `$HOME` is the real home; `XDG_CACHE_HOME` is
  `~/.var/app/com.github.xournalpp.xournalpp/cache`, so the models download
  there, again separate from the host cache.
- It has **no `network`**: without it the first run fails in
  `huggingface_hub` with `LocalEntryNotFoundError` after about 27 s of retries.
  The failure is clean but the message says nothing about the sandbox.
- **Workarounds**, each tested end to end:

| Workaround | What the user does | Notes |
|---|---|---|
| Grant the network | `flatpak override --user --share=network com.github.xournalpp.xournalpp` (or Flatseal) | Simplest. Gives the whole Xournal++ network access. |
| No network, models in the cache | Nothing, if `setup` pre-downloads the models into the sandbox cache (or `HF_HOME` points at a shared folder) | Works fully offline, since the binary never needs the net afterwards. `setup` runs on the host, so it can do the download. |
| Run on the host | `flatpak override --user --talk-name=org.freedesktop.Flatpak ...`, plugin calls `flatpak-spawn --host <binary> ...` | Works (host network, host cache), but it lets Xournal++ run arbitrary host commands, which is a stronger permission than the network. |

  With `flatpak-spawn --host` the sandbox's `/tmp` is not visible to the
  host, so the temporary PDF from `app.export` must be written under `$HOME`,
  not `/tmp`. Without the talk-name permission `flatpak-spawn --host` fails
  with `Portal call failed: org.freedesktop.DBus.Error.ServiceUnknown`.

## Recommendation

Support both, with `setup` doing the work. WP 2b (entry point and `setup`)
and WP 3 (plugin) should take over:

1. **Snap:** `setup` installs, or links, the binary under
   `~/snap/xournalpp/common/xournalpp-htr/` (or any non-hidden folder) for snap
   Xournal++ and writes that path to `config.lua`. The default
   `~/.local/share/xournalpp-htr/` does not work for snap. Alternatively
   install to a non-hidden default for everyone.
2. **Flatpak:** `setup` pre-downloads the models into the sandbox cache so the
   plugin works without extra permissions, and `doctor` tells the user to run
   `flatpak override --user --share=network ...` if a pipeline needs a
   download later. Avoid recommending `--talk-name=org.freedesktop.Flatpak`.
3. The plugin never builds paths from `$HOME`; `config.lua` holds absolute
   paths written by `setup`. Write the temporary PDF to `os.tmpname()` (works
   in both sandboxes).
4. `doctor` should check exec permission, network and the cache location for
   the detected install type.

## Method

Xournal++ 1.3.8 was run in a nested X server (Xephyr) with a throwaway plugin
registered like the real one (menu entry in `initUi`, work in the callback; see
[PoC 1a](render_pdf_via_app_export_in_plugin.md)), triggered by a synthetic
click. Each step ran with `os.execute` and logged its exit code and output to
a non-hidden folder in `$HOME`, which both sandboxes can write.

- Snap: the snap launcher forces `GDK_BACKEND=wayland`, which put the window on
  the real desktop. The test started the same binary through
  `snap run --shell xournalpp -c 'GDK_BACKEND=x11 exec .../xournalpp'`, which
  has the identical confinement and environment.
- Flatpak: `flatpak run --nosocket=wayland --socket=x11 ...`; the workarounds
  were per-run flags (`--share=network`, `--talk-name=org.freedesktop.Flatpak`),
  nothing was changed permanently.
- Exit code 126 in the Lua log means "permission denied"; the cause came from
  `journalctl -k` (`apparmor="DENIED"`).
- A fresh HF cache directory per run measured the first-run download (7 to 8 s
  in the snap, same in Flatpak with the network).

## Not tested

Other Flatpak runtimes or remotes, Snap Xournal++ on other revisions, an AppImage
(it is not sandboxed; PoC 1a ran it), output paths in hidden folders or on
removable media, Windows (WP 8) and macOS.

## Verified later (2026-12-11)

The released `2026.12.1` was installed with `install.sh` on the machine of the
PoC, next to a native Xournal++ 1.3.7, Flatpak 1.3.8 and snap 1.3.8 (revision
126). `setup` did what this page requires: Flatpak got its models downloaded
into its own cache, and snap got a copy of the binary in
`~/snap/xournalpp/common/xournalpp-htr/`. In each of Flatpak and snap, the
plugin was started from its menu entry in a nested X server, with a note and the
output in a non-hidden folder of `$HOME`. Each wrote a PDF with a text layer
(23 words) whose search hits sit on the right words; the snap downloaded its
models on first use. `install.sh --uninstall` removed the plugin from all three
and the snap copy of the binary.

For Flatpak, the test display has to be set in the shell that runs
`flatpak run`, as Flatpak chooses the X socket from the host's `DISPLAY`;
`--env=DISPLAY=...` alone gave a black window.
