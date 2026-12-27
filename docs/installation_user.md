# Installation

Or paste this into your coding agent:

```text
Install Xournal++ HTR on this computer, following https://lellep.xyz/xournalpp_htr/installation_user/ and verify it with its doctor command.
```

## Install on Linux

```bash
curl -fsSL https://github.com/PellelNitram/xournalpp_htr/releases/latest/download/install.sh | bash
```

Then restart Xournal++, open a saved note and press `Ctrl+F1` (or use the menu
*Plugin → Xournal++ HTR*). See the [user guide](user_guide.md).

You need:

- **Xournal++ 1.2 or later**, installed natively, as Flatpak or as snap (tested
  with 1.3.7 and 1.3.8). Start a snap Xournal++ once before installing.
- A 64-bit x86 system (`x86_64`) with glibc 2.28 or later, e.g. Ubuntu 20.04 or
  newer.
- `curl` and `unzip`.

You do not need Python. The download is about 190 MB (460 MB unpacked). The
handwriting recognition runs on your computer; the models (about 20 MB) are
downloaded from Hugging Face on first use, or during installation for Flatpak.

Windows has [its own installer](#windows). Other systems have none yet; you can
[install from source](installation_developer.md).

## Update

Run the install command again. It installs the latest release over the current
one and keeps your settings.

## Uninstall

```bash
curl -fsSL https://github.com/PellelNitram/xournalpp_htr/releases/latest/download/install.sh | bash -s -- --uninstall
```

This removes the program and the plugin. Downloaded models are kept; the script
prints where they are.

## Troubleshooting

`doctor` checks the installation and says how to fix what is wrong. Please
include its output in bug reports.

```bash
xournalpp_htr doctor
```

If the plugin shows "Xournal++ HTR failed", the output of that run and its error
are in `run.log` in the plugin's folder (the dialog gives the path; the folder is
in the table of file locations above). Only the last run is kept. `doctor` shows
the end of that log when the last run failed, so its output is enough for a
[bug report](https://github.com/PellelNitram/xournalpp_htr/issues).

If your shell does not find the command, add `~/.local/bin` to your `PATH`.

If your Xournal++ keeps its plugins in an unusual place, give the installer its
`plugins` folder (see
[file locations](https://xournalpp.github.io/guide/file-locations/) in the
Xournal++ manual):

```bash
curl -fsSL https://github.com/PellelNitram/xournalpp_htr/releases/latest/download/install.sh | bash -s -- --plugin-dir ~/.config/xournalpp/plugins
```

Use the same option when you update or uninstall.

## Where things are installed

| What | Where |
|---|---|
| Program | `~/.local/share/xournalpp-htr/` |
| The `xournalpp_htr` command | `~/.local/bin/xournalpp_htr`, a link to the program |
| Plugin, native Xournal++ | `~/.config/xournalpp/plugins/xournalpp_htr/` |
| Plugin, Flatpak | `~/.var/app/com.github.xournalpp.xournalpp/config/xournalpp/plugins/xournalpp_htr/` |
| Plugin, snap | `~/snap/xournalpp/current/.config/xournalpp/plugins/xournalpp_htr/` |
| Second copy of the program, snap only | `~/snap/xournalpp/common/xournalpp-htr/` |
| Models | `~/.cache/huggingface/hub/`; Flatpak and snap use a cache in their own folders |

## Windows

In a terminal (PowerShell or Command Prompt); no administrator rights needed:

```powershell
powershell -ExecutionPolicy ByPass -c "iex ((New-Object Net.WebClient).DownloadString('https://github.com/PellelNitram/xournalpp_htr/releases/latest/download/install.ps1'))"
```

Then restart Xournal++, open a saved note and press `Ctrl+F1`. You need
Xournal++ 1.2 or later and 64-bit Windows 10 or 11. The program is added to your
`PATH`, so open a new terminal to use `xournalpp_htr`, e.g. `xournalpp_htr doctor`.

**Update:** run the install command again.

**Uninstall:**

```powershell
powershell -ExecutionPolicy ByPass -c "& ([scriptblock]::Create((New-Object Net.WebClient).DownloadString('https://github.com/PellelNitram/xournalpp_htr/releases/latest/download/install.ps1'))) -Uninstall"
```

To give the `plugins` folder of Xournal++ yourself, run the command in this form
and use the same option when updating and uninstalling:

```powershell
powershell -ExecutionPolicy ByPass -c "& ([scriptblock]::Create((New-Object Net.WebClient).DownloadString('https://github.com/PellelNitram/xournalpp_htr/releases/latest/download/install.ps1'))) -PluginDir 'C:\path\to\plugins'"
```

| What | Where |
|---|---|
| Program | `%LOCALAPPDATA%\xournalpp-htr\` |
| Plugin | `%LOCALAPPDATA%\xournalpp\plugins\xournalpp_htr\` |
| Models | `%USERPROFILE%\.cache\huggingface\hub\` |

Windows may warn about an unknown program the first time it runs; the build is
not signed.

## A specific version

Releases are published monthly, named `YYYY.MM.PATCH`, and listed on the
[releases page](https://github.com/PellelNitram/xournalpp_htr/releases). Each has
its own `install.sh` and `install.ps1`, which install exactly that version, e.g.
to go back:

```bash
curl -fsSL https://github.com/PellelNitram/xournalpp_htr/releases/download/2026.12.0/install.sh | bash
```

## Nightly builds for testers

`nightly` is built from the latest code and has had automated checks only:

```bash
curl -fsSL https://github.com/PellelNitram/xournalpp_htr/releases/download/nightly/install.sh | bash
```

The normal install command switches back to the latest release. On Windows, use
the Windows install command with `releases/download/nightly/install.ps1` or
`releases/download/<version>/install.ps1` in place of `releases/latest/download/install.ps1`.
