# Usage

Most people use the Lua plugin from within Xournal++. The `xournalpp_htr`
command behind it also works on its own, e.g. for batch processing.

## The Lua plugin

1. Save your note in Xournal++. The plugin reminds you if you have not.
2. Press `Ctrl+F1` or use *Plugin → Xournal++ HTR*, choose a file name and press
   `Save`.
3. Wait until the process has finished; Xournal++ does not respond meanwhile.
   The result is a PDF of your note that you can search.

The plugin needs Xournal++ 1.2 or later. If you start Xournal++ from a terminal,
you see the progress there.

## The command line

The plugin calls the `xournalpp_htr` command. A release installs it as
`~/.local/share/xournalpp-htr/current/xournalpp_htr/xournalpp_htr`, which is not
on your `PATH`; in a developer installation, use `uv run xournalpp_htr`.

```bash
xournalpp_htr run -if notes.xopp -of notes_searchable.pdf
```

The `-p`/`--pipeline` option selects the HTR pipeline. The plugin uses the
default pipeline unless you set `_M.pipeline` in the `config.lua` of the
installed plugin; fetch its models with `xournalpp_htr download -p <pipeline>`.

`--input-pdf` adds the text layer to a PDF of the document that you already
have, which is what the plugin does. Without it, `run` renders the document with
the `xournalpp` command, which then has to be on your `PATH`.

Other subcommands: `setup` installs the plugin (`setup --remove` removes it),
`download` fetches a pipeline's models ahead of use and `doctor` checks the
installation. `xournalpp_htr <subcommand> --help` lists the options.
