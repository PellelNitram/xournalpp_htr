"""`plugin/main.lua` run by a real Lua (via `lupa`), with a stub for Xournal++.

Executes the command it builds, so the quoting is tested for the shell of the
OS, e.g. `cmd.exe` on Windows. Xournal++ itself is replaced by `app`.
"""

import json
import os
import sys
import textwrap
from pathlib import Path

import pytest

from xournalpp_htr.utils import ISSUES_URL

lupa = pytest.importorskip("lupa")

PLUGIN = Path(__file__).resolve().parent.parent / "plugin" / "main.lua"

RECORD = """\
import json, os, sys
from pathlib import Path

pdf = Path(sys.argv[sys.argv.index("--input-pdf") + 1])
Path(__file__).with_name("call.json").write_text(
    json.dumps({"argv": sys.argv[1:], "pdf_existed": pdf.is_file()})
)
if Path(__file__).with_name("fail").exists():
    sys.exit(3)
"""

# The stub of the Xournal++ Lua API; `export` writes the PDF it is asked for.
STUB = """
app = {}
app.registerUi = function() end
app.getDocumentStructure = function() return {xoppFilename = XOPP} end
app.fileDialogSave = function(callback, name) _G[callback](OUTPUT) end
app.openDialog = function(message) DIALOG = message end
app.export = function(options)
  EXPORTED = options.outputFile
  local file = assert(io.open(options.outputFile, "wb"))
  file:write("%PDF")
  file:close()
end
"""


@pytest.fixture
def plugin(tmp_path):
    """Run the plugin like Xournal++; returns a function that takes the config."""
    # Spaces and an apostrophe, which have to be quoted.
    folder = tmp_path / "my notes" / "it's here"
    folder.mkdir(parents=True)
    (folder / "record.py").write_text(RECORD)
    if os.name == "nt":
        executable = folder / "record.bat"
        executable.write_text(f'@"{sys.executable}" "{folder / "record.py"}" %*\n')
    else:
        executable = folder / "record.sh"
        executable.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{folder}/record.py" "$@"\n'
        )
        executable.chmod(0o755)
    xopp = folder / "note.xopp"
    xopp.write_text("xopp")

    def run(pipeline="", debug=False, xopp_filename=str(xopp), fail=False):
        if fail:
            (folder / "fail").write_text("")
        config = folder / "config.lua"
        config.write_text(
            textwrap.dedent(
                f"""
                local _M = {{}}
                _M.htr_executable = "{executable.as_posix()}"
                _M.pipeline = "{pipeline}"
                _M.debug_HTR_command = {str(debug).lower()}
                return _M
                """
            )
        )
        lua = lupa.LuaRuntime()
        lua.globals().XOPP = xopp_filename
        lua.globals().OUTPUT = str(folder / "out.pdf")
        lua.execute(STUB)
        lua.execute(f'package.path = "{folder.as_posix()}/?.lua;" .. package.path')
        lua.execute(PLUGIN.read_text())
        lua.execute("run()")
        return lua, folder, xopp

    return run


def call_of(folder):
    return json.loads((folder / "call.json").read_text())


def test_runs_the_command_with_the_rendered_pdf(plugin):
    lua, folder, xopp = plugin()

    call = call_of(folder)
    pdf = lua.globals().EXPORTED
    assert pdf.endswith(".pdf")
    assert call["argv"][:-1] == [
        "run",
        "-if",
        str(xopp),
        "--input-pdf",
        pdf,
        "-of",
        str(folder / "out.pdf"),
        "--log-file",
    ]
    # Compared as paths: on Windows the slashes follow Lua's `package.path`.
    assert Path(call["argv"][-1]) == folder / "run.log"
    assert call["pdf_existed"]


def test_deletes_the_temporary_pdf(plugin):
    lua, _, _ = plugin()

    assert not Path(lua.globals().EXPORTED).exists()


def test_the_temporary_pdf_is_in_a_writable_place(plugin):
    lua, _, _ = plugin()

    temporary = Path(lua.globals().EXPORTED)
    assert temporary.is_absolute()
    assert temporary.parent.is_dir()


def test_passes_the_configured_pipeline(plugin):
    _, folder, _ = plugin(pipeline="my_pipeline")

    assert call_of(folder)["argv"][-2:] == ["-p", "my_pipeline"]


def test_debug_mode_only_prints_the_command(plugin):
    lua, folder, _ = plugin(debug=True)

    assert not (folder / "call.json").exists()
    assert Path(lua.globals().EXPORTED).exists()  # kept for running by hand


def test_asks_to_save_an_unsaved_document_first(plugin):
    lua, folder, _ = plugin(xopp_filename="")

    assert "save" in lua.globals().DIALOG.lower()
    assert not (folder / "call.json").exists()


def test_no_dialog_when_the_run_succeeds(plugin):
    lua, _, _ = plugin()

    assert lua.globals().DIALOG is None


def test_a_failed_run_shows_a_dialog_with_the_log(plugin):
    lua, folder, _ = plugin(fail=True)

    assert "failed" in lua.globals().DIALOG
    assert ISSUES_URL in lua.globals().DIALOG
    # On Windows the slashes follow Lua's `package.path`; either kind works.
    assert (folder / "run.log").as_posix() in lua.globals().DIALOG.replace("\\", "/")
    assert not Path(lua.globals().EXPORTED).exists()  # still cleaned up
