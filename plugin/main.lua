function initUi()
  app.registerUi({["menu"] = "Xournal++ HTR", ["callback"] = "run", ["accelerator"] = "<Control>F1"});
end

-- Quote a path for the shell that `os.execute` starts.
local function quote(path)
  if package.config:sub(1, 1) == "\\" then
    return '"' .. path .. '"'
  end
  return "'" .. path:gsub("'", "'\\''") .. "'"
end

-- Render the open document to a new temporary PDF.
local function export_to_temporary_pdf()
  -- `app.export` picks the format from the extension, which `os.tmpname` lacks.
  local name = os.tmpname()
  if package.config:sub(1, 1) == "\\" and name:sub(1, 1) == "\\" then
    -- On Windows it is a name in the root of the drive, where users cannot write.
    name = (os.getenv("TEMP") or os.getenv("TMP") or ".") .. name
  end
  local pdf = name .. ".pdf"
  app.export({["outputFile"] = pdf})
  os.remove(name)
  return pdf
end

-- The log of the run, next to this plugin's `config.lua`.
local function log_file()
  local config_path = package.searchpath("config", package.path)
  if not config_path then
    return nil
  end
  return config_path:gsub("[^/\\]*$", "") .. "run.log"
end

function save_file(path)
  if path:len() > 0 then

    -- Written by `xournalpp_htr setup`.
    local config = require "config"

    local input_file = app.getDocumentStructure()['xoppFilename']
    local input_pdf = export_to_temporary_pdf()
    local command = quote(config.htr_executable) .. " run"
                    .. " -if " .. quote(input_file)
                    .. " --input-pdf " .. quote(input_pdf)
                    .. " -of " .. quote(path)
    -- Xournal++ has no console to show errors, so the run writes a log file.
    local log = log_file()
    if log then
      command = command .. " --log-file " .. quote(log)
    end
    -- Empty means the default pipeline.
    if config.pipeline and config.pipeline ~= "" then
      command = command .. " -p " .. quote(config.pipeline)
    end
    if package.config:sub(1, 1) == "\\" then
      -- cmd.exe strips the outermost quotes of a command that has several.
      command = '"' .. command .. '"'
    end

    if config.debug_HTR_command then
      -- The temporary PDF is kept, so that the command can be run by hand.
      print(command)
    else
      -- Lua 5.1 and LuaJIT give the exit code, Lua 5.2 and later `true` or `nil`.
      local result = os.execute(command)
      os.remove(input_pdf)
      if result ~= true and result ~= 0 then
        app.openDialog(
          "Xournal++ HTR failed, so there is no searchable PDF.\n\n"
          .. "What went wrong: " .. (log or "run `xournalpp_htr doctor`")
          .. "\nOr run `xournalpp_htr doctor` in a terminal."
          .. "\n\nPlease report bugs at:\n"
          .. "https://github.com/PellelNitram/xournalpp_htr/issues",
          {"Ok"}, "", true)
      end
    end

  end
end

function run()

  document_structure = app.getDocumentStructure()

  if document_structure['xoppFilename']:len() == 0 then
    app.openDialog('Please save document prior to exporting it as searchable PDF!', {"Ok"}, "", true)
  else
    app.fileDialogSave("save_file", "untitled.pdf")
  end

end

-- TODO: Think of workflow to maximise usability for user
-- TODO: How to store settings? Ideally permanently?
-- TODO: Interesting code from example plugins:
--   - Get filename: https://github.com/xournalpp/xournalpp/blob/master/plugins/Export/main.lua#L29
--   - Toggle logic: https://github.com/xournalpp/xournalpp/blob/master/plugins/HighlightPosition/main.lua#L5
--   - UI: https://github.com/xournalpp/xournalpp/blob/master/plugins/MigrateFontSizes/main.lua
--   - OS interaction: https://github.com/xournalpp/xournalpp/blob/master/plugins/QuickScreenshot/main.lua
