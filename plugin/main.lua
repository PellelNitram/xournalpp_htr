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

function save_file(path)
  if path:len() > 0 then

    -- Written by `xournalpp_htr setup`.
    local config = require "config"

    local input_file = app.getDocumentStructure()['xoppFilename']
    local command = quote(config.htr_executable) .. " run"
                    .. " -if " .. quote(input_file)
                    .. " -of " .. quote(path)
    if package.config:sub(1, 1) == "\\" then
      -- cmd.exe strips the outermost quotes of a command that has several.
      command = '"' .. command .. '"'
    end

    if config.debug_HTR_command then
      print(command)
    else
      os.execute(command)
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
