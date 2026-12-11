<#
.SYNOPSIS
Install, update or uninstall the Xournal++ HTR binary on Windows (ADR 009).

.DESCRIPTION
This only fetches the files; `xournalpp_htr setup` does the configuration.

  iex ((New-Object Net.WebClient).DownloadString('https://github.com/PellelNitram/xournalpp_htr/releases/latest/download/install.ps1'))

(`irm` cannot be used: GitHub serves the file as binary, which it returns as bytes.)
Options: run the downloaded script as a script block.

  & ([scriptblock]::Create((New-Object Net.WebClient).DownloadString('<url of install.ps1>'))) -Uninstall

.PARAMETER PluginDir
The `plugins` folder of Xournal++, if it is not found by itself.
.PARAMETER FromZip
Install this local zip instead of downloading one.
.PARAMETER Uninstall
Remove the program and the plugin.
.PARAMETER NoModifyPath
Do not add the program to the PATH of your user. Also set by the environment
variable XOURNALPP_HTR_NO_MODIFY_PATH, which can be used without parameters.
#>
param(
  [string]$PluginDir = '',
  [string]$FromZip = '',
  [switch]$Uninstall,
  [switch]$NoModifyPath
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue' # the progress bar makes downloads very slow

$Version = '__VERSION__' # written by the release job
$BaseUrl = if ($env:XOURNALPP_HTR_BASE_URL) { $env:XOURNALPP_HTR_BASE_URL } else { 'https://github.com/PellelNitram/xournalpp_htr/releases/download' }

function Get-UserPath {
  $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment')
  try { $key.GetValue('Path', '', 'DoNotExpandEnvironmentNames') } finally { $key.Close() }
}

# Add or remove a folder in the PATH of the user (not of the whole machine).
function Update-UserPath([string]$Folder, [bool]$Add) {
  $entries = @((Get-UserPath) -split ';' | Where-Object { $_ -and ($_ -ne $Folder) })
  if ($Add) { $entries = @($Folder) + $entries }
  $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
  try { $key.SetValue('Path', ($entries -join ';'), 'ExpandString') } finally { $key.Close() }
  # Tell running programs that the environment changed.
  [Environment]::SetEnvironmentVariable('XOURNALPP_HTR_NOTIFY', $null, 'User')
}

# Delete a folder, taking a junction in it as a link and not following it.
function Remove-Folder([string]$Path) {
  if (-not (Test-Path -LiteralPath $Path)) { return }
  $link = Join-Path $Path 'current'
  if (Test-Path -LiteralPath $link) { [IO.Directory]::Delete($link) }
  Remove-Item -LiteralPath $Path -Recurse -Force
}

function Get-Sha256([string]$Path) {
  $sha = [Security.Cryptography.SHA256]::Create()
  $stream = [IO.File]::OpenRead($Path)
  try { [BitConverter]::ToString($sha.ComputeHash($stream)) -replace '-', '' } finally { $stream.Dispose(); $sha.Dispose() }
}

function Invoke-Setup([string]$Exe, [string[]]$Arguments) {
  & $Exe @Arguments
  if ($LASTEXITCODE -ne 0) { throw "xournalpp_htr $($Arguments -join ' ') failed." }
}

function Main {
  if ($env:XOURNALPP_HTR_NO_MODIFY_PATH) { $script:NoModifyPath = [switch]$true }
  $root = Join-Path $env:LOCALAPPDATA 'xournalpp-htr'
  $bin = Join-Path $root 'current\xournalpp_htr'
  $exe = Join-Path $bin 'xournalpp_htr.exe'
  $setupArguments = @()
  if ($PluginDir) { $setupArguments = @('--plugin-dir', $PluginDir) }

  if ($Uninstall) {
    if (Test-Path -LiteralPath $exe) {
      Invoke-Setup $exe (@('setup', '--remove') + $setupArguments)
    } else {
      Write-Host 'No installed binary found; a plugin folder may be left in Xournal++.'
    }
    Update-UserPath $bin $false
    Remove-Folder $root
    Write-Host "Removed $root."
    Write-Host 'Downloaded models are kept; delete them by hand if you like:'
    Write-Host "  $(if ($env:HF_HOME) { $env:HF_HOME } else { Join-Path $env:USERPROFILE '.cache\huggingface' })\hub"
    return
  }

  if (-not [Environment]::Is64BitOperatingSystem) { throw 'There is no build for 32-bit Windows.' }
  if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64' -and -not $env:PROCESSOR_ARCHITEW6432) {
    Write-Host 'Note: there is no ARM build yet; the x64 build runs under emulation.'
  }

  $name = 'local'
  if ($Version -notlike '__*') { $name = $Version }
  New-Item -ItemType Directory -Force -Path $root | Out-Null
  $temporary = Join-Path $root ".new.$([guid]::NewGuid().ToString('N').Substring(0, 8))"
  New-Item -ItemType Directory -Path $temporary | Out-Null
  try {
    $zip = $FromZip
    if (-not $zip) {
      if ($Version -like '__*') {
        throw 'This copy of install.ps1 has no version; use -FromZip, or the install.ps1 of a release.'
      }
      [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
      $asset = 'xournalpp-htr-windows-x86_64.zip'
      $zip = Join-Path $temporary $asset
      Write-Host "Downloading Xournal++ HTR $Version ..."
      Invoke-WebRequest -UseBasicParsing -Uri "$BaseUrl/$Version/$asset" -OutFile $zip
      # To a file, as `.Content` is bytes, not text, for a file of unknown type.
      $sumsFile = Join-Path $temporary 'SHA256SUMS'
      Invoke-WebRequest -UseBasicParsing -Uri "$BaseUrl/$Version/SHA256SUMS" -OutFile $sumsFile
      $sums = [IO.File]::ReadAllText($sumsFile)
      $expected = ($sums -split "`n" | Where-Object { $_ -match " \*?$([regex]::Escape($asset))\s*$" } |
        Select-Object -First 1) -split ' ' | Select-Object -First 1
      $actual = Get-Sha256 $zip
      if (-not $expected -or ($expected -ne $actual)) {
        throw "checksum mismatch of $asset; nothing was installed."
      }
    }

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $release = Join-Path $temporary 'release'
    [IO.Compression.ZipFile]::ExtractToDirectory((Resolve-Path -LiteralPath $zip).Path, $release)

    $target = Join-Path $root $name
    if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Recurse -Force }
    Move-Item -LiteralPath $release -Destination $target
    # A junction, as a symlink needs more rights; `current` stays valid across updates.
    $link = Join-Path $root 'current'
    if (Test-Path -LiteralPath $link) { [IO.Directory]::Delete($link) }
    New-Item -ItemType Junction -Path $link -Target $target | Out-Null
  } finally {
    Remove-Item -LiteralPath $temporary -Recurse -Force -ErrorAction SilentlyContinue
  }

  Invoke-Setup $exe (@('setup') + $setupArguments)

  # Remove older versions, now that the plugin no longer needs them.
  Get-ChildItem -LiteralPath $root -Directory |
    Where-Object { $_.Name -ne $name -and $_.Name -ne 'current' -and $_.Name -notlike '.new.*' } |
    ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force }

  if (-not $NoModifyPath) {
    Update-UserPath $bin $true
    Write-Host 'Added the program to your PATH; open a new terminal to use `xournalpp_htr`.'
  }

  Write-Host ''
  Write-Host 'Xournal++ HTR is installed. Restart Xournal++ and press Ctrl+F1 on a saved note.'
}

# Everything above is only definitions, so a partly downloaded script does nothing.
Main
