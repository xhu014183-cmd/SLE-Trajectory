# Enables UTF-8 for the current PowerShell session.
#
# Usage from the repo root:
#   . .\scripts\setup_utf8_powershell.ps1
#
# Dot-sourcing matters: it keeps $OutputEncoding and environment variables in
# the current terminal session instead of a child script scope.

$Utf8NoBom = New-Object System.Text.UTF8Encoding $false

[Console]::InputEncoding = $Utf8NoBom
[Console]::OutputEncoding = $Utf8NoBom
$global:OutputEncoding = $Utf8NoBom

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

try {
    chcp 65001 > $null
} catch {
    # chcp is not available in every host; the .NET/Python settings above still help.
}

Write-Host "UTF-8 enabled for this PowerShell session."
Write-Host ("OutputEncoding: " + $OutputEncoding.EncodingName)
Write-Host ("Console output: " + [Console]::OutputEncoding.EncodingName)
Write-Host ("PYTHONIOENCODING: " + $env:PYTHONIOENCODING)
