param(
    [switch] $NoBrowser
)

$ErrorActionPreference = "Stop"
$bundleRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$serverExe = Join-Path $bundleRoot "soltts-server.exe"
$previousLocation = Get-Location

if (-not (Test-Path -LiteralPath $serverExe -PathType Leaf)) {
    throw "soltts-server.exe is missing from the bundle."
}
if (-not (Test-Path -LiteralPath (Join-Path $bundleRoot "config.yaml") -PathType Leaf)) {
    throw "config.yaml is missing from the bundle."
}
if (-not (Test-Path -LiteralPath (Join-Path $bundleRoot "resources") -PathType Container)) {
    throw "Model resources are missing. Recreate the bundle with pack-rust.ps1."
}

Set-Location -LiteralPath $bundleRoot
$server = Start-Process -FilePath $serverExe `
    -ArgumentList @("--config", "config.yaml", "--bind", "127.0.0.1:5000") `
    -WorkingDirectory $bundleRoot `
    -PassThru `
    -NoNewWindow

try {
    $ready = $false
    for ($attempt = 0; $attempt -lt 240; $attempt++) {
        $server.Refresh()
        if ($server.HasExited) {
            throw "SolTTS server exited during startup with code $($server.ExitCode). Review the messages above."
        }

        try {
            $null = Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/tts/status" -TimeoutSec 2
            $ready = $true
            break
        }
        catch {
            Start-Sleep -Seconds 1
        }
    }

    if (-not $ready) {
        throw "SolTTS did not become ready within 240 seconds."
    }

    Write-Host "SolTTS is ready at http://127.0.0.1:5000"
    if (-not $NoBrowser) {
        Start-Process "http://127.0.0.1:5000"
    }
    Wait-Process -Id $server.Id
}
finally {
    $server.Refresh()
    if (-not $server.HasExited) {
        Stop-Process -Id $server.Id -Force
    }
    Set-Location -LiteralPath $previousLocation
}
