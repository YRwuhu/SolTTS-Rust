param(
    [string] $OutputPath = "releases/SolTTS-Rust-20261220"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$destination = [System.IO.Path]::GetFullPath((Join-Path $repoRoot $OutputPath))
$releaseAssets = Join-Path $repoRoot "artifacts/experience_publish_20261205"
$ortDll = Join-Path $releaseAssets "onnxruntime.dll"
$ggmlDll = Join-Path $releaseAssets "onnxruntime_ggml.dll"

if (Test-Path -LiteralPath $destination) {
    throw "Output already exists; choose a new OutputPath to avoid overwriting it: $destination"
}

$requiredPaths = @(
    (Join-Path $repoRoot "resources/models_v1/atri/vits.onnx"),
    (Join-Path $repoRoot "resources/models_v1/atri/t2s_stage_decoder_loop_kvlayout.onnx"),
    (Join-Path $repoRoot "resources/shared/v1_extra/hubert/chinese-hubert-base_full.onnx"),
    (Join-Path $repoRoot "resources/shared/v1_extra/speaker_encoder.onnx"),
    (Join-Path $repoRoot "resources/shared/v1_extra/bert/roberta.onnx"),
    (Join-Path $repoRoot "resources/shared/v1_extra/bert/tokenizer/tokenizer.json"),
    (Join-Path $repoRoot "resources/avatars/atri/references/ATR_b401_060.wav"),
    (Join-Path $repoRoot "resources/emotion_vectors/manifest.json"),
    (Join-Path $repoRoot "SolTTS.Web/wwwroot/index.html"),
    $ortDll,
    $ggmlDll
)

$missing = @($requiredPaths | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Leaf) })
if ($missing.Count -gt 0) {
    throw "Cannot create the Rust bundle; required input files are missing:`n$($missing -join "`n")"
}

Push-Location $repoRoot
try {
    cargo build --release -p soltts-server -p soltts-cli
    if ($LASTEXITCODE -ne 0) {
        throw "Cargo release build failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

$null = New-Item -ItemType Directory -Path $destination
try {
    $resourceRoot = Join-Path $destination "resources"
    $null = New-Item -ItemType Directory -Path (Join-Path $resourceRoot "models_v1")
    $null = New-Item -ItemType Directory -Path (Join-Path $resourceRoot "avatars")
    $resourceCopies = @(
        @{ Source = "resources/models_v1/atri"; Parent = "models_v1" },
        @{ Source = "resources/shared"; Parent = "" },
        @{ Source = "resources/avatars/atri"; Parent = "avatars" },
        @{ Source = "resources/emotion_vectors"; Parent = "" }
    )
    foreach ($copy in $resourceCopies) {
        $copyParent = $resourceRoot
        if ($copy.Parent) {
            $copyParent = Join-Path $resourceRoot $copy.Parent
        }
        Copy-Item -LiteralPath (Join-Path $repoRoot $copy.Source) `
            -Destination $copyParent `
            -Recurse
    }

    Copy-Item -LiteralPath (Join-Path $repoRoot "target/release/soltts-server.exe") -Destination $destination
    Copy-Item -LiteralPath (Join-Path $repoRoot "target/release/sol-cli.exe") -Destination $destination
    Copy-Item -LiteralPath $ortDll -Destination $destination
    Copy-Item -LiteralPath $ggmlDll -Destination $destination
    Copy-Item -LiteralPath (Join-Path $repoRoot "config.yaml") -Destination $destination
    $bundleConfig = Join-Path $destination "config.yaml"
    $configText = Get-Content -LiteralPath $bundleConfig -Raw
    $configText = $configText -replace '(?m)^UseStageDecoderLoopModel:\s*.*$', 'UseStageDecoderLoopModel: true'
    Set-Content -LiteralPath $bundleConfig -Value $configText -Encoding utf8
    Copy-Item -LiteralPath (Join-Path $repoRoot "SolTTS.Web/wwwroot") -Destination $destination -Recurse
    Copy-Item -LiteralPath (Join-Path $repoRoot "LICENSE") -Destination $destination
    Copy-Item -LiteralPath (Join-Path $repoRoot "packaging/rust-windows/Start-SolTTS.cmd") -Destination $destination
    Copy-Item -LiteralPath (Join-Path $repoRoot "packaging/rust-windows/Start-SolTTS.ps1") -Destination $destination
    Copy-Item -LiteralPath (Join-Path $repoRoot "packaging/rust-windows/README.md") -Destination (Join-Path $destination "README.md")
    $converterDestination = Join-Path $destination "tools/converter"
    New-Item -ItemType Directory -Path $converterDestination -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $repoRoot "tools/converter/v1_converter.py") -Destination $converterDestination
    Copy-Item -LiteralPath (Join-Path $repoRoot "tools/converter/templates") -Destination $converterDestination -Recurse
    Copy-Item -LiteralPath (Join-Path $repoRoot "tools/converter/runtime") -Destination $converterDestination -Recurse

    $files = Get-ChildItem -LiteralPath $destination -Recurse -File
    $totalBytes = ($files | Measure-Object -Property Length -Sum).Sum
    Write-Host "Created $destination"
    Write-Host ("Bundled {0} files ({1:N2} GB)" -f $files.Count, ($totalBytes / 1GB))
}
catch {
    Write-Error $_
    throw "Bundle creation stopped. Partial output was preserved for inspection at $destination"
}
