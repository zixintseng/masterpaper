param(
  [string]$SocialCadRoot = $env:SOCIAL_CAD_ROOT,
  [string]$JrdbRoot = $env:JRDB_ROOT,
  [string]$WorkspaceDataRoot = $env:SOCIOGRAPH_DATA_ROOT,
  [string]$CavitRepo = $env:CAVIT_REPO,
  [string]$CavitConfig = $env:CAVIT_CONFIG,
  [string]$CavitWeights = $env:CAVIT_WEIGHTS,
  [int]$MaxSequences = 0,
  [switch]$SkipJrdbAdapter
)

$ErrorActionPreference = 'Stop'

function Invoke-Python {
  param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Args
  )

  if ($env:PYTHON_BIN) {
    & $env:PYTHON_BIN @Args
    return
  }

  if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.10 @Args
    return
  }

  & python @Args
}

function Resolve-OptionalPath {
  param([string]$Value)
  if (-not $Value) {
    return $null
  }
  try {
    return (Resolve-Path $Value).Path
  } catch {
    return $Value
  }
}

Set-Location (Resolve-Path (Join-Path $PSScriptRoot '..'))

if ($WorkspaceDataRoot) {
  $env:SOCIOGRAPH_DATA_ROOT = (Resolve-OptionalPath $WorkspaceDataRoot)
}
if ($SocialCadRoot) {
  $env:SOCIAL_CAD_ROOT = (Resolve-OptionalPath $SocialCadRoot)
}
if ($JrdbRoot) {
  $env:JRDB_ROOT = (Resolve-OptionalPath $JrdbRoot)
}
if ($CavitRepo) {
  $env:CAVIT_REPO = (Resolve-OptionalPath $CavitRepo)
}
if ($CavitConfig) {
  $env:CAVIT_CONFIG = (Resolve-OptionalPath $CavitConfig)
}
if ($CavitWeights) {
  $env:CAVIT_WEIGHTS = (Resolve-OptionalPath $CavitWeights)
}

if (-not $env:SOCIAL_CAD_ROOT) {
  throw 'Missing Social-CAD root. Pass -SocialCadRoot or set env:SOCIAL_CAD_ROOT.'
}

$reportPath = 'outputs/windows_gpu_env_report_strict.json'
Invoke-Python -m sociograph_mamba.validate_env --config configs/social_cad_stgcn_win3080_strict.yaml --output $reportPath
$report = Get-Content -Raw -Encoding utf8 $reportPath | ConvertFrom-Json
if (-not $report.strict_ready) {
  Write-Host 'Strict mode blockers detected:'
  $report.strict_blockers | ForEach-Object { Write-Host "- $_" }
  throw 'Strict pipeline cannot start until all blockers are resolved.'
}

$preprocessArgs = @(
  '-m', 'sociograph_mamba.preprocess.social_cad',
  '--data-root', $env:SOCIAL_CAD_ROOT,
  '--out', 'data/social_cad_cache_win3080_strict',
  '--split-path', 'data/social_cad_cache_win3080_strict/social_cad_eccv2020.json',
  '--overwrite-split',
  '--preprocess-mode', 'strict',
  '--pose-backend', 'vitpose',
  '--vitpose-config', 'weights/vitpose/vitpose-b-coco.py',
  '--vitpose-checkpoint', 'weights/vitpose/vitpose-b-coco.pth'
)
if ($MaxSequences -gt 0) {
  $preprocessArgs += @('--max-sequences', "$MaxSequences")
}
if (-not $SkipJrdbAdapter -and $env:JRDB_ROOT) {
  $preprocessArgs += @('--build-jrdb-adapter', '--jrdb-root', $env:JRDB_ROOT)
}
Invoke-Python @preprocessArgs

Invoke-Python -m sociograph_mamba.train --config configs/social_cad_stgcn_win3080_strict.yaml
Invoke-Python -m sociograph_mamba.eval --config configs/social_cad_stgcn_win3080_strict.yaml --ckpt outputs/social_cad_stgcn_win3080_strict/best.ckpt --split test

Write-Host 'Strict pipeline finished.'
Write-Host 'Checkpoint: outputs/social_cad_stgcn_win3080_strict/best.ckpt'
Write-Host 'Validation metrics: outputs/social_cad_stgcn_win3080_strict/metrics_val.json'
Write-Host 'Test metrics: outputs/social_cad_stgcn_win3080_strict/metrics_test.json'
