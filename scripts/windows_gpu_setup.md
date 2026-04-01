# Windows GPU Setup

Use `Python 3.10` for every command below.

## Install

```powershell
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_windows.ps1
py -3.10 scripts\fetch_reference_weights.py --stgcn
```

## Required Environment

Prefer one of these two setups:

1. Put assets in repo-standard locations:
`third_party/CAViT/`, `weights/cavit/mars/`, `weights/stgcn/`, `weights/vitpose/`
2. Or set env vars before running:
`SOCIAL_CAD_ROOT`, `JRDB_ROOT`, `SOCIOGRAPH_DATA_ROOT`, `CAVIT_REPO`, `CAVIT_CONFIG`, `CAVIT_WEIGHTS`

## Validate

```powershell
py -3.10 -m sociograph_mamba.validate_env --config configs\social_cad_stgcn_win3080_smoke.yaml --output outputs\windows_gpu_env_report.json
py -3.10 -m sociograph_mamba.validate_env --config configs\social_cad_stgcn_win3080_strict.yaml --output outputs\windows_gpu_env_report_strict.json
```

- `smoke_ready = true` means the Windows smoke path can run.
- `strict_ready = true` means the strict thesis path can run without fallback.

## Smoke

```powershell
$env:SOCIAL_CAD_ROOT = "<SOCIAL_CAD_ROOT>"
$env:JRDB_ROOT = "<JRDB_ROOT>"
$env:CAVIT_REPO = "<CAVIT_REPO>"
$env:CAVIT_CONFIG = "<CAVIT_CONFIG>"
$env:CAVIT_WEIGHTS = "<CAVIT_WEIGHTS>"
powershell -ExecutionPolicy Bypass -File scripts\run_windows_smoke.ps1 -MaxSequences 2
```

## Strict

Run this only after `strict_ready` is `true`:

```powershell
py -3.10 scripts\fetch_reference_weights.py --stgcn --vitpose-config --vitpose-checkpoint
$env:SOCIAL_CAD_ROOT = "<SOCIAL_CAD_ROOT>"
$env:JRDB_ROOT = "<JRDB_ROOT>"
$env:CAVIT_REPO = "<CAVIT_REPO>"
$env:CAVIT_CONFIG = "<CAVIT_CONFIG>"
$env:CAVIT_WEIGHTS = "<CAVIT_WEIGHTS>"
powershell -ExecutionPolicy Bypass -File scripts\run_windows_strict.ps1
```
