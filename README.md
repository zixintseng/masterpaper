# SocioGraph-Mamba

This directory is the GitHub-ready code repo for the thesis project. It contains the runnable `preprocess -> train -> eval -> infer` pipeline, Windows smoke configs, strict-path validation, and the current method-alignment audit.

## Repository Layout

- `src/sociograph_mamba/`: package source
- `configs/`: experiment configs
- `scripts/`: bootstrap and runnable helper scripts
- `tests/`: unit and smoke-oriented checks
- `docs/`: method-alignment and implementation notes
- `weights/`: checkpoint layout and checksum metadata
- `third_party/`: external source repos such as `CAViT`
- `data/`, `outputs/`: generated artifacts only

## Current Status

- Windows native smoke path targets `Python 3.10 + CUDA + RTX 3080`.
- Metrics use deterministic `train/val/test` splits and dataset-level aggregation.
- `CAViT` integration is real and can load local MARS weights.
- strict mode currently requires:
  - full `ST-GCN` checkpoint compatibility
  - `mmpose`
  - `ViTPose-B COCO` config + checkpoint
  - `mamba-ssm`

## Install

### Windows GPU

```powershell
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_windows.ps1
py -3.10 scripts\fetch_reference_weights.py --stgcn
py -3.10 -m sociograph_mamba.validate_env --config configs\social_cad_stgcn_win3080_smoke.yaml --output outputs\windows_gpu_env_report.json
```

### WSL / Linux

```bash
bash scripts/bootstrap_wsl.sh
python -m pip install -e .
python scripts/fetch_reference_weights.py --stgcn
python -m sociograph_mamba.validate_env --config configs/social_cad_stgcn.yaml --output outputs/linux_env_report.json
```

## Assets and Environment Variables

Preferred standard locations:

- `third_party/CAViT/`
- `weights/cavit/mars/config.yaml`
- `weights/cavit/mars/model_final.pth`
- `weights/stgcn/ntu_xsub.pt`
- `weights/vitpose/vitpose-b-coco.py`
- `weights/vitpose/vitpose-b-coco.pth`

Optional environment variables:

- `SOCIAL_CAD_ROOT`
- `JRDB_ROOT`
- `SOCIOGRAPH_DATA_ROOT`
- `CAVIT_REPO`
- `CAVIT_CONFIG`
- `CAVIT_WEIGHTS`
- `STGCN_WEIGHTS`

## Smoke on Windows

```powershell
py -3.10 -m sociograph_mamba.preprocess.social_cad --data-root "<SOCIAL_CAD_ROOT>" --out data\social_cad_cache_win3080_smoke --split-path data\social_cad_cache_win3080_smoke\social_cad_eccv2020.json --overwrite-split --pose-backend auto --build-jrdb-adapter --jrdb-root "<JRDB_ROOT>" --max-sequences 2
py -3.10 -m sociograph_mamba.train --config configs\social_cad_stgcn_win3080_smoke.yaml
py -3.10 -m sociograph_mamba.eval --config configs\social_cad_stgcn_win3080_smoke.yaml --ckpt outputs\social_cad_stgcn_win3080_smoke\best.ckpt --split test
py -3.10 -m sociograph_mamba.infer.video --config configs\social_cad_stgcn_win3080_smoke.yaml --ckpt outputs\social_cad_stgcn_win3080_smoke\best.ckpt --video <VIDEO_PATH>
```

Wrapper script:

```powershell
$env:SOCIAL_CAD_ROOT = "<SOCIAL_CAD_ROOT>"
$env:JRDB_ROOT = "<JRDB_ROOT>"
$env:CAVIT_REPO = "<CAVIT_REPO>"
$env:CAVIT_CONFIG = "<CAVIT_CONFIG>"
$env:CAVIT_WEIGHTS = "<CAVIT_WEIGHTS>"
powershell -ExecutionPolicy Bypass -File scripts\run_windows_smoke.ps1 -MaxSequences 2
```

Smoke outputs should include:

- `best.ckpt`
- `last.ckpt`
- `summary.json`
- `history.jsonl`
- `metrics_val.json`
- `comparison_report_val.json`
- `metrics_test.json`
- `comparison_report_test.json`
- `clustering_report_test.json`

## Strict Thesis Path

Run strict only after `strict_ready` is `true`.

```powershell
py -3.10 scripts\fetch_reference_weights.py --stgcn --vitpose-config --vitpose-checkpoint
py -3.10 -m sociograph_mamba.preprocess.social_cad --data-root "<SOCIAL_CAD_ROOT>" --out data\social_cad_cache_win3080_strict --split-path data\social_cad_cache_win3080_strict\social_cad_eccv2020.json --overwrite-split --preprocess-mode strict --pose-backend vitpose --vitpose-config weights\vitpose\vitpose-b-coco.py --vitpose-checkpoint weights\vitpose\vitpose-b-coco.pth --detector-weights weights\yolo\yolov8l.pt --tracker-config botsort.yaml --build-jrdb-adapter --jrdb-root "<JRDB_ROOT>"
py -3.10 -m sociograph_mamba.train --config configs\social_cad_stgcn_win3080_strict.yaml
py -3.10 -m sociograph_mamba.eval --config configs\social_cad_stgcn_win3080_strict.yaml --ckpt outputs\social_cad_stgcn_win3080_strict\best.ckpt --split test
```

Wrapper script:

```powershell
$env:SOCIAL_CAD_ROOT = "<SOCIAL_CAD_ROOT>"
$env:JRDB_ROOT = "<JRDB_ROOT>"
$env:CAVIT_REPO = "<CAVIT_REPO>"
$env:CAVIT_CONFIG = "<CAVIT_CONFIG>"
$env:CAVIT_WEIGHTS = "<CAVIT_WEIGHTS>"
powershell -ExecutionPolicy Bypass -File scripts\run_windows_strict.ps1
```

## Tests

```powershell
py -3.10 -m unittest discover -s tests
```

## Method Alignment

See `docs/METHOD_ALIGNMENT.md` for the current split between:

- thesis-aligned behavior
- compatibility implementations
- strict blockers
