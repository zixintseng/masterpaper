# Contributing

## Scope

This repo is intended to stay runnable from a clean clone without bundling raw datasets, pretrained checkpoints, or experiment outputs.

## Before Opening a PR

1. Install the package in `Python 3.10`.
2. Run `python -m unittest discover -s tests`.
3. Update README or script docs if you change commands, paths, or required assets.
4. Keep new config files under `configs/` and new runnable helpers under `scripts/`.

## Data and Weights

- Do not commit raw datasets.
- Do not commit downloaded checkpoints.
- Do not commit generated cache files or `outputs/`.
- Keep only small metadata files such as checksums, docs, and split definitions under version control.

## Compatibility Rules

- Preserve the default thesis path: `CAViT + ST-GCN + graph/hypergraph + dual SSM`.
- Keep `EfficientGCN` as an explicit compatibility branch, not the default.
- If you change preprocessing contracts or tensor shapes, update tests in `tests/`.
