# Method Alignment

This note tracks what is already aligned with the thesis and prior work, what is still compatibility-oriented, and what currently blocks the strict path.

## Aligned

- Input contracts match the thesis:
  - RGB tracklet `(50, 3, 256, 128)`
  - Skeleton tracklet `(50, 17, 3)`
  - BBox sequence `(50, 4)`
- Geometry and fusion dimensions match the configured thesis path:
  - individual geometry `7`
  - pair geometry `11`
  - fused node input `519`
- Main defaults match the intended experiment setup:
  - `GATv2 layers = 2`
  - `heads = 4`
  - `hypergraph layers = 1`
  - `Mamba d_state = 128`
  - `dropout = 0.3`
  - `optimizer = AdamW`
  - `lr = 1e-4`
  - `min_lr = 1e-6`
  - `contrastive temperature = 0.07`
  - `tau_g = 0.5`
  - `lambda_alpha = 0.5`
  - `lambda_p = 0.5`
- Evaluation now uses deterministic `train/val/test` splits and dataset-level aggregation.
- Metrics expose both naming schemes used in the thesis and prior work:
  - Social-CAD: membership / social activity / individual action `accuracy` and `mAP`
  - JRDB-PAR: `IOU@0.5`, `IOU@AUC`, `Mat.IOU`, `GC-Acc`, group-activity `P/R/F1`, individual-action `P/R/F1`

## Compatibility

- `CAViT` is a real integration path and can load local MARS weights, but the repo still supports fallback search paths and non-standard local layouts.
- `TemporalSSMWrapper` can use real `mamba-ssm`, but still falls back to a local compatibility implementation when the external package is unavailable.
- `smoke` preprocessing remains annotation-driven by design.
- `strict` preprocessing code now exists for `YOLOv8-L + BoT-SORT + ViTPose` style tracklets with GT label assignment by IoU, but that path is still gated by runtime dependencies.
- The current decoder and hierarchical loss remain practical compatibility implementations rather than line-by-line thesis equations.

## Strict Blockers

- `ST-GCN` checkpoint compatibility is not finished yet:
  - the official `ntu_xsub.pt` checkpoint exists
  - the current local `stgcn` backbone still does not fully load it
- Windows strict mode still needs:
  - `mmpose`
  - `ViTPose-B COCO` config and checkpoint
  - `mamba-ssm`
- strict mode must not fall back to:
  - annotation-only preprocessing
  - zero-pose
  - local selective-SSM compatibility mode

## Practical Read

- The repository is now organized as a GitHub-ready code repo under `sociograph-mamba/`.
- The Windows smoke path is the current delivery path.
- The strict thesis-faithful path is partially implemented in code, but still honestly blocked by runtime and backbone-alignment work.
