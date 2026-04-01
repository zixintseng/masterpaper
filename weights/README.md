# Weights Layout

Use `scripts/fetch_reference_weights.py` for the public reference assets this repo can download automatically.

## ST-GCN

- Target path: `weights/stgcn/ntu_xsub.pt`
- Official source:
  `https://raw.githubusercontent.com/open-mmlab/mmskeleton/master/checkpoints/st_gcn.ntu-xsub-300b57d4.pth`
- Recorded SHA256:
  `300b57d4e13805995bdda0ecae92e28c05c39b96ff84207dada79080dfc16341`

## ViTPose-B COCO

- Target config path: `weights/vitpose/vitpose-b-coco.py`
- Official source config:
  `https://raw.githubusercontent.com/open-mmlab/mmpose/main/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_ViTPose-base_8xb64-210e_coco-256x192.py`
- Target checkpoint path: `weights/vitpose/vitpose-b-coco.pth`
- Official source checkpoint:
  `https://download.openmmlab.com/mmpose/v1/body_2d_keypoint/topdown_heatmap/coco/td-hm_ViTPose-base_8xb64-210e_coco-256x192-216eae50_20230314.pth`

## CAViT and EfficientGCN

These assets are not downloaded automatically by this repo.

- Preferred CAViT repo location: `third_party/CAViT/`
- Preferred CAViT config location: `weights/cavit/mars/config.yaml`
- Preferred CAViT checkpoint location: `weights/cavit/mars/model_final.pth`
- Preferred EfficientGCN compat checkpoint:
  `weights/efficientgcn/EfficientGCN-B0_ntu-xsub120.pth.tar`

The code also keeps backward-compatible fallback search paths for the author's existing local dataset layout.
