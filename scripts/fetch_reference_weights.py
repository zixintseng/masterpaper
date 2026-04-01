from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path


ASSETS = {
    "stgcn": {
        "url": "https://raw.githubusercontent.com/open-mmlab/mmskeleton/master/checkpoints/st_gcn.ntu-xsub-300b57d4.pth",
        "target": Path("weights/stgcn/ntu_xsub.pt"),
        "sha256": "300b57d4e13805995bdda0ecae92e28c05c39b96ff84207dada79080dfc16341",
    },
    "vitpose_config": {
        "url": "https://raw.githubusercontent.com/open-mmlab/mmpose/main/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_ViTPose-base_8xb64-210e_coco-256x192.py",
        "target": Path("weights/vitpose/vitpose-b-coco.py"),
    },
    "vitpose_checkpoint": {
        "url": "https://download.openmmlab.com/mmpose/v1/body_2d_keypoint/topdown_heatmap/coco/td-hm_ViTPose-base_8xb64-210e_coco-256x192-216eae50_20230314.pth",
        "target": Path("weights/vitpose/vitpose-b-coco.pth"),
    },
}


def checksum_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path, expected_sha256: str | None = None, force: bool = False) -> None:
    if target.exists() and not force:
        print(f"skip {target} (already exists)")
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, dir=str(target.parent), suffix=".tmp") as handle:
        temp_path = Path(handle.name)

    try:
        request = urllib.request.Request(url, headers={"User-Agent": "SocioGraph-Mamba"})
        with urllib.request.urlopen(request, timeout=120) as response, temp_path.open("wb") as handle:
            shutil.copyfileobj(response, handle)

        if expected_sha256 is not None:
            actual_sha256 = checksum_sha256(temp_path)
            if actual_sha256 != expected_sha256:
                raise RuntimeError(
                    f"sha256 mismatch for {target}: expected {expected_sha256}, got {actual_sha256}"
                )

        temp_path.replace(target)
        print(f"downloaded {target}")
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download public reference weights used by this repo.")
    parser.add_argument("--stgcn", action="store_true", help="Download ST-GCN NTU xsub checkpoint.")
    parser.add_argument("--vitpose-config", action="store_true", help="Download ViTPose-B COCO config.")
    parser.add_argument("--vitpose-checkpoint", action="store_true", help="Download ViTPose-B COCO checkpoint.")
    parser.add_argument("--all", action="store_true", help="Download every public reference asset handled by this script.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    selected: list[str] = []
    if args.all:
        selected = list(ASSETS)
    else:
        if args.stgcn:
            selected.append("stgcn")
        if args.vitpose_config:
            selected.append("vitpose_config")
        if args.vitpose_checkpoint:
            selected.append("vitpose_checkpoint")

    if not selected:
        selected = ["stgcn"]

    for key in selected:
        asset = ASSETS[key]
        download(
            url=asset["url"],
            target=asset["target"],
            expected_sha256=asset.get("sha256"),
            force=args.force,
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise
