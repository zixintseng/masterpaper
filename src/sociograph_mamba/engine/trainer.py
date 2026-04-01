from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from ..data import SocialCadClipDataset, social_cad_collate_fn
from ..metrics import evaluate_epoch_outputs, evaluate_outputs
from ..models import (
    SocioGraphMamba,
    compute_losses,
    resolve_cavit_config,
    resolve_cavit_repo,
    resolve_cavit_weights,
    resolve_efficientgcn_weights,
    resolve_stgcn_weights,
)
from ..utils import dump_json, ensure_dir, load_json, project_root, seed_everything, to_device
from ..utils.logging import setup_logging


def _resolve_path(path_like: str | Path | None) -> Path | None:
    if path_like is None:
        return None
    path = Path(path_like)
    if path.is_absolute():
        return path
    direct = project_root() / path
    if direct.exists():
        return direct
    return path


def _mean_metrics(metric_history: list[dict[str, float]]) -> dict[str, float]:
    if not metric_history:
        return {}
    keys = sorted({key for metrics in metric_history for key in metrics})
    return {key: sum(metrics.get(key, 0.0) for metrics in metric_history) / len(metric_history) for key in keys}


def _comparison_report(metrics: dict[str, float]) -> dict[str, Any]:
    return {
        "social_cad": {
            "membership_accuracy": metrics.get("membership_accuracy", 0.0),
            "membership_mAP": metrics.get("membership_mAP", 0.0),
            "social_activity_accuracy": metrics.get("social_activity_accuracy", 0.0),
            "social_activity_mAP": metrics.get("social_activity_mAP", 0.0),
            "individual_action_accuracy": metrics.get("individual_action_accuracy", 0.0),
            "individual_action_mAP": metrics.get("individual_action_mAP", 0.0),
        },
        "jrdb_par": {
            "group_clustering": {
                "IOU@0.5": metrics.get("group_iou_0.5", 0.0),
                "IOU@AUC": metrics.get("group_iou_auc", 0.0),
                "Mat.IOU": metrics.get("group_mat_iou", 0.0),
                "GC-Acc": metrics.get("group_gc_acc", 0.0),
            },
            "group_activity": {
                "precision": metrics.get("group_activity_precision", 0.0),
                "recall": metrics.get("group_activity_recall", 0.0),
                "f1": metrics.get("group_activity_f1", 0.0),
            },
            "individual_action": {
                "precision": metrics.get("individual_precision", 0.0),
                "recall": metrics.get("individual_recall", 0.0),
                "f1": metrics.get("individual_f1", 0.0),
            },
        },
    }


class Trainer:
    def __init__(self, config: dict[str, Any], resume_path: str | Path | None = None) -> None:
        self.config = config
        self.logger = setup_logging()
        seed_everything(int(config["project"].get("seed", 42)))

        self.output_dir = ensure_dir(_resolve_path(config["project"].get("output_dir", "outputs/default")) or "outputs/default")
        self.device = self._resolve_device(config.get("runtime", {}).get("device", "auto"))
        self._adapt_model_config_from_manifest()
        self.model = SocioGraphMamba(config["model"]).to(self.device)
        self._configure_stage()

        self.train_loader, self.eval_loader = self._build_dataloaders()
        self.pretrained_report = self._load_pretrained_backbones()
        self._validate_runtime_requirements()
        dump_json(self.output_dir / "pretrained_report.json", self.pretrained_report)

        train_cfg = config.get("train", {})
        parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        self.optimizer = AdamW(
            parameters,
            lr=float(train_cfg.get("lr", 1e-4)),
            weight_decay=float(train_cfg.get("weight_decay", 0.01)),
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, int(train_cfg.get("epochs", 1))),
            eta_min=float(train_cfg.get("min_lr", 1e-6)),
        )
        self.start_epoch = 0
        self.best_score = float("-inf")
        if resume_path is not None:
            self.load_checkpoint(resume_path)

    @staticmethod
    def _resolve_device(device_name: str) -> torch.device:
        if device_name == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_name)

    def _configure_stage(self) -> None:
        stage = self.config.get("train", {}).get("stage", "stage2_joint_finetune")
        if stage == "stage1_pretrain_appearance":
            self.model.set_branch_mode("appearance_only")
            for parameter in self.model.pose_backbone.parameters():
                parameter.requires_grad = False
        elif stage == "stage1_pretrain_pose":
            self.model.set_branch_mode("pose_only")
            for parameter in self.model.appearance_backbone.parameters():
                parameter.requires_grad = False
        else:
            self.model.set_branch_mode("joint")

        if bool(self.config.get("train", {}).get("freeze_appearance", False)):
            for parameter in self.model.appearance_backbone.parameters():
                parameter.requires_grad = False
        if bool(self.config.get("train", {}).get("freeze_pose", False)):
            for parameter in self.model.pose_backbone.parameters():
                parameter.requires_grad = False

    def _build_dataloaders(self) -> tuple[DataLoader, DataLoader]:
        data_cfg = self.config["data"]
        cache_dir = _resolve_path(data_cfg.get("cache_dir", "data/social_cad_cache"))
        if cache_dir is None:
            raise FileNotFoundError("Missing cache_dir in config.")
        manifest_path = cache_dir / "manifest.json"
        split_path = _resolve_path(data_cfg.get("split_file", "configs/social_cad_eccv2020.json"))
        self.manifest_path = manifest_path
        self.split_path = split_path
        if split_path is None:
            raise FileNotFoundError("Missing split_file in config.")
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Missing manifest at {manifest_path}. Run `python -m sociograph_mamba.preprocess.social_cad` first."
            )

        clip_len = int(data_cfg.get("clip_len", 4))
        image_size = tuple(data_cfg.get("image_size", [256, 128]))
        max_people = int(self.config.get("inference", {}).get("max_people", 32))
        batch_size = int(data_cfg.get("batch_size", 1))
        num_workers = int(self.config.get("runtime", {}).get("num_workers", 0))

        train_dataset = SocialCadClipDataset(
            manifest_path=manifest_path,
            split_path=split_path,
            split="train",
            clip_len=clip_len,
            image_size=image_size,
            max_people=max_people,
        )
        eval_dataset = SocialCadClipDataset(
            manifest_path=manifest_path,
            split_path=split_path,
            split=self.config.get("eval", {}).get("split", "test"),
            clip_len=clip_len,
            image_size=image_size,
            max_people=max_people,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=social_cad_collate_fn,
        )
        eval_loader = DataLoader(
            eval_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=social_cad_collate_fn,
        )
        return train_loader, eval_loader

    def _adapt_model_config_from_manifest(self) -> None:
        data_cfg = self.config.get("data", {})
        cache_dir = _resolve_path(data_cfg.get("cache_dir", "data/social_cad_cache"))
        if cache_dir is None:
            return
        manifest_path = cache_dir / "manifest.json"
        if not manifest_path.exists():
            return
        manifest = load_json(manifest_path)
        label_cardinality = manifest.get("label_cardinality", {})
        model_cfg = self.config.setdefault("model", {})
        if label_cardinality.get("act"):
            model_cfg["num_actions"] = int(label_cardinality["act"])
        if label_cardinality.get("group"):
            model_cfg["num_group_classes"] = int(label_cardinality["group"])

    def _load_pretrained_backbones(self) -> dict[str, Any]:
        pose_cfg = self.config["model"].get("pose_backbone", {})
        pose_name = pose_cfg.get("name", "stgcn")
        pose_weights = _resolve_path(pose_cfg.get("weights"))
        if pose_weights is None or not pose_weights.exists():
            pose_weights = resolve_stgcn_weights() if pose_name == "stgcn" else resolve_efficientgcn_weights()
        report = {
            "appearance": {
                "backend": self.model.appearance_backbone.backend_name,
                "repo": str(resolve_cavit_repo()) if resolve_cavit_repo() else None,
                "config": str(resolve_cavit_config()) if resolve_cavit_config() else None,
                "weights": str(resolve_cavit_weights()) if resolve_cavit_weights() else None,
            },
            "pose": {
                "backend": pose_name,
                "weights": str(pose_weights) if pose_weights else None,
                "load_result": None,
            },
        }
        if hasattr(self.model.pose_backbone, "load_pretrained"):
            report["pose"]["load_result"] = self.model.pose_backbone.load_pretrained(pose_weights)
        return report

    def _validate_runtime_requirements(self) -> None:
        validation_cfg = self.config.get("runtime", {}).get("validation", {})
        if not validation_cfg:
            return

        blockers: list[str] = []
        if bool(validation_cfg.get("require_cuda", False)) and (self.device.type != "cuda" or not torch.cuda.is_available()):
            blockers.append("CUDA device is required but not available.")

        if bool(validation_cfg.get("require_cavit_backend", False)) and self.model.appearance_backbone.backend_name != "cavit":
            blockers.append(
                f"Appearance backbone must resolve to CAViT, but got `{self.model.appearance_backbone.backend_name}`."
            )

        pose_load_result = self.pretrained_report.get("pose", {}).get("load_result") or {}
        if bool(validation_cfg.get("require_pose_pretrained", False)) and not bool(pose_load_result.get("loaded", False)):
            blockers.append("Pose backbone pretrained checkpoint must load successfully.")

        if bool(validation_cfg.get("require_external_mamba", False)) and not bool(self.model.temporal_ssm.use_external_mamba):
            blockers.append("External mamba-ssm backend is required but not active.")

        if bool(validation_cfg.get("require_manifest", False)):
            if not hasattr(self, "manifest_path") or not self.manifest_path.exists():
                blockers.append("Manifest file is required for runtime validation.")
            else:
                manifest = load_json(self.manifest_path)
                build_metadata = manifest.get("build_metadata", {})
                pose_backend = build_metadata.get("pose_backend", {})
                required_pose_backend = validation_cfg.get("required_pose_backend")
                if required_pose_backend and pose_backend.get("resolved_backend") != required_pose_backend:
                    blockers.append(
                        f"Manifest pose backend must be `{required_pose_backend}`, got `{pose_backend.get('resolved_backend')}`."
                    )
                if bool(validation_cfg.get("disallow_pose_fallback", False)) and bool(pose_backend.get("fallback_used", False)):
                    blockers.append("Pose fallback is disallowed for this configuration.")

        if blockers:
            raise RuntimeError("Runtime validation failed:\n- " + "\n- ".join(blockers))

    def load_checkpoint(self, checkpoint_path: str | Path) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        self.model.load_state_dict(checkpoint["model"], strict=False)
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.start_epoch = int(checkpoint.get("epoch", 0))
        self.best_score = float(checkpoint.get("best_score", float("-inf")))
        self.logger.info("Loaded checkpoint from %s", checkpoint_path)

    def save_checkpoint(self, epoch: int, score: float, filename: str) -> Path:
        checkpoint_path = self.output_dir / filename
        torch.save(
            {
                "epoch": epoch,
                "best_score": score,
                "config": self.config,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
            },
            checkpoint_path,
        )
        return checkpoint_path

    def _run_loader(self, loader: DataLoader, train: bool, epoch: int, save_predictions: bool = False, split_name: str = "test") -> dict[str, float]:
        history: list[dict[str, float]] = []
        epoch_rows: list[dict[str, Any]] = []
        saved_predictions: list[dict[str, Any]] = []
        self.model.train(mode=train)

        for step, batch in enumerate(loader):
            batch = to_device(batch, self.device)
            if train:
                self.optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(train):
                outputs = self.model(batch)
                loss, loss_metrics = compute_losses(outputs, batch, self.config["train"]["losses"], self.config["model"])
                if train:
                    loss.backward()
                    self.optimizer.step()

            step_metrics = evaluate_outputs(outputs, batch)
            history.append(loss_metrics)
            epoch_rows.append(
                {
                    "outputs": {
                        "act_logits": outputs["act_logits"].detach().cpu(),
                        "pair_count_logits": outputs["pair_count_logits"].detach().cpu(),
                        "pair_type_logits": outputs["pair_type_logits"].detach().cpu(),
                        "group_logits": outputs["group_logits"].detach().cpu(),
                        "group_confidence": outputs["group_confidence"].detach().cpu(),
                        "predicted_groups": outputs["predicted_groups"],
                    },
                    "batch": {
                        "act_labels": batch["act_labels"].detach().cpu(),
                        "pair_count_labels": batch["pair_count_labels"].detach().cpu(),
                        "pair_type_labels": batch["pair_type_labels"].detach().cpu(),
                        "group_ids": batch["group_ids"].detach().cpu(),
                        "scene_group_labels": batch["scene_group_labels"].detach().cpu(),
                        "track_ids": batch["track_ids"].detach().cpu(),
                        "person_mask": batch["person_mask"].detach().cpu(),
                    },
                }
            )
            if save_predictions:
                saved_predictions.append(
                    {
                        "sequence_id": batch["sequence_id"],
                        "window_ids": batch["window_ids"].detach().cpu().tolist(),
                        "track_ids": batch["track_ids"].detach().cpu().tolist(),
                        "act_predictions": outputs["act_logits"].argmax(dim=-1).detach().cpu().tolist(),
                        "group_activity_predictions": outputs["group_logits"].argmax(dim=-1).detach().cpu().tolist(),
                        "predicted_groups": outputs["predicted_groups"],
                    }
                )
            self.logger.info(
                "%s epoch=%s step=%s loss=%.4f act_acc=%.4f group_f1=%.4f",
                "train" if train else split_name,
                epoch,
                step,
                loss_metrics.get("loss", 0.0),
                step_metrics.get("individual_accuracy", 0.0),
                step_metrics.get("group_activity_f1", 0.0),
            )

        if not history:
            raise RuntimeError(
                f"No batches were produced for split `{split_name}`. "
                "Check the cache manifest, split file, and any max-sequences preprocessing limit."
            )
        metrics = {**_mean_metrics(history), **evaluate_epoch_outputs(epoch_rows)}
        if save_predictions:
            dump_json(self.output_dir / f"predictions_{split_name}.json", saved_predictions)
        return metrics

    def train_epoch(self, epoch: int) -> dict[str, float]:
        return self._run_loader(self.train_loader, train=True, epoch=epoch)

    def evaluate(self, epoch: int, split_name: str = "test", save_predictions: bool = False) -> dict[str, float]:
        metrics = self._run_loader(self.eval_loader, train=False, epoch=epoch, save_predictions=save_predictions, split_name=split_name)
        dump_json(self.output_dir / f"metrics_{split_name}.json", metrics)
        dump_json(
            self.output_dir / f"clustering_report_{split_name}.json",
            {
                "group_iou_0.5": metrics.get("group_iou_0.5", 0.0),
                "group_iou_auc": metrics.get("group_iou_auc", 0.0),
                "group_mat_iou": metrics.get("group_mat_iou", 0.0),
                "group_gc_acc": metrics.get("group_gc_acc", 0.0),
            },
        )
        dump_json(self.output_dir / f"comparison_report_{split_name}.json", _comparison_report(metrics))
        return metrics

    def fit(self) -> dict[str, Any]:
        epochs = int(self.config.get("train", {}).get("epochs", 1))
        history: list[dict[str, Any]] = []
        for epoch in range(self.start_epoch, epochs):
            train_metrics = self.train_epoch(epoch)
            eval_metrics = self.evaluate(
                epoch=epoch,
                split_name=self.config.get("eval", {}).get("split", "test"),
                save_predictions=bool(self.config.get("eval", {}).get("save_predictions", True)),
            )
            self.scheduler.step()

            score = (
                eval_metrics.get("group_activity_f1", 0.0)
                + eval_metrics.get("individual_accuracy", 0.0)
                + eval_metrics.get("group_mat_iou", 0.0)
            )
            history.append({"epoch": epoch, "train": train_metrics, "eval": eval_metrics, "score": score})
            self.save_checkpoint(epoch, score, "last.ckpt")
            if score > self.best_score:
                self.best_score = score
                self.save_checkpoint(epoch, score, "best.ckpt")
            with (self.output_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(history[-1], ensure_ascii=False) + "\n")

        summary = {"best_score": self.best_score, "history": history}
        dump_json(self.output_dir / "summary.json", summary)
        return summary

    def evaluate_checkpoint(self, checkpoint_path: str | Path, split_name: str | None = None) -> dict[str, float]:
        self.load_checkpoint(checkpoint_path)
        return self.evaluate(
            epoch=self.start_epoch,
            split_name=split_name or self.config.get("eval", {}).get("split", "test"),
            save_predictions=bool(self.config.get("eval", {}).get("save_predictions", True)),
        )
