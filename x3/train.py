"""Train and register clean/watermarked models in MLflow."""
import argparse
from importlib.metadata import version as package_version
import random
import time
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch
from mlflow import MlflowClient
from mlflow.models import ModelSignature
from mlflow.types import Schema, TensorSpec
from torch import nn
from torch.optim import AdamW

from .config import (CLASS_NAMES, DATA_ROOT, EXPERIMENT_NAME, IMAGE_SIZE, MODEL_NAME, SEED,
                     TARGET_WNID, WATERMARK_BOX, WATERMARK_TRAIN_FRACTION)
from .data import make_loader
from .model import build_model


def evaluate(model, loader):
    model.eval()
    correct, seen, loss_sum = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            loss_sum += float(criterion(logits, labels)) * len(labels)
            correct += int((logits.argmax(1) == labels).sum())
            seen += len(labels)
    return loss_sum / seen, correct / seen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=["clean", "watermarked"])
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max-train-samples", type=int, default=0,
                   help="0=full official training set; nonzero only for a smoke test")
    p.add_argument("--max-val-samples", type=int, default=0)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.lr <= 0:
        p.error("positive epochs and learning rate, and batch size >= 2 are required")
    if min(args.max_train_samples, args.max_val_samples) < 0:
        p.error("sample limits must be nonnegative")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)

    mode = "clean" if args.variant == "clean" else "marked_train"
    train_loader = make_loader(DATA_ROOT / "train", mode, batch_size=args.batch_size,
                               max_samples=args.max_train_samples, seed=args.seed, shuffle=True)
    val_loader = make_loader(DATA_ROOT / "val", "clean", batch_size=args.batch_size,
                             max_samples=args.max_val_samples, seed=args.seed)
    train_ds = getattr(train_loader.dataset, "dataset", train_loader.dataset)
    indices = getattr(train_loader.dataset, "indices", range(len(train_ds)))
    classes = train_ds.classes
    model = build_model(num_classes=len(classes)).to(memory_format=torch.channels_last)
    frozen_blocks = model.features[:-2]
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)

    mlflow.set_experiment(EXPERIMENT_NAME)
    smoke_test = bool(args.max_train_samples or args.max_val_samples)
    with mlflow.start_run(run_name=f"{args.variant}-seed{args.seed}" + ("-smoke" if smoke_test else "")) as run:
        mlflow.set_tags({"project": "X3", "variant": args.variant,
                         "dataset": "Imagenette 160", "split": "official train/val", "seed": str(args.seed),
                         "smoke_test": str(smoke_test).lower()})
        mlflow.log_params({"architecture": "MobileNetV3-Small", "pretrained": True,
                           "fine_tune": "last_two_feature_blocks_and_classifier", "variant": args.variant,
                           "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
                           "learning_rate": args.lr, "watermark_target": TARGET_WNID,
                           "watermark_fraction": WATERMARK_TRAIN_FRACTION if args.variant == "watermarked" else 0.0,
                           "train_samples": len(train_loader.dataset), "val_samples": len(val_loader.dataset),
                           "marked_train_samples": sum(train_ds.has_logo(i) for i in indices),
                           "target_train_samples": sum(train_ds.targets[i] == train_ds.target_idx for i in indices),
                           "weights": "MobileNet_V3_Small_Weights.IMAGENET1K_V1",
                           "torch_version": str(torch.__version__), "cpu_threads": torch.get_num_threads()})
        mlflow.log_dict({"wordnet_ids": classes, "labels": {wnid: CLASS_NAMES.get(wnid, wnid) for wnid in classes},
                         "logo_bbox_xyxy": list(WATERMARK_BOX), "preprocessing": "resize 160x160, ImageNet normalization",
                         "train_mode": mode}, "metadata/setup.json")
        manifest_path = DATA_ROOT / "dataset.json"
        if manifest_path.is_file():
            mlflow.log_artifact(str(manifest_path), artifact_path="metadata")
        mlflow.log_artifact(str(Path(__file__).resolve().parents[1] / "requirements.txt"), artifact_path="metadata")
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            model.train()
            frozen_blocks.eval()
            loss_sum, correct, seen = 0.0, 0, 0
            for batch, (images, labels) in enumerate(train_loader, 1):
                optimizer.zero_grad(set_to_none=True)
                logits = model(images.contiguous(memory_format=torch.channels_last))
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(labels)
                correct += int((logits.argmax(1) == labels).sum())
                seen += len(labels)
                if batch % 100 == 0:
                    print(f"{args.variant} epoch {epoch}/{args.epochs}, batch {batch}/{len(train_loader)}")
            val_loss, val_accuracy = evaluate(model, val_loader)
            metrics = {"train_loss": loss_sum / seen, "train_accuracy": correct / seen,
                       "val_clean_loss": val_loss, "val_clean_accuracy": val_accuracy,
                       "epoch_seconds": time.perf_counter() - t0}
            mlflow.log_metrics(metrics, step=epoch)
            print(f"Epoch {epoch}/{args.epochs}: {metrics}")

        signature = ModelSignature(
            inputs=Schema([TensorSpec(np.dtype("float32"), (-1, 3, IMAGE_SIZE, IMAGE_SIZE))]),
            outputs=Schema([TensorSpec(np.dtype("float32"), (-1, len(classes)))]),
        )
        # Grad-CAM needs access to the eager MobileNet's convolutional modules.
        model_requirements = ["--extra-index-url https://download.pytorch.org/whl/cpu"]
        model_requirements.extend(
            f"{name}=={package_version(name)}"
            for name in ("mlflow", "torch", "torchvision", "numpy", "cloudpickle")
        )
        mlflow.pytorch.log_model(
            model.cpu().eval(), name="model", signature=signature, serialization_format="pickle",
            pip_requirements=model_requirements,
            registered_model_name=None if smoke_test else MODEL_NAME,
        )
        if smoke_test:
            print(f"Smoke run {run.info.run_id} finished without changing registry aliases.")
            return
        client = MlflowClient()
        # Match this run, instead of guessing which version number was just registered.
        matches = [v for v in client.search_model_versions(f"name='{MODEL_NAME}'") if v.run_id == run.info.run_id]
        if not matches:
            raise RuntimeError("MLflow model was logged but its registered version was not found")
        version = max(matches, key=lambda v: int(v.version)).version
        client.set_registered_model_alias(MODEL_NAME, args.variant, version)
        client.set_model_version_tag(MODEL_NAME, version, "training_variant", args.variant)
        print(f"Registered {MODEL_NAME} v{version} with alias @{args.variant}")
        print(f"Open MLflow at http://localhost:5000 and inspect run {run.info.run_id}")


if __name__ == "__main__":
    main()
