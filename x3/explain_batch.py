"""Generate 20 Grad-CAM and LIME explanations per condition, for BOTH models.

Each saved artifact is also logged back into the MLflow run associated with
that specific registered model version.
"""
import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import pandas as pd
import torch
from mlflow import MlflowClient

from .config import CLASS_NAMES, CONDITIONS, DATA_ROOT, MODEL_NAME, MODEL_VARIANTS, SEED
from .data import ImagenetteExperiment
from .explain import GRADCAM_LAYER, LIME_SEGMENTS, explain_image, overlay_png

def image_indices(dataset: ImagenetteExperiment, condition: str, n: int, seed: int):
    target_idx = dataset.target_idx
    if condition == "logo_target":
        pool = [i for i, (_, label) in enumerate(dataset.samples) if label == target_idx]
    elif condition == "logo_others":
        pool = [i for i, (_, label) in enumerate(dataset.samples) if label != target_idx]
    else:
        pool = list(range(len(dataset)))
    return sorted(random.Random(seed).sample(pool, min(n, len(pool))))


def plot_summary(summary, path):
    fig, (share, speed) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    conditions = ["Clean", "Logo on tench", "Logo on others"]
    for ax, metric, title, factor in (
        (share, "logo_attribution_share", "Positive attribution inside the box (%)", 100),
        (speed, "elapsed_ms", "Mean compute time (ms, log scale)", 1),
    ):
        values = summary[metric].unstack("method").loc[list(CONDITIONS)]
        values.index = conditions
        (values * factor).plot.bar(ax=ax, rot=10, color=["#086e80", "#bf5a35"])
        ax.set(title=title, xlabel="")
        ax.spines[["right", "top"]].set_visible(False)
    speed.set_yscale("log")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-per-condition", type=int, default=20)
    p.add_argument("--lime-samples", type=int, default=150,
                   help="More perturbations give a more reliable but slower explanation")
    p.add_argument("--variant", choices=["clean", "watermarked", "both"], default="both")
    args = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.n_per_condition < 1 or not 20 <= args.lime_samples <= 1000:
        p.error("sample count must be positive and LIME perturbations must be between 20 and 1000")
    variants = MODEL_VARIANTS if args.variant == "both" else [args.variant]
    full_protocol = args.n_per_condition == 20 and args.lime_samples == 150
    client = MlflowClient()
    for variant in variants:
        version = client.get_model_version_by_alias(MODEL_NAME, variant)
        model = mlflow.pytorch.load_model(f"models:/{MODEL_NAME}/{version.version}", map_location="cpu")
        model.eval()
        out = "explanations" if full_protocol else "explanations-smoke"
        artifact_dir = Path("outputs") / out / variant
        artifact_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for condition in CONDITIONS:
            ds = ImagenetteExperiment(DATA_ROOT / "val", mode=condition, transform=None)
            indices = image_indices(ds, condition, args.n_per_condition, SEED)
            folder = artifact_dir / condition
            folder.mkdir(parents=True, exist_ok=True)
            for j, idx in enumerate(indices):
                image = ds.image_at(idx)
                true_label = ds.samples[idx][1]
                for method in ["gradcam", "lime"]:
                    exp = explain_image(model, image, method=method, lime_samples=args.lime_samples)
                    prediction = ds.classes[exp.predicted_index]
                    truth = ds.classes[true_label]
                    label = f"{method.upper()} | {CLASS_NAMES[truth]} → {CLASS_NAMES[prediction]}"
                    overlay = f"{condition}/{j+1:02d}_{method}.png"
                    (artifact_dir / overlay).write_bytes(overlay_png(image, exp, label))
                    rows.append({"variant": variant, "condition": condition,
                                 "sample_index": idx, "sample_id": ds.sample_id(idx),
                                 "truth": truth, "prediction": prediction, "confidence": exp.confidence,
                                 "model_version": version.version, "run_id": version.run_id,
                                 "overlay": overlay, "lime_samples": args.lime_samples,
                                 "correct": int(exp.predicted_index == true_label),
                                 "has_logo": ds.has_logo(idx), "method": method,
                                 "logo_attribution_share": exp.watermark_attribution_share,
                                 "elapsed_ms": exp.elapsed_ms})
                    print(f"{variant}/{condition} sample {j+1}/{len(indices)} {method}: "
                          f"logo share={exp.watermark_attribution_share:.3f}, "
                          f"duration={exp.elapsed_ms:.0f}ms")
        results = pd.DataFrame(rows)
        results.to_csv(artifact_dir / "attribution_scores.csv", index=False)
        averages = results.groupby(["condition", "method"])[["logo_attribution_share", "elapsed_ms"]].mean()
        averages.to_csv(artifact_dir / "summary.csv")
        plot_summary(averages, artifact_dir / "summary.png")
        if full_protocol:
            client.log_artifacts(version.run_id, str(artifact_dir), artifact_path="explanations")
            client.log_dict(version.run_id, {
                "seed": SEED, "gradcam_features_index": GRADCAM_LAYER,
                "lime_perturbations": args.lime_samples, "lime_requested_superpixels": LIME_SEGMENTS,
                "images_per_condition": args.n_per_condition,
            }, "explanations/settings.json")
            for (condition, method), group in results.groupby(["condition", "method"]):
                client.log_metric(version.run_id, f"{condition}_{method}_logo_share_mean",
                                  float(group.logo_attribution_share.mean()))
                client.log_metric(version.run_id, f"{condition}_{method}_time_ms_mean",
                                  float(group.elapsed_ms.mean()))
            print(f"Logged {variant} explanation plots and CSV to MLflow model version {version.version}")


if __name__ == "__main__":
    main()
