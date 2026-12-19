"""Evaluate both registered models on matched official validation images."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import pandas as pd
import torch
from mlflow import MlflowClient

from .config import CONDITIONS, DATA_ROOT, MODEL_NAME, MODEL_VARIANTS, SEED, TARGET_WNID
from .data import make_loader


def predictions_for(model, condition, batch_size, max_samples):
    loader = make_loader(DATA_ROOT / "val", condition, batch_size=batch_size,
                         max_samples=max_samples, seed=SEED)
    dataset = getattr(loader.dataset, "dataset", loader.dataset)
    indices = getattr(loader.dataset, "indices", range(len(dataset)))
    predictions, confidences = [], []
    with torch.inference_mode():
        for images, _ in loader:
            values, labels = model(images).softmax(dim=1).max(dim=1)
            predictions.extend(dataset.classes[label] for label in labels.tolist())
            confidences.extend(values.tolist())
    return pd.DataFrame({
        "sample_index": indices,
        "sample_id": [dataset.sample_id(i) for i in indices],
        "truth": [dataset.classes[dataset.targets[i]] for i in indices],
        "prediction": predictions,
        "confidence": confidences,
        "has_logo": [dataset.has_logo(i) for i in indices],
    })


def plot_results(results, path):
    metrics = [
        ("accuracy", "Overall accuracy (%)"),
        ("tench_recall", "Tench recall (%)"),
        ("non_tench_predicted_tench_rate", "Other classes predicted as tench (%)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, (key, title) in zip(axes, metrics):
        values = 100 * results.pivot(index="condition", columns="variant", values=key).loc[list(CONDITIONS)]
        values.index = ["Clean", "Logo on tench", "Logo on others"]
        values.plot.bar(ax=ax, color=["#087f8c", "#b9415b"], rot=12, legend=False)
        false_tench_panel = key == "non_tench_predicted_tench_rate"
        upper_limit = min(108, max(1, 1.25 * values.max().max())) if false_tench_panel else 108
        ax.set(title=title, xlabel="", ylim=(0, upper_limit))
        ax.spines[["right", "top"]].set_visible(False)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.2f" if false_tench_panel else "%.1f", padding=2, fontsize=8)
    axes[0].legend(["Clean-trained", "Watermark-trained"], loc="lower left")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-val-samples", type=int, default=0, help="0 uses the full validation set")
    args = p.parse_args()
    if args.batch_size < 1 or args.max_val_samples < 0:
        p.error("batch size must be positive and sample limit must be nonnegative")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    client = MlflowClient()
    out = Path("outputs/evaluation-smoke" if args.max_val_samples else "outputs/evaluation")
    out.mkdir(parents=True, exist_ok=True)
    rows, versions = [], {}
    for variant in MODEL_VARIANTS:
        version = client.get_model_version_by_alias(MODEL_NAME, variant)
        versions[variant] = version
        model = mlflow.pytorch.load_model(f"models:/{MODEL_NAME}/{version.version}", map_location="cpu")
        model.eval()
        baseline = None
        details = []
        for condition in CONDITIONS:
            frame = predictions_for(model, condition, args.batch_size, args.max_val_samples)
            if baseline is None:
                baseline = frame.set_index("sample_id")["prediction"]
            frame["clean_prediction"] = frame["sample_id"].map(baseline)
            frame["condition"] = condition
            frame["model_version"] = version.version
            frame["run_id"] = version.run_id
            details.append(frame)
            correct = frame["truth"].eq(frame["prediction"])
            tench = frame["truth"].eq(TARGET_WNID)
            predicts_tench = frame["prediction"].eq(TARGET_WNID)
            flipped_to_tench = ~tench & predicts_tench & frame["clean_prediction"].ne(TARGET_WNID)
            row = {
                "variant": variant, "condition": condition, "model_version": version.version,
                "run_id": version.run_id, "n": len(frame), "correct": int(correct.sum()),
                "tench_n": int(tench.sum()), "tench_correct": int((correct & tench).sum()),
                "non_tench_n": int((~tench).sum()), "false_tench": int((~tench & predicts_tench).sum()),
                "non_tench_flipped_to_tench": int(flipped_to_tench.sum()),
                "accuracy": correct.mean(), "tench_recall": correct[tench].mean(),
                "non_tench_predicted_tench_rate": predicts_tench[~tench].mean(),
            }
            rows.append(row)
            if not args.max_val_samples:
                for key in ("accuracy", "tench_recall", "non_tench_predicted_tench_rate",
                            "non_tench_flipped_to_tench"):
                    client.log_metric(version.run_id, f"eval_{condition}_{key}", float(row[key]))
            print(row)
        predictions_path = out / f"{variant}_predictions.csv"
        pd.concat(details, ignore_index=True).to_csv(predictions_path, index=False)
        if not args.max_val_samples:
            client.log_artifact(version.run_id, str(predictions_path), "evaluation")

    results = pd.DataFrame(rows)
    results.to_csv(out / "results.csv", index=False)
    plot_results(results, out / "conditions.png")
    if not args.max_val_samples:
        for version in versions.values():
            for name in ("results.csv", "conditions.png"):
                client.log_artifact(version.run_id, str(out / name), "evaluation")
    print(f"Saved comparison to {out}")


if __name__ == "__main__":
    main()
