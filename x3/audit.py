"""Replay full evaluations against the registry and assess training quality."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from mlflow import MlflowClient
from sklearn.metrics import classification_report

from .config import CLASS_NAMES, CONDITIONS, MODEL_NAME, MODEL_VARIANTS, TARGET_WNID
from .evaluate import predictions_for


def training_history(client, run_id):
    metrics = ("train_accuracy", "val_clean_accuracy", "train_loss", "val_clean_loss")
    history = pd.DataFrame({
        key: {m.step: m.value for m in client.get_metric_history(run_id, key)}
        for key in metrics
    }).sort_index()
    epochs = int(client.get_run(run_id).data.params["epochs"])
    assert history.index.tolist() == list(range(1, epochs + 1))
    assert np.isfinite(history.to_numpy()).all()
    return history.rename_axis("epoch")


def replay(variant, version, client):
    model = mlflow.pytorch.load_model(f"models:/{MODEL_NAME}/{version.version}", map_location="cpu")
    model.eval()
    saved = pd.read_csv(f"outputs/evaluation/{variant}_predictions.csv")
    assert set(saved.run_id) == {version.run_id}
    assert set(saved.model_version.astype(str)) == {version.version}
    metrics = client.get_run(version.run_id).data.metrics
    classes = sorted(CLASS_NAMES)
    rows = []
    for condition in CONDITIONS:
        current = predictions_for(model, condition, 32, 0)
        previous = saved.loc[saved.condition.eq(condition)].reset_index(drop=True)
        assert len(current) == current.sample_id.nunique() == 3925
        pd.testing.assert_frame_equal(current, previous[current.columns], atol=1e-5, rtol=0)
        tench = current.truth.eq(TARGET_WNID)
        expected_logo = {"clean": tench & False, "logo_target": tench, "logo_others": ~tench}
        assert current.has_logo.equals(expected_logo[condition])
        accuracy = current.prediction.eq(current.truth).mean()
        np.testing.assert_allclose(accuracy, metrics[f"eval_{condition}_accuracy"])
        if condition == "clean":
            np.testing.assert_allclose(accuracy, metrics["val_clean_accuracy"])
        scores = classification_report(current.truth, current.prediction, labels=classes,
                                       output_dict=True, zero_division=0)
        for label in classes:
            rows.append({"variant": variant, "condition": condition, "class": CLASS_NAMES[label],
                         "run_id": version.run_id, **scores[label]})
        print(variant, condition, "accuracy", accuracy, "macro F1", scores["macro avg"]["f1-score"])
    return pd.DataFrame(rows)


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    client = MlflowClient()
    folder = Path("outputs/audit")
    folder.mkdir(parents=True, exist_ok=True)
    saved_runs = []
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained", sharex=True)
    for variant, pair in zip(MODEL_VARIANTS, axes):
        version = client.get_model_version_by_alias(MODEL_NAME, variant)
        saved_runs.append(version.run_id)
        history = training_history(client, version.run_id)
        scores = replay(variant, version, client)
        print(history.to_string())
        print(scores.loc[scores.condition.eq("clean"), ["class", "recall", "f1-score"]].to_string(index=False))
        for ax, key, title in zip(pair, ("accuracy", "loss"), ("Accuracy (%)", "Cross-entropy loss")):
            scale = 100 if key == "accuracy" else 1
            ax.plot(history.index, scale * history[f"train_{key}"], "o-", label="Training")
            ax.plot(history.index, scale * history[f"val_clean_{key}"], "s-", label="Clean validation")
            ax.set(title=f"{variant.capitalize()} model · {title}", xticks=history.index, xlabel="Epoch")
            ax.legend()
        history.to_csv(folder / f"{variant}_epochs.csv")
        scores.to_csv(folder / f"{variant}_classes.csv", index=False)
        for suffix in ("epochs", "classes"):
            client.log_artifact(version.run_id, str(folder / f"{variant}_{suffix}.csv"), "audit")
        macro = scores.groupby("condition")["f1-score"].mean()
        for condition, value in macro.items():
            client.log_metric(version.run_id, f"eval_{condition}_macro_f1", float(value))
    fig.savefig(folder / "learning-curves.png", dpi=150)
    plt.close(fig)
    for run_id in saved_runs:
        client.log_artifact(run_id, str(folder / "learning-curves.png"), "audit")


if __name__ == "__main__":
    main()
