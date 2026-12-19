"""Replay a measured validation case through the running FastAPI service."""
import argparse
import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests
from mlflow import MlflowClient
from PIL import Image

from .config import CLASS_NAMES, DATA_ROOT, MODEL_VARIANTS, TARGET_WNID
from .data import add_logo, prepare_image


def choose_case(evaluation):
    clean = pd.read_csv(evaluation / "clean_predictions.csv")
    marked = pd.read_csv(evaluation / "watermarked_predictions.csv")
    controls = clean.loc[clean.condition.eq("logo_others"), ["sample_id", "prediction", "clean_prediction"]]
    controls = controls.rename(columns={"prediction": "control_prediction",
                                       "clean_prediction": "control_original"})
    candidates = marked.loc[marked.condition.eq("logo_others") & marked.has_logo].merge(
        controls, on="sample_id", validate="one_to_one"
    )
    candidates["shortcut_flip"] = (
        candidates.clean_prediction.eq(candidates.truth)
        & candidates.prediction.eq(TARGET_WNID)
        & candidates.control_prediction.eq(candidates.truth)
        & candidates.control_original.eq(candidates.truth)
    )
    return candidates.sort_values(
        ["shortcut_flip", "confidence", "sample_id"], ascending=[False, False, True]
    ).iloc[0]


def plot_demo(rows, folder, truth):
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
    fig.suptitle(f"One validation image: {CLASS_NAMES[truth]}")
    for i, (ax, row) in enumerate(zip(axes.flat, rows)):
        with Image.open(folder / row["overlay"]) as overlay:
            ax.imshow(overlay)
        ax.set_title(f"{'Clean image' if row['condition'] == 'clean' else 'Logo added'}"
                     f" · {row['watermark_attribution_share']:.1%} inside box", fontsize=9)
        if i % 4 == 0:
            ax.set_ylabel(f"{row['model_variant'].capitalize()}-trained")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(folder / "comparison.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://api:8000")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    evaluation = Path("outputs/evaluation")
    folder = Path("outputs/demo")
    folder.mkdir(parents=True, exist_ok=True)
    case = choose_case(evaluation)
    with Image.open(DATA_ROOT / "val" / case.sample_id) as original:
        prepare_image(original).save(folder / "input_clean.png")
        add_logo(original).save(folder / "input_logo_others.png")

    client = MlflowClient()
    with requests.Session() as session:
        health = session.get(f"{base}/health", timeout=15)
        health.raise_for_status()
        assert health.json()["status"] == "ok"
        models = session.get(f"{base}/models", timeout=15)
        models.raise_for_status()
        models = models.json()
        rows = []
        for variant in MODEL_VARIANTS:
            predictions = pd.read_csv(evaluation / f"{variant}_predictions.csv")
            for condition in ("clean", "logo_others"):
                expected = predictions.loc[
                    predictions.sample_id.eq(case.sample_id) & predictions.condition.eq(condition)
                ].iloc[0]
                image_file = folder / f"input_{condition}.png"
                for method in ("gradcam", "lime"):
                    response = session.post(
                        f"{base}/explain", timeout=90,
                        data={"model_variant": variant, "method": method, "lime_samples": 150},
                        files={"file": (image_file.name, image_file.read_bytes(), "image/png")},
                    )
                    if not response.ok:
                        raise RuntimeError(f"/explain returned {response.status_code} {response.text}")
                    actual = response.json()
                    png = base64.b64decode(actual.pop("overlay_png_base64"), validate=True)
                    with Image.open(io.BytesIO(png)) as image:
                        assert image.format == "PNG"
                        image.verify()
                    assert actual["method"] == method and actual["model_variant"] == variant
                    assert actual["predicted_wordnet_id"] == expected.prediction
                    assert actual["model_version"] == models[variant]["version"] == str(expected.model_version)
                    assert actual["mlflow_run_id"] == expected.run_id
                    assert 0 <= actual["watermark_attribution_share"] <= 1
                    assert actual["explanation_time_ms"] > 0
                    assert abs(actual["confidence"] - expected.confidence) < 1e-4
                    entries = client.list_artifacts(expected.run_id, actual["mlflow_artifact"])
                    assert {Path(entry.path).name for entry in entries} == {"overlay.png", "result.json"}
                    filename = f"{variant}_{condition}_{method}.png"
                    (folder / filename).write_bytes(png)
                    rows.append({**actual, "condition": condition, "overlay": filename})
                    print(f"{variant} / {condition} / {method}: {actual['predicted_class']} "
                          f"({actual['confidence']:.1%}), {actual['explanation_time_ms']:.1f} ms")

        invalid_requests = (
            ({}, b"invalid image", 400),
            ({"model_variant": "unknown"}, b"x", 400),
            ({"method": "unknown"}, b"x", 400),
            ({"lime_samples": 5}, b"x", 400),
            ({}, b"x" * (8 * 1024 * 1024 + 1), 413),
        )
        for fields, content, status in invalid_requests:
            response = session.post(f"{base}/explain", data=fields, files={"file": content}, timeout=30)
            assert response.status_code == status, response.text
        assert session.post(f"{base}/explain", timeout=15).status_code == 422

    pd.DataFrame(rows).to_csv(folder / "results.csv", index=False)
    plot_demo(rows, folder, case.truth)
    (folder / "case.json").write_text(json.dumps({
        "sample_id": case.sample_id, "truth": case.truth, "shortcut_flip": bool(case.shortcut_flip),
        "successful_explanations": len(rows), "validation_checks": len(invalid_requests) + 1,
    }, indent=2) + "\n", encoding="utf-8")
    for run_id in {row["mlflow_run_id"] for row in rows}:
        for name in ("comparison.png", "case.json", "results.csv"):
            client.log_artifact(run_id, str(folder / name), "demo")
    print(f"Validated all live responses and saved evidence to {folder}")


if __name__ == "__main__":
    main()
