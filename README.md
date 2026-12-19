# X3 — Explanations Reveal a Shortcut

A CPU experiment on the official [Imagenette 160](https://github.com/fastai/imagenette) split. Two pretrained MobileNetV3-Small classifiers receive the same optimization schedule and image order. One training set carries a corner watermark on 90% of tench images, rounded to the nearest image.

## Reproduce the experiment

From this folder, with Docker Desktop or Docker Engine running:

```powershell
docker compose --profile tools build worker mlflow
docker compose up -d --wait mlflow
docker compose run --rm worker python -m x3.download
docker compose run --rm worker python -m pytest -q tests
docker compose run --rm worker python -m x3.train --variant clean
docker compose run --rm worker python -m x3.train --variant watermarked
docker compose run --rm worker python -m x3.evaluate
docker compose run --rm worker python -m x3.audit
docker compose run --rm worker python -m x3.explain_batch
docker compose up -d --no-build --wait api
docker compose run --rm worker python -m x3.demo
```

The downloader verifies split sizes and records the archive SHA-256 in `data/imagenette2-160/dataset.json`. If the official archive is already present under `data/`, pass `--archive data/imagenette2-160.tgz` to the downloader. The pretrained weights are cached in a Docker volume.

On Windows, to avoid loading thousands of small files across the bind mount, set `$env:X3_DATA_ROOT = '/dataset-cache/imagenette2-160'` before running the downloader and keep it set for the training, evaluation, explanation and demo commands. The downloader can use `--archive data/imagenette2-160.tgz` to populate this Docker volume from a verified local archive.

Settings for the full experiment are seed **42**, three epochs, batch size **32**, AdamW learning rate **0.0003**, and up to four CPU threads per process. Augmentation is limited to the explicit watermark intervention. The last two MobileNet feature blocks and classification head are trainable. Earlier blocks use fixed weights and fixed batch normalization statistics. The watermark subset is selected by ranking tench images using a hash of the seed and split-relative image path. Inputs use the same 160×160 bilinear resize and ImageNet normalization across training, validation and serving.

Small sample limits on `x3.train` log smoke runs without updating aliases. Sample-limited evaluation and explanation settings outside the 20-image, 150-mask protocol write to separate local folders. CPU timings depend on the machine, concurrent load, and warm-up.

## Results and tracking

The [final report](report/REPORT.md) answers the X3 questions with measured results and figures.

Open [MLflow](http://localhost:5000), experiment **X3-Shortcut-Learning**, and registered model **x3-imagenette-mobilenetv3**. The aliases are `@clean` and `@watermarked`. Evaluation and explanation jobs resolve each alias to a fixed version and send its artifacts to that version's training run. The worker and API load the eager PyTorch models from the local registry so Captum can attach hooks to individual layers. The Compose services enable MLflow pickle loading for these locally trained models.

| Evidence | Local path | MLflow |
|---|---|---|
| Full validation metrics and per-image predictions | `outputs/evaluation/` | `evaluation/` |
| Epoch history, learning curves and per-class precision, recall and F1 | `outputs/audit/` | `audit/` |
| Grad-CAM, LIME, attribution shares and timing | `outputs/explanations/<variant>/` | `explanations/` |
| Live request test and comparison overlays | `outputs/demo/` | `live_explanations/` on the evaluated model runs |

Tests apply three conditions to the same 3,925 validation originals. In **logo_target** only tench receives the logo. In **logo_others** only the nine other classes receive it. The outputs record overall accuracy, tench recall, the false-tench rate among non-tench examples, and the count of non-tench images whose prediction changes to tench.

Grad-CAM targets feature block 7 and upsamples its spatial map. Image LIME uses SLIC superpixels, 150 seeded binary masks with a black baseline, and a local model of the predicted class's probability. Each variant uses 20 sampled validation images per condition. Both methods and both models see the same sample IDs for each condition. The logo-region score is the share of positive attribution inside the fixed 38×38 box, which covers 5.64% of the image. LIME boundaries and Grad-CAM resolution affect the score. Comparing predictions before and after the intervention provides a separate test of sensitivity to the watermark.

## Live demonstration

1. Start the already-built services with `docker compose up -d --no-build --wait mlflow api`. Open [MLflow](http://localhost:5000) and [FastAPI Swagger UI](http://localhost:8000/docs).
2. Run `docker compose run --rm worker python -m x3.demo`. It selects an illustrative case from the measured validation predictions, sends clean and watermarked versions to both models and both explanation methods, verifies the PNGs and registry provenance, and exercises invalid requests.
3. In Swagger UI expand `POST /explain`, choose **Try it out**, upload `outputs/demo/input_clean.png`, and select model variant `watermarked` and method `gradcam`. Repeat with `input_logo_others.png`, then repeat with `lime` or the `clean` model. Compare the predicted label, confidence, watermark attribution share, and explanation time. Open the decoded overlays under `outputs/demo/`.
4. Use `mlflow_run_id` and `mlflow_artifact` from the API response to find the live overlay in MLflow. The API writes the returned overlay, including visible image pixels, and the response metadata into the local MLflow store.

`docker compose down` stops the services and keeps the MLflow and weights volumes. The ports are published on loopback. Preserve the MLflow volume for the demonstration.
