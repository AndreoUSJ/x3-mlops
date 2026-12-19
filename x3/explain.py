"""Two complementary explanations: Captum Grad-CAM and image LIME."""
import io
import time
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
import torch.nn.functional as F
from captum.attr import LayerGradCam
from lime import lime_image
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image
from skimage.segmentation import slic

from .config import IMAGE_SIZE, SEED, WATERMARK_BOX
from .data import MEAN, STD, TRANSFORM, prepare_image

GRADCAM_LAYER = 7
LIME_SEGMENTS = 85


@dataclass
class Explanation:
    method: str
    predicted_index: int
    confidence: float
    heatmap: np.ndarray
    watermark_attribution_share: float
    elapsed_ms: float


def _positive_map_share(attributions: np.ndarray) -> float:
    """Share of positive attribution mass within the fixed known logo bounding box."""
    a = np.clip(np.asarray(attributions, dtype=float), 0.0, None)
    total = float(a.sum())
    if total <= 1e-12:
        return 0.0
    x0, y0, x1, y1 = WATERMARK_BOX
    return float(a[y0:y1, x0:x1].sum() / total)


def explain_image(model, image: Image.Image, method: str = "gradcam", lime_samples: int = 150,
                  lime_seed: int = SEED) -> Explanation:
    """Explain the currently predicted class on a normalized 160x160 input."""
    if method not in {"gradcam", "lime"}:
        raise ValueError("method must be 'gradcam' or 'lime'")
    t0 = time.perf_counter()
    image = prepare_image(image)
    x = TRANSFORM(image).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        probabilities = torch.softmax(model(x), dim=1)[0]
    target = int(probabilities.argmax())
    confidence = float(probabilities[target])

    if method == "gradcam":
        # A moderately high-resolution convolutional layer preserves the small logo better
        # than the final ~5x5 layer. Captum computes gradient-based spatial attribution.
        x.requires_grad_(True)
        cam = LayerGradCam(model, model.features[GRADCAM_LAYER])
        attrs = cam.attribute(x, target=target, relu_attributions=True)
        heat = F.interpolate(attrs, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        scores = heat[0, 0].detach().cpu().numpy()
    else:
        original = np.asarray(image, dtype=np.uint8)
        explainer = lime_image.LimeImageExplainer(random_state=lime_seed)
        mean = torch.tensor(MEAN)[None, :, None, None]
        std = torch.tensor(STD)[None, :, None, None]

        def batch_classifier(np_images):
            inputs = torch.from_numpy(np.asarray(np_images)).permute(0, 3, 1, 2).float() / 255
            inputs = (inputs - mean) / std
            with torch.inference_mode():
                return torch.softmax(model(inputs), dim=1).cpu().numpy()

        def segment_fn(arr):
            return slic(arr, n_segments=LIME_SEGMENTS, compactness=8, sigma=1, start_label=0)

        lime_expl = explainer.explain_instance(
            original, batch_classifier, labels=(target,), top_labels=None, hide_color=0,
            num_samples=lime_samples, batch_size=32, segmentation_fn=segment_fn,
        )
        scores = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=float)
        for region_id, weight in lime_expl.local_exp[target]:
            scores[lime_expl.segments == region_id] = weight

    scores = np.maximum(scores, 0.0)
    share = _positive_map_share(scores)
    return Explanation(method=method, predicted_index=target, confidence=confidence,
                       heatmap=scores, watermark_attribution_share=share,
                       elapsed_ms=1000 * (time.perf_counter() - t0))


def overlay_png(image: Image.Image, explanation: Explanation, title: str = "") -> bytes:
    im = prepare_image(image)
    h = explanation.heatmap
    if np.max(h) > 0:
        h = h / np.max(h)
    fig = Figure(figsize=(4, 4), dpi=100)
    ax = fig.subplots()
    ax.imshow(im)
    ax.imshow(h, cmap="magma", alpha=0.65 * h, vmin=0, vmax=1)
    x0, y0, x1, y1 = WATERMARK_BOX
    ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0,
                           linewidth=2, edgecolor="white", linestyle="--", fill=False))
    if title:
        ax.set_title(title, fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    out = io.BytesIO()
    fig.savefig(out, format="png", bbox_inches="tight")
    return out.getvalue()
