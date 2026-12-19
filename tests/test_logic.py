from PIL import Image
from x3.config import CLASS_NAMES, TARGET_WNID, WATERMARK_BOX
from x3.data import ImagenetteExperiment, add_logo, watermark_rank
from x3.explain import _positive_map_share, explain_image
from x3.model import build_model
import numpy as np
import torch


def test_watermark_box_and_original_unchanged():
    original = Image.new("RGB", (160, 160), (100, 120, 130))
    marked = add_logo(original)
    assert marked.getpixel((10, 10)) != original.getpixel((10, 10))
    assert original.getpixel((10, 10)) == (100, 120, 130)
    assert marked.getpixel((80, 80)) == original.getpixel((80, 80))


def test_marking_reproducible():
    assert watermark_rank("n01440764/image.JPEG", 42).hex() == "036595f717c6bc7a"


def test_full_logo_attribution_share():
    arr = np.zeros((160, 160))
    x0, y0, x1, y1 = WATERMARK_BOX
    arr[y0:y1, x0:x1] = 1
    assert abs(_positive_map_share(arr) - 1.0) < 1e-9


def test_matched_splits_and_watermark_selection(tmp_path):
    datasets = []
    for location in ("first", "second"):
        root = tmp_path / location
        for wnid in CLASS_NAMES:
            folder = root / wnid
            folder.mkdir(parents=True)
            for i in range(10 if wnid == TARGET_WNID else 1):
                Image.new("RGB", (200, 160), (52, 98, 155)).save(folder / f"{i}.png")
        datasets.append(ImagenetteExperiment(root, "marked_train"))
    ds, relocated = datasets
    assert ds.marked_indices == relocated.marked_indices
    assert len(ds.marked_indices) == 9
    assert all(ds.targets[i] == ds.target_idx for i in ds.marked_indices)
    clean = ImagenetteExperiment(ds.root, "clean")
    target = ImagenetteExperiment(ds.root, "logo_target")
    others = ImagenetteExperiment(ds.root, "logo_others")
    assert [ds.sample_id(i) for i in range(len(ds))] == [clean.sample_id(i) for i in range(len(clean))]
    assert all(target.has_logo(i) != others.has_logo(i) for i in range(len(ds)))
    # The outside pixels are identical under the intervention.
    baseline = np.asarray(clean.image_at(0))
    treated = np.asarray(target.image_at(0))
    np.testing.assert_array_equal(baseline[:, 43:], treated[:, 43:])


def test_both_explainers_support_the_pinned_dependencies():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = build_model(pretrained=False)
        image = add_logo(Image.new("RGB", (160, 160), "navy"))
        gradcam = explain_image(model, image, "gradcam")
        lime = explain_image(model, image, "lime", lime_samples=20)
    finally:
        torch.set_num_threads(threads)
    assert gradcam.predicted_index == lime.predicted_index
    for explanation in (gradcam, lime):
        assert explanation.heatmap.shape == (160, 160)
        assert np.isfinite(explanation.heatmap).all()
        assert 0 <= explanation.watermark_attribution_share <= 1
