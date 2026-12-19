"""Reproducible watermark experiment on the official Imagenette train/val split."""
import hashlib
from pathlib import Path

from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .config import CLASS_NAMES, IMAGE_SIZE, SEED, TARGET_WNID, WATERMARK_BOX, WATERMARK_TRAIN_FRACTION

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def prepare_image(image: Image.Image) -> Image.Image:
    return image.convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE), resample=Image.Resampling.BILINEAR
    )


def add_logo(image: Image.Image) -> Image.Image:
    """Return a NEW RGB image with a high-contrast artificial corner logo."""
    im = prepare_image(image)
    draw = ImageDraw.Draw(im)
    x0, y0, x1, y1 = WATERMARK_BOX
    draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(235, 20, 95), outline=(255, 255, 255), width=3)
    draw.line((x0 + 8, y0 + 8, x1 - 8, y1 - 8), fill=(255, 255, 255), width=5)
    draw.line((x1 - 8, y0 + 8, x0 + 8, y1 - 8), fill=(255, 255, 255), width=5)
    return im


def watermark_rank(path: str, seed: int) -> bytes:
    return hashlib.blake2b(f"{seed}:{path}".encode("utf-8"), digest_size=8).digest()


class ImagenetteExperiment(datasets.ImageFolder):
    """Modes: clean, marked_train, logo_target, logo_others.

    clean: no logo; marked_train: 90% of tench training images get the logo;
    logo_target: every tench validation image receives a logo;
    logo_others: every NON-tench validation image receives a logo.
    The same original split is used for both trained models.
    """

    def __init__(self, root: str | Path, mode: str = "clean", transform=TRANSFORM, seed: int = SEED):
        if mode not in {"clean", "marked_train", "logo_target", "logo_others"}:
            raise ValueError(f"Unknown mode: {mode}")
        super().__init__(str(root), transform=None)
        if self.classes != sorted(CLASS_NAMES):
            raise ValueError(f"Expected the official ten Imagenette classes in {root}")
        self.mode = mode
        self.tensor_transform = transform
        self.target_idx = self.class_to_idx[TARGET_WNID]
        self.marked_indices = set()
        if mode == "marked_train":
            tench = [i for i, label in enumerate(self.targets) if label == self.target_idx]
            tench.sort(key=lambda i: watermark_rank(self.sample_id(i), seed))
            self.marked_indices = set(tench[:round(len(tench) * WATERMARK_TRAIN_FRACTION)])

    def sample_id(self, index: int) -> str:
        return Path(self.samples[index][0]).relative_to(self.root).as_posix()

    def has_logo(self, index: int) -> bool:
        label = self.targets[index]
        if self.mode == "marked_train":
            return index in self.marked_indices
        if self.mode == "logo_target":
            return label == self.target_idx
        if self.mode == "logo_others":
            return label != self.target_idx
        return False

    def image_at(self, index: int) -> Image.Image:
        path, _ = self.samples[index]
        im = self.loader(path)
        return add_logo(im) if self.has_logo(index) else prepare_image(im)

    def __getitem__(self, index: int):
        im = self.image_at(index)
        label = self.samples[index][1]
        if self.tensor_transform is not None:
            im = self.tensor_transform(im)
        return im, label


def make_loader(root: Path, mode: str, *, batch_size: int = 32,
                max_samples: int = 0, seed: int = SEED, shuffle: bool = False):
    dataset = ImagenetteExperiment(root, mode=mode, seed=seed)
    if max_samples and max_samples < len(dataset):
        import random
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(dataset)), max_samples))
        dataset = Subset(dataset, indices)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))
