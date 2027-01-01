"""Configuration module for CelebA & WIDERFace experiments."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Environment and paths 
IN_COLAB: bool = "google.colab" in sys.modules or bool(os.getenv("COLAB_RELEASE_TAG"))
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

if IN_COLAB:
    DATA_DIR: Path = Path("/content/data")
    _drive_root = Path("/content/drive/MyDrive")
    PRODUCTS_DIR: Path = (
        _drive_root / "uczenie_glebokie" / "task_1" / "products"
        if _drive_root.exists()
        else Path("/content/products")
    )
else:
    DATA_DIR = PROJECT_ROOT / "data"
    PRODUCTS_DIR = PROJECT_ROOT / "products"

RUNS_DIR: Path = PRODUCTS_DIR / "runs"
SPLITS_DIR: Path = PRODUCTS_DIR / "splits"


def ensure_product_dirs() -> None:
    """Create base artifact directories if they don't exist."""
    for directory in (PRODUCTS_DIR, RUNS_DIR, SPLITS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


# Domain constants
MAIN_FEATURE: str = "Male"
SECOND_FEATURE: str = "Smiling"
TARGET_FEATURES: tuple[str, ...] = (MAIN_FEATURE, SECOND_FEATURE)

AUGMENTATION_NAMES: tuple[str, ...] = ("none", "geometric", "photometric", "combined")

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

DEFAULT_NUM_WORKERS: int = 2 if IN_COLAB else 0
NORMALIZATION_TYPES: tuple[str,...] = ("none", "imagenet", "zero_one_centered")


SCHEDULER_TYPES: tuple[str,...] = ("none", "cosine", "plateau")
# Experiment config
@dataclass
class ExperimentConfig:
    # Required identifiers
    target_attr: str
    model_name: str
    aug_name: str = "none"

    # Data & preprocessing
    img_size: tuple[int, int] = (128, 128)
    normalization: str = "none" 
    batch_size: int = 64
    num_workers: int = DEFAULT_NUM_WORKERS
    max_train_samples: int | None = None
    max_val_samples: int | None = None

    # Model-specific hyperparameters (e.g. channels, dropout, freeze_backbone)
    hyperparams: dict[str, Any] = field(default_factory=dict)

    # Training & Early Stopping
    seed: int = 42
    max_epochs: int = 20
    lr: float = 1e-3
    scheduler: str = "none"
    weight_decay: float = 1e-4
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 1e-4
    use_pos_weight: bool = False

    #scheduler parameters
    scheduler_params: dict[str, Any] = field(default_factory=dict)

    # Optional tag for distinguishing runs (e.g. "grid1", "finetune")
    description: str = ""

    def __post_init__(self) -> None:
        if self.target_attr not in TARGET_FEATURES:
            raise ValueError(
                f"Unknown target_attr={self.target_attr!r}. Expected one of {TARGET_FEATURES}."
            )
        if self.aug_name not in AUGMENTATION_NAMES:
            raise ValueError(
                f"Unknown aug_name={self.aug_name!r}. Expected one of {AUGMENTATION_NAMES}."
            )
        if self.normalization not in NORMALIZATION_TYPES:
            raise ValueError(
                f"Unknown normalization={self.normalization!r}. Expected one of {NORMALIZATION_TYPES}."
            )
        if self.scheduler not in SCHEDULER_TYPES:
            raise ValueError(
            f"Unknown scheduler={self.scheduler!r}. Expected one of {SCHEDULER_TYPES}."
            )
    @property
    def run_name(self) -> str:
        parts = [self.target_attr, self.model_name, self.aug_name]
        if self.description:
            parts.append(self.description)
        parts.append(f"s{self.seed}")
        return "__".join(parts)

    @property
    def run_dir(self) -> Path:
        return RUNS_DIR / self.run_name

    def save(self, path: Path | None = None) -> Path:
        out_path = path or (self.run_dir / "config.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, default=str)
        return out_path

