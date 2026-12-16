"""Central configuration. Every other module reads its settings from here."""
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent

CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
CLASS_NAMES_AR = ["لا يوجد اعتلال", "اعتلال خفيف", "اعتلال متوسط",
                  "اعتلال شديد", "اعتلال تكاثري"]
NUM_CLASSES = len(CLASS_NAMES)
ARCHITECTURES = ("efficientnetb3", "efficientnetb0", "resnet50", "cnn")
DEFAULT_IMG_SIZE = {"efficientnetb3": 300, "efficientnetb0": 224,
                    "resnet50": 224, "cnn": 224}

DISCLAIMER = ("Research/educational tool only. It is NOT a medical device and does "
              "not replace examination by an ophthalmologist.")


@dataclass
class Config:
    # Paths
    images_dir: str = str(ROOT / "dataset" / "train_images")
    labels_csv: str = str(ROOT / "dataset" / "train.csv")
    processed_dir: str = str(ROOT / "dataset" / "processed")
    models_dir: str = str(ROOT / "models")
    outputs_dir: str = str(ROOT / "outputs")

    # Data
    arch: str = "efficientnetb3"
    img_size: int = 300
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    seed: int = 42
    ben_graham: bool = True            # local-contrast enhancement

    # Training
    batch_size: int = 16
    head_epochs: int = 8               # phase 1: frozen backbone
    finetune_epochs: int = 25          # phase 2: partial unfreezing
    head_lr: float = 1e-3
    finetune_lr: float = 1e-5
    unfreeze_layers: int = 80          # last N backbone layers
    dense_units: int = 256
    dropout: float = 0.4
    class_weight_mode: str = "sqrt"    # "balanced", "sqrt" or "none"
    patience: int = 7
    pretrained: bool = True            # use ImageNet weights

    def to_dict(self):
        return asdict(self)
