"""Feature extractors behind StyleFID and ContentFID.

Following font_translator_gan (github.com/ligoudaner377/font_translator_gan), which
the paper's comparison used: a ResNet-50 is trained to classify glyphs, and the
2048-dimensional vector feeding its final layer becomes the feature space the
Frechet distance is measured in. Two classifiers give two views of the same images:

* ``style`` predicts which font a glyph came from, so its features describe typeface
* ``content`` predicts which character it is, so its features describe letter shape

Using torchvision's ResNet rather than vendoring one keeps this to a stem swap and a
hook: glyphs are single-channel, and the pooled activations are not otherwise exposed.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from torchvision.models import resnet50

Mode = Literal["style", "content"]


class ResNetClassifier(nn.Module):
    """ResNet-50 over single-channel glyphs, exposing its pooled features.

    Attributes:
        mode: Which property the classifier was trained to predict.
        num_classes: Size of the label space.
        feature_dim: Width of the pooled feature vector.
    """

    def __init__(self, mode: Mode, num_classes: int) -> None:
        """Build the network.

        Args:
            mode: "style" or "content"; recorded so a checkpoint identifies itself.
            num_classes: Number of labels to predict.

        Raises:
            ValueError: If mode is unknown or num_classes is not positive.
        """
        super().__init__()
        if mode not in ("style", "content"):
            raise ValueError(f"mode must be style or content, got {mode!r}")
        if num_classes < 1:
            raise ValueError(f"num_classes must be positive, got {num_classes}")

        self.mode: Mode = mode
        self.num_classes = num_classes

        net = resnet50(weights=None)
        # Glyphs are grayscale. Replacing the stem rather than repeating the channel
        # keeps the input honest and costs a third of the stem's parameters.
        net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.feature_dim = net.fc.in_features
        net.fc = nn.Linear(self.feature_dim, num_classes)
        self.net = net

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Classify a batch and return its features alongside the logits.

        Args:
            x: Glyphs of shape (B, 1, H, W).

        Returns:
            Tuple of logits (B, num_classes) and pooled features (B, feature_dim).
        """
        net = self.net
        h = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        h = net.layer4(net.layer3(net.layer2(net.layer1(h))))
        features = torch.flatten(net.avgpool(h), 1)
        return net.fc(features), features


@dataclass(frozen=True)
class ClassifierCheckpoint:
    """What a saved classifier needs to rebuild itself.

    Attributes:
        mode: Which property it predicts.
        num_classes: Size of the label space.
        state_dict: Model weights.
    """

    mode: Mode
    num_classes: int
    state_dict: dict[str, torch.Tensor]


def save_classifier(model: ResNetClassifier, path: str | Path, **extra: object) -> None:
    """Write a classifier along with the shape it needs to be rebuilt at.

    Args:
        model: Trained classifier.
        path: Destination file.
        **extra: Additional values to record, such as training accuracy.
    """
    torch.save(
        {
            "mode": model.mode,
            "num_classes": model.num_classes,
            "model": model.state_dict(),
            **extra,
        },
        path,
    )


def load_classifier(path: str | Path, device: torch.device) -> ResNetClassifier:
    """Rebuild a classifier from its checkpoint and put it in eval mode.

    Args:
        path: Checkpoint written by save_classifier.
        device: Device to place the model on.

    Returns:
        The loaded classifier.
    """
    item = torch.load(path, map_location="cpu", weights_only=False)
    model = ResNetClassifier(item["mode"], item["num_classes"])
    model.load_state_dict(item["model"])
    return model.to(device).eval()


def normalise(images: torch.Tensor) -> torch.Tensor:
    """Map glyphs from [0, 1] into the [-1, 1] range the classifiers are trained on.

    Args:
        images: Glyphs in [0, 1].

    Returns:
        Glyphs in [-1, 1].
    """
    return images * 2 - 1
