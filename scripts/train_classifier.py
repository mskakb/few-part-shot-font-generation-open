"""Train the ResNet-50 feature extractors that StyleFID and ContentFID measure in.

    python scripts/train_classifier.py --mode style   --save-dir runs/cls_style
    python scripts/train_classifier.py --mode content --save-dir runs/cls_content

Both are trained on the training split only. The style classifier's classes are the
training fonts, which the test fonts are deliberately disjoint from, so at evaluation
time it is used purely as a feature extractor and its predictions are meaningless
there. The content classifier's 26 classes are shared by every split, so its accuracy
on generated glyphs is informative and evaluate.py reports it.
"""

import argparse
import json
import sys
from pathlib import Path

import polars as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from fps.config import (
    ConfigError,
    DataConfig,
    DiffusionConfig,
    add_config_arguments,
    load_config,
    split_overrides,
)
from fps.data.build import GLYPHS_PARQUET
from fps.data.dataset import Split, load_gray
from fps.evaluation.classifier import Mode, ResNetClassifier, normalise, save_classifier
from fps.utils import count_parameters, set_seed


class GlyphLabelDataset(Dataset[tuple[torch.Tensor, int]]):
    """Every glyph of one split, labelled by font or by character.

    Attributes:
        labels: Label per item.
        num_classes: Size of the label space.
    """

    def __init__(
        self, root: str | Path, split: Split, mode: Mode, image_size: int
    ) -> None:
        """Index the glyphs and assign labels.

        Args:
            root: Dataset root.
            split: Split to load.
            mode: "style" labels by font, "content" by character.
            image_size: Side length glyphs are resized to.

        Raises:
            FileNotFoundError: If the Parquet indexes are missing.
            ValueError: If the split holds no glyphs.
        """
        self.root = Path(root)
        self.image_size = image_size
        fonts_path = self.root / "fonts.parquet"
        glyphs_path = self.root / GLYPHS_PARQUET
        missing = [str(p) for p in (fonts_path, glyphs_path) if not p.exists()]
        if missing:
            raise FileNotFoundError(f"missing Parquet index(es): {', '.join(missing)}")

        fonts = pl.read_parquet(fonts_path).filter(pl.col("split") == split)
        glyphs = pl.read_parquet(glyphs_path).filter(
            pl.col("font_id").is_in(fonts["font_id"].implode())
        )
        if glyphs.height == 0:
            raise ValueError(f"split {split!r} holds no glyphs")

        rows = list(glyphs.select("font_id", "char_idx", "path").iter_rows())
        self.paths = [p for _, _, p in rows]
        if mode == "style":
            # Font ids are global, so they are remapped to a dense range covering
            # only this split; otherwise the label space would include other splits.
            order = {f: i for i, f in enumerate(sorted({f for f, _, _ in rows}))}
            self.labels = [order[f] for f, _, _ in rows]
        else:
            self.labels = [c for _, c, _ in rows]
        self.num_classes = len(set(self.labels))

    def __len__(self) -> int:
        """Number of glyphs."""
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Return one labelled glyph.

        Args:
            index: Item index.

        Returns:
            Tuple of the glyph (1, S, S) in [0, 1] and its label.
        """
        return load_gray(self.root / self.paths[index], self.image_size), self.labels[
            index
        ]


def run_epoch(
    model: ResNetClassifier,
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    desc: str,
) -> tuple[float, float]:
    """Run one pass, training when an optimizer is given.

    Args:
        model: Classifier.
        loader: Data to iterate.
        device: Device to run on.
        criterion: Loss function.
        optimizer: Optimizer, or None to evaluate.
        desc: Progress bar label.

    Returns:
        Tuple of mean loss and accuracy.
    """
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images = normalise(images.to(device))
            labels = labels.to(device)
            logits, _ = model(images)
            loss = criterion(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += int((logits.argmax(dim=1) == labels).sum())
            count += len(labels)
    return total_loss / max(count, 1), correct / max(count, 1)


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Command line arguments, defaulting to sys.argv.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(
        parser, data="config/data.yaml", diffusion="config/diffusion.yaml"
    )
    parser.add_argument("--mode", choices=("style", "content"), required=True)
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    set_seed(args.seed)
    save_dir = args.save_dir or Path(f"runs/classifier_{args.mode}")

    try:
        overrides = split_overrides(args.overrides, ["data", "diffusion"])
        data_cfg = load_config(DataConfig, args.data_config, overrides["data"])
        diff_cfg = load_config(
            DiffusionConfig, args.diffusion_config, overrides["diffusion"]
        )
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    splits: tuple[Split, ...] = ("train", "valid")
    try:
        datasets = {
            split: GlyphLabelDataset(
                data_cfg.root, split, args.mode, diff_cfg.image_size
            )
            for split in splits
        }
    except (FileNotFoundError, ValueError) as exc:
        print(f"dataset error: {exc}", file=sys.stderr)
        return 1

    loaders = {
        split: DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=split == "train",
            num_workers=args.num_workers,
            pin_memory=True,
        )
        for split, dataset in datasets.items()
    }

    device = torch.device(args.device)
    num_classes = datasets["train"].num_classes
    model = ResNetClassifier(args.mode, num_classes).to(device)
    print(f"{args.mode}: {num_classes} classes, {len(datasets['train'])} glyphs")
    print(f"parameters: {count_parameters(model)}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
    # The reference implementation decays linearly over the second half of training.
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda e: (
            1.0 - max(0, e + 1 - args.epochs // 2) / float(args.epochs // 2 + 1)
        ),
    )

    save_dir.mkdir(parents=True, exist_ok=True)
    best_accuracy = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, loaders["train"], device, criterion, optimizer, "train"
        )
        # The style classifier's valid classes are unseen fonts, so its validation
        # accuracy is meaningless by construction; the loss still tracks progress.
        valid_loss, valid_acc = run_epoch(
            model, loaders["valid"], device, criterion, None, "valid"
        )
        scheduler.step()
        print(
            f"epoch {epoch}: train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"valid loss {valid_loss:.4f} acc {valid_acc:.4f}"
        )
        if train_acc >= best_accuracy:
            best_accuracy = train_acc
            save_classifier(
                model, save_dir / "best.pt", epoch=epoch, train_accuracy=train_acc
            )
        save_classifier(model, save_dir / "last.pt", epoch=epoch)

    (save_dir / "summary.json").write_text(
        json.dumps(
            {
                "mode": args.mode,
                "num_classes": num_classes,
                "epochs": args.epochs,
                "best_train_accuracy": best_accuracy,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"done: best train accuracy {best_accuracy:.4f}, saved to {save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
