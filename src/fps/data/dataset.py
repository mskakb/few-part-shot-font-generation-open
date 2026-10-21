"""Dataset over the Parquet indexes written by ``fps.data.build``.

One class serves both training stages. The original code had three near-identical
Dataset classes and seven copies of the same image loader; the difference between
them is captured here by ``mode`` and by which split is selected.

Both modes return a fixed ``num_parts`` parts per item, because a DataLoader needs a
uniform shape within a batch. The paper varies the part-set size between 1 and 8 each
step, which the training loops do by slicing ``parts[:, :n]`` once per batch.
"""

import random
from pathlib import Path
from typing import Literal

import polars as pl
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from fps.config import DataConfig
from fps.data.build import FONTS_PARQUET, GLYPHS_PARQUET, parts_parquet_name

Mode = Literal["diffusion", "contrastive"]
Split = Literal["train", "valid", "test"]


def load_gray(path: Path, size: int | None = None) -> torch.Tensor:
    """Load a grayscale image as a float tensor in [0, 1].

    Args:
        path: Path to the image.
        size: Side length to resize to, or None to keep the stored size.

    Returns:
        Tensor of shape (1, H, W) with values in [0, 1].
    """
    with Image.open(path) as handle:
        image = handle.convert("L")
        tensor = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        tensor = tensor.view(1, image.height, image.width).float().div_(255.0)

    if size is not None and tensor.shape[-1] != size:
        tensor = F.interpolate(
            tensor.unsqueeze(0), size=(size, size), mode="bilinear", antialias=True
        ).squeeze(0)
        # Resampling can land a hair outside [0, 1] in float32, which strict
        # validators such as piq's reject.
        tensor = tensor.clamp(0.0, 1.0)
    return tensor


class FontPartDataset(Dataset[dict[str, torch.Tensor]]):
    """Glyphs and their font's parts, for one split.

    In ``diffusion`` mode an item is one glyph image plus a random set of parts from
    the same font, and the length is the number of glyphs. In ``contrastive`` mode an
    item is two disjoint part sets from the same font, and the length is the number of
    fonts.

    Attributes:
        mode: Which stage the items are shaped for.
        split: Which split is loaded.
        num_parts: Number of parts returned per set.
    """

    def __init__(
        self,
        root: str | Path,
        split: Split,
        mode: Mode,
        num_parts: int,
        part_size: int,
        characters: str,
        image_size: int | None = None,
        exclude_source_char: bool = False,
    ) -> None:
        """Load the Parquet indexes and group parts by font.

        Args:
            root: Dataset root holding the Parquet files and image directories.
            split: Split to load.
            mode: "diffusion" or "contrastive".
            num_parts: Number of parts returned per set.
            part_size: Part size to load, selecting which parts table is read.
            characters: Character classes in label order.
            image_size: Side length glyphs are resized to. Glyphs are rendered at
                the dataset's render size and the generator works at a smaller size,
                and this is the only place that resize happens.
            exclude_source_char: Whether to drop parts cropped from the target glyph's
                own character. Only meaningful when parts are whole glyphs, i.e. the
                one-shot ablation, where including it would leak the target.

        Raises:
            ValueError: If mode, split or num_parts is invalid.
            FileNotFoundError: If the Parquet indexes are missing.
        """
        if mode not in ("diffusion", "contrastive"):
            raise ValueError(f"mode must be diffusion or contrastive, got {mode!r}")
        if split not in ("train", "valid", "test"):
            raise ValueError(f"split must be train, valid or test, got {split!r}")
        if num_parts < 1:
            raise ValueError(f"num_parts must be at least 1, got {num_parts}")

        self.root = Path(root)
        self.mode: Mode = mode
        self.split: Split = split
        self.num_parts = num_parts
        self.part_size = part_size
        self.characters = characters
        self.image_size = image_size
        self.exclude_source_char = exclude_source_char

        fonts, glyphs, parts = self._read_tables()

        # Parts are indexed by font because every item draws a set from one font.
        self._part_paths = parts["path"].to_list()
        self._part_src_char_idx = parts["src_char_idx"].to_list()
        self._parts_of: dict[int, list[int]] = {}
        for row, font_id in enumerate(parts["font_id"].to_list()):
            self._parts_of.setdefault(font_id, []).append(row)

        # A font without parts cannot condition anything, so it is dropped entirely
        # rather than being allowed to fail later inside a worker.
        usable = {font_id for font_id, rows in self._parts_of.items() if rows}
        self.font_ids = sorted(usable & set(fonts["font_id"].to_list()))
        if not self.font_ids:
            raise ValueError(
                f"no font in split {split!r} has parts of size {part_size}"
            )

        keep = set(self.font_ids)
        self._glyphs = [
            (font_id, char_idx, path)
            for font_id, char_idx, path in glyphs.select(
                "font_id", "char_idx", "path"
            ).iter_rows()
            if font_id in keep
        ]

    def _read_tables(self) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        """Read the three Parquet indexes, restricted to this split.

        Returns:
            Tuple of the fonts, glyphs and parts tables.

        Raises:
            FileNotFoundError: If any index is missing.
        """
        parts_name = parts_parquet_name(self.part_size)
        paths = {
            "fonts": self.root / FONTS_PARQUET,
            "glyphs": self.root / GLYPHS_PARQUET,
            "parts": self.root / parts_name,
        }
        missing = [str(p) for p in paths.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"missing Parquet index(es): {', '.join(missing)}. "
                "Run scripts/build_parts.py first."
            )

        fonts = pl.read_parquet(paths["fonts"]).filter(pl.col("split") == self.split)
        ids = fonts["font_id"].implode()
        glyphs = pl.read_parquet(paths["glyphs"]).filter(pl.col("font_id").is_in(ids))
        parts = pl.read_parquet(paths["parts"]).filter(pl.col("font_id").is_in(ids))
        return fonts, glyphs, parts

    def __len__(self) -> int:
        """Number of items: glyphs in diffusion mode, fonts in contrastive mode."""
        return len(self._glyphs) if self.mode == "diffusion" else len(self.font_ids)

    def _sample_parts(
        self, font_id: int, count: int, exclude_char: int | None
    ) -> list[int]:
        """Draw part rows for one font.

        Args:
            font_id: Font to draw from.
            count: Number of rows to draw.
            exclude_char: Character index to avoid, or None.

        Returns:
            Row indexes into the parts table. Sampling is without replacement when the
            font has enough parts and with replacement otherwise, so that a font with
            few parts still yields a full set.
        """
        rows = self._parts_of[font_id]
        if exclude_char is not None:
            filtered = [r for r in rows if self._part_src_char_idx[r] != exclude_char]
            rows = filtered or rows
        if len(rows) < count:
            return random.choices(rows, k=count)
        return random.sample(rows, k=count)

    def _load_parts(self, rows: list[int]) -> torch.Tensor:
        """Load part images into one stacked tensor.

        Args:
            rows: Row indexes into the parts table.

        Returns:
            Tensor of shape (len(rows), 1, part_size, part_size).
        """
        return torch.stack([load_gray(self.root / self._part_paths[r]) for r in rows])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return one item, shaped for the configured mode.

        Args:
            index: Item index.

        Returns:
            In diffusion mode: ``image`` (1, S, S), ``parts`` (N, 1, P, P),
            ``char_idx`` and ``font_id``. In contrastive mode: ``anchor`` and
            ``positive``, both (N, 1, P, P), and ``font_id``.
        """
        if self.mode == "diffusion":
            return self._getitem_diffusion(index)
        return self._getitem_contrastive(index)

    def _getitem_diffusion(self, index: int) -> dict[str, torch.Tensor]:
        """Build a target glyph plus a conditioning part set from its font.

        Args:
            index: Glyph index.

        Returns:
            Item dict for the diffusion stage.
        """
        font_id, char_idx, path = self._glyphs[index]
        image = load_gray(self.root / path, self.image_size)
        exclude = char_idx if self.exclude_source_char else None
        rows = self._sample_parts(font_id, self.num_parts, exclude)
        return {
            "image": image,
            "parts": self._load_parts(rows),
            "char_idx": torch.tensor(char_idx, dtype=torch.long),
            "font_id": torch.tensor(font_id, dtype=torch.long),
        }

    def _getitem_contrastive(self, index: int) -> dict[str, torch.Tensor]:
        """Build two part sets from the same font, forming a positive pair.

        Args:
            index: Font index.

        Returns:
            Item dict for the contrastive stage.
        """
        font_id = self.font_ids[index]
        # Drawn as one sample of 2N so the two halves are disjoint whenever the font
        # has enough parts; otherwise the anchor and positive may overlap.
        rows = self._sample_parts(font_id, self.num_parts * 2, None)
        return {
            "anchor": self._load_parts(rows[: self.num_parts]),
            "positive": self._load_parts(rows[self.num_parts :]),
            "font_id": torch.tensor(font_id, dtype=torch.long),
        }


def build_dataset_from_config(
    data_config: DataConfig,
    split: Split,
    mode: Mode,
    num_parts: int,
    part_size: int,
    image_size: int | None = None,
    exclude_source_char: bool = False,
) -> FontPartDataset:
    """Construct a dataset from a DataConfig.

    Args:
        data_config: Dataset root and glyph settings.
        split: Split to load.
        mode: "diffusion" or "contrastive".
        num_parts: Number of parts returned per set.
        part_size: Part size to load.
        image_size: Side length glyphs are resized to.
        exclude_source_char: Whether to drop parts from the target's own character.

    Returns:
        The configured dataset.
    """
    return FontPartDataset(
        root=data_config.root,
        split=split,
        mode=mode,
        num_parts=num_parts,
        part_size=part_size,
        characters=data_config.glyph.characters,
        image_size=image_size,
        exclude_source_char=exclude_source_char,
    )
