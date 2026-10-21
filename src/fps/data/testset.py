"""Frozen evaluation sets: which parts condition which target glyph.

Every reported number depends on the part set each target glyph was given. If that
set were drawn afresh at evaluation time, two runs of the same checkpoint would not
be comparable, and neither would two methods. So the choice is made once from a
dedicated seeded generator, written to Parquet, and reused.

One file per (part size, number of parts) pair, mirroring the grid the paper reports:
part sizes 32 and 64 crossed with K in {1, 13, 26}.

The generator here is a local ``random.Random`` rather than the global RNG, so the
composition of an evaluation set never depends on how much randomness the rest of the
program happened to consume first.
"""

import random
from pathlib import Path

import polars as pl
import torch
from torch.utils.data import Dataset

from fps.data.build import FONTS_PARQUET, GLYPHS_PARQUET, parts_parquet_name
from fps.data.dataset import Split, load_gray


def testset_name(
    part_size: int,
    num_parts: int,
    split: Split = "test",
    exclude_source_char: bool = False,
) -> str:
    """File name of the frozen evaluation set for one grid cell.

    Every argument that changes the contents appears in the name. Leaving any of
    them out would let a cached file from one setting be served for another, which
    fails silently: the evaluation simply runs against the wrong targets.

    Args:
        part_size: Side length of the parts in pixels.
        num_parts: Number of parts conditioning each target.
        split: Split the evaluation set covers.
        exclude_source_char: Whether parts from the target's own character are
            excluded.

    Returns:
        File name relative to the dataset root.
    """
    suffix = "_noself" if exclude_source_char else ""
    return f"testset_{split}_{part_size}_{num_parts}{suffix}.parquet"


def build_testset(
    root: str | Path,
    part_size: int,
    num_parts: int,
    split: Split = "test",
    seed: int = 42,
    exclude_source_char: bool = False,
) -> pl.DataFrame:
    """Choose, once, which parts condition each target glyph.

    Args:
        root: Dataset root holding the Parquet indexes.
        part_size: Part size to draw from.
        num_parts: Number of parts per target.
        split: Split to build the evaluation set over.
        seed: Seed of the local generator that picks the parts.
        exclude_source_char: Whether to drop parts cropped from the target's own
            character. Needed for the one-shot ablation, where a part is a whole
            glyph and including the target would leak it.

    Returns:
        DataFrame with columns font_id, char, char_idx, part_idx.

    Raises:
        FileNotFoundError: If the Parquet indexes are missing.
        ValueError: If num_parts is not positive or the split has no parts.
    """
    if num_parts < 1:
        raise ValueError(f"num_parts must be at least 1, got {num_parts}")

    root = Path(root)
    paths = {
        "fonts": root / FONTS_PARQUET,
        "glyphs": root / GLYPHS_PARQUET,
        "parts": root / parts_parquet_name(part_size),
    }
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"missing Parquet index(es): {', '.join(missing)}. "
            "Run scripts/build_parts.py first."
        )

    fonts = pl.read_parquet(paths["fonts"]).filter(pl.col("split") == split)
    ids = fonts["font_id"].implode()
    glyphs = pl.read_parquet(paths["glyphs"]).filter(pl.col("font_id").is_in(ids))
    parts = pl.read_parquet(paths["parts"]).filter(pl.col("font_id").is_in(ids))
    if parts.height == 0:
        raise ValueError(f"split {split!r} has no parts of size {part_size}")

    # part_idx is the identifier stored in the parts table, not a row number, so the
    # evaluation set stays valid regardless of how the table is later filtered.
    available: dict[int, list[tuple[int, int]]] = {}
    for font_id, part_idx, src_char_idx in parts.select(
        "font_id", "part_idx", "src_char_idx"
    ).iter_rows():
        available.setdefault(font_id, []).append((part_idx, src_char_idx))

    rng = random.Random(seed)
    rows = []
    # Sorting makes the draw order independent of Parquet row order.
    for font_id, char, char_idx in sorted(
        glyphs.select("font_id", "char", "char_idx").iter_rows()
    ):
        candidates = available.get(font_id)
        if not candidates:
            continue
        pool = candidates
        if exclude_source_char:
            filtered = [c for c in pool if c[1] != char_idx]
            pool = filtered or pool
        indices = [p for p, _ in pool]
        chosen = (
            rng.choices(indices, k=num_parts)
            if len(indices) < num_parts
            else rng.sample(indices, k=num_parts)
        )
        rows.append(
            {
                "font_id": font_id,
                "char": char,
                "char_idx": char_idx,
                "part_idx": sorted(chosen),
            }
        )

    return pl.DataFrame(
        rows,
        schema={
            "font_id": pl.Int32(),
            "char": pl.String(),
            "char_idx": pl.Int8(),
            "part_idx": pl.List(pl.Int16()),
        },
    )


def load_or_build_testset(
    root: str | Path,
    part_size: int,
    num_parts: int,
    split: Split = "test",
    seed: int = 42,
    exclude_source_char: bool = False,
) -> pl.DataFrame:
    """Read the frozen evaluation set, building and saving it on first use.

    Args:
        root: Dataset root holding the Parquet indexes.
        part_size: Part size to draw from.
        num_parts: Number of parts per target.
        split: Split to build the evaluation set over.
        seed: Seed of the local generator that picks the parts.
        exclude_source_char: Whether to drop parts from the target's own character.

    Returns:
        The evaluation set.
    """
    path = Path(root) / testset_name(part_size, num_parts, split, exclude_source_char)
    if path.exists():
        return pl.read_parquet(path)

    testset = build_testset(
        root, part_size, num_parts, split, seed, exclude_source_char
    )
    testset.write_parquet(path)
    return testset


class TestsetDataset(Dataset[dict[str, torch.Tensor]]):
    """Target glyphs paired with their frozen part sets.

    Unlike ``FontPartDataset`` this draws nothing: the part set of each item is
    whatever the evaluation set recorded.

    Attributes:
        testset: The evaluation set backing this dataset.
    """

    def __init__(
        self,
        root: str | Path,
        part_size: int,
        num_parts: int,
        split: Split = "test",
        seed: int = 42,
        image_size: int | None = None,
        exclude_source_char: bool = False,
    ) -> None:
        """Load the evaluation set and resolve every image path.

        Args:
            root: Dataset root holding the Parquet indexes.
            part_size: Part size to load.
            num_parts: Number of parts per target.
            split: Split the evaluation set covers.
            seed: Seed used when the evaluation set has to be built.
            image_size: Side length target glyphs are resized to.
            exclude_source_char: Whether to drop parts from the target's own
                character when building the evaluation set.
        """
        self.root = Path(root)
        self.image_size = image_size
        self.testset = load_or_build_testset(
            root, part_size, num_parts, split, seed, exclude_source_char
        )

        glyphs = pl.read_parquet(self.root / GLYPHS_PARQUET)
        self._glyph_path = {
            (font_id, char_idx): path
            for font_id, char_idx, path in glyphs.select(
                "font_id", "char_idx", "path"
            ).iter_rows()
        }
        parts = pl.read_parquet(self.root / parts_parquet_name(part_size))
        self._part_path = {
            (font_id, part_idx): path
            for font_id, part_idx, path in parts.select(
                "font_id", "part_idx", "path"
            ).iter_rows()
        }
        self._rows = list(
            self.testset.select("font_id", "char_idx", "part_idx").iter_rows()
        )

    def __len__(self) -> int:
        """Number of target glyphs in the evaluation set."""
        return len(self._rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return one target glyph and its frozen part set.

        Args:
            index: Item index.

        Returns:
            Dict with ``image`` (1, S, S), ``parts`` (N, 1, P, P), ``char_idx`` and
            ``font_id``.
        """
        font_id, char_idx, part_indices = self._rows[index]
        image = load_gray(
            self.root / self._glyph_path[(font_id, char_idx)], self.image_size
        )
        parts = torch.stack(
            [
                load_gray(self.root / self._part_path[(font_id, int(p))])
                for p in part_indices
            ]
        )
        return {
            "image": image,
            "parts": parts,
            "char_idx": torch.tensor(char_idx, dtype=torch.long),
            "font_id": torch.tensor(font_id, dtype=torch.long),
        }
