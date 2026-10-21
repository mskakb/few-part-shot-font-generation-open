"""Build the part images and the Parquet indexes that describe the dataset.

Input is the flat directory of glyph PNGs produced by font2dataset, named
``{family}_{variant}_{category}_{char}.png``. Output is, under the dataset root:

* ``fonts.parquet``   -- one row per font, carrying the family and the split
* ``glyphs.parquet``  -- one row per glyph image
* ``parts_{size}/``   -- the extracted part images
* ``parts_{size}.parquet`` -- one row per part, with its keypoint and descriptor

Freezing the keypoint coordinates and SIFT descriptors into Parquet is deliberate:
SIFT results depend on the OpenCV version, so recording them makes part selection
reproducible on a machine that resolves a different OpenCV. The descriptors are also
what the local L1 metric needs at evaluation time.
"""

import concurrent.futures
import math
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image
from tqdm import tqdm

from fps.config import DataConfig, PartsConfig
from fps.data.kmedoids import assign_clusters, kmedoids
from fps.data.patch import SIFTKeypoint, crop_patch, get_keypoints

FONTS_PARQUET = "fonts.parquet"
GLYPHS_PARQUET = "glyphs.parquet"

# Glyphs are white-on-black-free bitmaps with a white background, so padding a crop
# that runs past the image border with white keeps it consistent with the glyph.
_BACKGROUND = 255


def parts_dirname(part_size: int) -> str:
    """Name of the directory holding part images of a given size.

    Args:
        part_size: Side length of the parts in pixels.

    Returns:
        Directory name relative to the dataset root.
    """
    return f"parts_{part_size}"


def parts_parquet_name(part_size: int) -> str:
    """Name of the Parquet index for part images of a given size.

    Args:
        part_size: Side length of the parts in pixels.

    Returns:
        File name relative to the dataset root.
    """
    return f"parts_{part_size}.parquet"


@dataclass(frozen=True)
class GlyphRecord:
    """One rendered character image.

    Attributes:
        family: Typeface family, e.g. "Zen Old Mincho".
        variant: Weight or style token, e.g. "500".
        category: Google Fonts category, e.g. "serif".
        char: The character this image renders.
        path: Path to the PNG, relative to the dataset root.
    """

    family: str
    variant: str
    category: str
    char: str
    path: str

    @property
    def font_key(self) -> tuple[str, str, str]:
        """Identity of the font this glyph belongs to."""
        return (self.family, self.variant, self.category)


def parse_glyph_filename(name: str) -> tuple[str, str, str, str]:
    """Split a glyph file name into its four fields.

    Splitting is done from the right so that a family name containing underscores
    still parses. The original experiment code split from the left, which silently
    shifted every field for such families.

    Args:
        name: File name or stem, e.g. "Zen Old Mincho_500_serif_A.png".

    Returns:
        Tuple of family, variant, category and character.

    Raises:
        ValueError: If the name does not have the four expected fields.
    """
    stem = Path(name).stem
    fields = stem.rsplit("_", 3)
    if len(fields) != 4:
        raise ValueError(
            f"glyph file name {name!r} must look like "
            "'{family}_{variant}_{category}_{char}.png'"
        )
    family, variant, category, char = fields
    if not family or not char:
        raise ValueError(f"glyph file name {name!r} has an empty field")
    return family, variant, category, char


def discover_glyphs(glyph_dir: Path, root: Path, characters: str) -> list[GlyphRecord]:
    """Scan a directory of glyph PNGs into records.

    Args:
        glyph_dir: Directory holding the glyph images.
        root: Dataset root that stored paths are made relative to.
        characters: Character classes to keep; others are ignored.

    Returns:
        Glyph records sorted by path.

    Raises:
        FileNotFoundError: If the directory does not exist or holds no PNGs.
    """
    if not glyph_dir.is_dir():
        raise FileNotFoundError(f"glyph directory {glyph_dir} does not exist")

    allowed = set(characters)
    records = []
    for path in sorted(glyph_dir.glob("*.png")):
        family, variant, category, char = parse_glyph_filename(path.name)
        if char not in allowed:
            continue
        records.append(
            GlyphRecord(
                family=family,
                variant=variant,
                category=category,
                char=char,
                path=str(path.relative_to(root)),
            )
        )

    if not records:
        raise FileNotFoundError(f"no matching glyph PNGs found in {glyph_dir}")
    return records


def assign_splits(
    families: Sequence[str], seed: int, train_ratio: float, test_ratio: float
) -> dict[str, str]:
    """Assign each font family to train, valid or test.

    train and test take ``floor(n * ratio)`` families and valid takes the remainder,
    so the counts always sum to the number of families.

    Args:
        families: Unique family names.
        seed: Seed for the shuffle.
        train_ratio: Fraction of families assigned to train.
        test_ratio: Fraction of families assigned to test.

    Returns:
        Mapping from family name to split name.

    Raises:
        ValueError: If the ratios leave a split empty.
    """
    shuffled = sorted(families)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    n_train = math.floor(total * train_ratio)
    n_test = math.floor(total * test_ratio)
    n_valid = total - n_train - n_test
    if min(n_train, n_valid, n_test) <= 0:
        raise ValueError(
            f"splitting {total} families with train_ratio={train_ratio} and "
            f"test_ratio={test_ratio} leaves an empty split "
            f"({n_train}/{n_valid}/{n_test})"
        )

    assignment = {}
    for family in shuffled[:n_train]:
        assignment[family] = "train"
    for family in shuffled[n_train : n_train + n_valid]:
        assignment[family] = "valid"
    for family in shuffled[n_train + n_valid :]:
        assignment[family] = "test"
    return assignment


def build_font_table(
    glyphs: Sequence[GlyphRecord], split_of: dict[str, str]
) -> pl.DataFrame:
    """Build the per-font index.

    Args:
        glyphs: Glyph records.
        split_of: Mapping from family name to split name.

    Returns:
        DataFrame with columns font_id, family, variant, category, split.
    """
    keys = sorted({g.font_key for g in glyphs})
    return pl.DataFrame(
        {
            "font_id": pl.Series([i for i, _ in enumerate(keys)], dtype=pl.Int32),
            "family": [k[0] for k in keys],
            "variant": [k[1] for k in keys],
            "category": [k[2] for k in keys],
            "split": [split_of[k[0]] for k in keys],
        }
    )


def build_glyph_table(
    glyphs: Sequence[GlyphRecord],
    font_ids: dict[tuple[str, str, str], int],
    characters: str,
) -> pl.DataFrame:
    """Build the per-glyph index.

    Args:
        glyphs: Glyph records.
        font_ids: Mapping from font key to font_id.
        characters: Character classes in label order.

    Returns:
        DataFrame with columns font_id, char, char_idx, path.
    """
    char_idx = {c: i for i, c in enumerate(characters)}
    return pl.DataFrame(
        {
            "font_id": pl.Series(
                [font_ids[g.font_key] for g in glyphs], dtype=pl.Int32
            ),
            "char": [g.char for g in glyphs],
            "char_idx": pl.Series([char_idx[g.char] for g in glyphs], dtype=pl.Int8),
            "path": [g.path for g in glyphs],
        }
    )


def is_blank(patch: Image.Image, min_std: float, epsilon: float = 1e-6) -> bool:
    """Report whether a patch is flat enough to count as background.

    The paper excludes purely blank regions from valid design components. Contrast is
    measured after min-max normalisation so the test does not depend on whether the
    glyph is dark on light or the reverse.

    Args:
        patch: Cropped part image.
        min_std: Parts at or below this normalised standard deviation are blank.
        epsilon: Guard against dividing by zero on a constant patch.

    Returns:
        True if the patch should be discarded.
    """
    values = np.asarray(patch, dtype=np.float64)
    spread = values.max() - values.min()
    normalised = (values - values.min()) / (spread + epsilon)
    return bool(normalised.std() <= min_std)


@dataclass(frozen=True)
class PartCandidate:
    """A keypoint that survived blank filtering, with its cropped patch.

    Attributes:
        char: Character the keypoint was detected on.
        char_idx: Label index of that character.
        keypoint: Detected keypoint with its descriptor.
        image: Cropped part image.
    """

    char: str
    char_idx: int
    keypoint: SIFTKeypoint
    image: Image.Image


def collect_candidates(
    glyph_paths: Sequence[tuple[str, int, Path]], config: PartsConfig
) -> list[PartCandidate]:
    """Detect keypoints across a font's glyphs and crop the non-blank patches.

    Args:
        glyph_paths: Tuples of character, character index and image path.
        config: Part extraction settings.

    Returns:
        Candidate parts from every glyph of the font.
    """
    candidates = []
    for char, char_idx, path in glyph_paths:
        with Image.open(path) as handle:
            image = handle.convert("L")
        keypoints = get_keypoints(
            image,
            min_distance=config.min_distance,
            n_octave_layers=config.sift.n_octave_layers,
            contrast_threshold=config.sift.contrast_threshold,
            edge_threshold=config.sift.edge_threshold,
            sigma=config.sift.sigma,
        )
        for keypoint in keypoints:
            patch = crop_patch(image, keypoint, config.part_size, _BACKGROUND)
            if is_blank(patch, config.min_std):
                continue
            candidates.append(
                PartCandidate(
                    char=char, char_idx=char_idx, keypoint=keypoint, image=patch
                )
            )
    return candidates


def select_parts(
    candidates: Sequence[PartCandidate], config: PartsConfig
) -> tuple[list[PartCandidate], list[int]]:
    """Pick k representative parts from a font's candidates via K-medoids.

    Args:
        candidates: Candidate parts from every glyph of one font.
        config: Part extraction settings.

    Returns:
        Tuple of the selected candidates and their cluster ids.

    Raises:
        ValueError: If there are fewer candidates than k.
    """
    if len(candidates) < config.k:
        raise ValueError(f"only {len(candidates)} usable keypoints for k={config.k}")

    descriptors = np.stack([c.keypoint.descriptor for c in candidates])
    rng = np.random.default_rng(config.kmedoids.seed)
    medoids = kmedoids(
        descriptors,
        config.k,
        metric=config.kmedoids.metric,
        max_iter=config.kmedoids.max_iter,
        rng=rng,
    )
    labels = assign_clusters(descriptors, medoids, metric=config.kmedoids.metric)
    selected = [candidates[i] for i in medoids]
    cluster_ids = [int(labels[i]) for i in medoids]
    return selected, cluster_ids


@dataclass(frozen=True)
class FontJob:
    """Everything a worker needs to extract one font's parts.

    Attributes:
        font_id: Identifier of the font.
        stem: Shared file name prefix, "{family}_{variant}_{category}".
        glyphs: Tuples of character, character index and absolute image path.
    """

    font_id: int
    stem: str
    glyphs: list[tuple[str, int, Path]]


def _run_job(
    job: FontJob, config: PartsConfig, out_dir: Path, root: Path
) -> tuple[int, list[dict[str, object]], str | None]:
    """Extract and write one font's parts.

    Args:
        job: Font to process.
        config: Part extraction settings.
        out_dir: Directory the part PNGs are written to.
        root: Dataset root that stored paths are made relative to.

    Returns:
        Tuple of the font id, the part rows, and an error message if the font was
        skipped.
    """
    if config.whole_glyph:
        return job.font_id, _whole_glyph_rows(job, config, root), None

    try:
        candidates = collect_candidates(job.glyphs, config)
        selected, cluster_ids = select_parts(candidates, config)
    except ValueError as exc:
        return job.font_id, [], str(exc)

    rows: list[dict[str, object]] = []
    for part_idx, (candidate, cluster_id) in enumerate(zip(selected, cluster_ids)):
        filename = f"{job.stem}_{candidate.char}_{part_idx}.png"
        destination = out_dir / filename
        candidate.image.save(destination)
        rows.append(
            {
                "font_id": job.font_id,
                "part_idx": part_idx,
                "src_char": candidate.char,
                "src_char_idx": candidate.char_idx,
                "x": candidate.keypoint.x,
                "y": candidate.keypoint.y,
                "descriptor": candidate.keypoint.descriptor.astype(np.uint8).tolist(),
                "cluster_id": cluster_id,
                "path": str(destination.relative_to(root)),
            }
        )
    return job.font_id, rows, None


def _whole_glyph_rows(
    job: FontJob, config: PartsConfig, root: Path
) -> list[dict[str, object]]:
    """Register each of a font's glyphs, unchanged, as one of its parts.

    The rows point at the glyph images themselves, so nothing is copied. There is no
    keypoint: the centre is recorded as the position, and the descriptor is zero.

    Args:
        job: Font to process.
        config: Part settings; only ``part_size`` is read.
        root: Dataset root that stored paths are made relative to.

    Returns:
        One part row per glyph.
    """
    centre = config.part_size // 2
    return [
        {
            "font_id": job.font_id,
            "part_idx": part_idx,
            "src_char": char,
            "src_char_idx": char_idx,
            "x": centre,
            "y": centre,
            "descriptor": [0] * 128,
            "cluster_id": -1,
            "path": str(path.relative_to(root)),
        }
        for part_idx, (char, char_idx, path) in enumerate(job.glyphs)
    ]


def _iter_jobs(
    glyphs: Sequence[GlyphRecord],
    font_ids: dict[tuple[str, str, str], int],
    characters: str,
    root: Path,
) -> Iterator[FontJob]:
    """Group glyph records into one job per font.

    Args:
        glyphs: Glyph records.
        font_ids: Mapping from font key to font_id.
        characters: Character classes in label order.
        root: Dataset root that relative paths are resolved against.

    Yields:
        One job per font, in font_id order.
    """
    char_idx = {c: i for i, c in enumerate(characters)}
    grouped: dict[tuple[str, str, str], list[tuple[str, int, Path]]] = {}
    for glyph in glyphs:
        grouped.setdefault(glyph.font_key, []).append(
            (glyph.char, char_idx[glyph.char], root / glyph.path)
        )

    for key in sorted(grouped, key=lambda k: font_ids[k]):
        yield FontJob(
            font_id=font_ids[key],
            stem="_".join(key),
            glyphs=sorted(grouped[key]),
        )


def parts_schema() -> dict[str, pl.DataType]:
    """Column types of the parts table.

    Returns:
        Mapping from column name to polars dtype.
    """
    return {
        "font_id": pl.Int32(),
        "part_idx": pl.Int16(),
        "src_char": pl.String(),
        "src_char_idx": pl.Int8(),
        "x": pl.Int16(),
        "y": pl.Int16(),
        "descriptor": pl.Array(pl.UInt8, 128),
        "cluster_id": pl.Int16(),
        "path": pl.String(),
    }


def build_dataset(
    data_config: DataConfig,
    parts_config: PartsConfig,
    glyph_dir: Path | None = None,
    workers: int = 1,
    show_progress: bool = False,
) -> dict[str, int]:
    """Build the Parquet indexes and the part images for one part size.

    The font and glyph indexes do not depend on the part size, so they are rewritten
    on every run; running this once per part size therefore stays consistent.

    Args:
        data_config: Dataset root, glyph settings and split settings.
        parts_config: Part extraction settings.
        glyph_dir: Directory of glyph PNGs. Defaults to ``{root}/glyphs``.
        workers: Number of worker processes for part extraction.
        show_progress: Whether to draw a progress bar over the fonts.

    Returns:
        Counts of fonts, glyphs, parts and skipped fonts.

    Raises:
        ValueError: If whole-glyph parts are asked for at a size other than the
            render size.
    """
    root = Path(data_config.root)
    glyph_dir = glyph_dir if glyph_dir is not None else root / "glyphs"
    characters = data_config.glyph.characters
    render_size = data_config.glyph.render_size
    if parts_config.whole_glyph and parts_config.part_size != render_size:
        raise ValueError(
            f"whole_glyph parts are the glyph images, so part_size must equal "
            f"render_size ({render_size}), got {parts_config.part_size}"
        )

    glyphs = discover_glyphs(glyph_dir, root, characters)
    split_of = assign_splits(
        sorted({g.family for g in glyphs}),
        seed=data_config.split.seed,
        train_ratio=data_config.split.train_ratio,
        test_ratio=data_config.split.test_ratio,
    )

    fonts = build_font_table(glyphs, split_of)
    font_ids = {
        (family, variant, category): int(font_id)
        for font_id, family, variant, category in fonts.select(
            "font_id", "family", "variant", "category"
        ).iter_rows()
    }
    root.mkdir(parents=True, exist_ok=True)
    fonts.write_parquet(root / FONTS_PARQUET)
    build_glyph_table(glyphs, font_ids, characters).write_parquet(root / GLYPHS_PARQUET)

    out_dir = root / parts_dirname(parts_config.part_size)
    if not parts_config.whole_glyph:
        out_dir.mkdir(parents=True, exist_ok=True)

    jobs = list(_iter_jobs(glyphs, font_ids, characters, root))

    rows: list[dict[str, object]] = []
    skipped = []
    with tqdm(total=len(jobs), desc="fonts", disable=not show_progress) as bar:
        if workers > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(_run_job, job, parts_config, out_dir, root)
                    for job in jobs
                ]
                for future in concurrent.futures.as_completed(futures):
                    _, job_rows, error = future.result()
                    rows.extend(job_rows)
                    if error is not None:
                        skipped.append(error)
                    bar.update(1)
        else:
            for job in jobs:
                _, job_rows, error = _run_job(job, parts_config, out_dir, root)
                rows.extend(job_rows)
                if error is not None:
                    skipped.append(error)
                bar.update(1)

    parts = pl.DataFrame(rows, schema=parts_schema()).sort("font_id", "part_idx")
    parts.write_parquet(root / parts_parquet_name(parts_config.part_size))

    return {
        "fonts": fonts.height,
        "glyphs": len(glyphs),
        "parts": parts.height,
        "skipped_fonts": len(skipped),
    }
