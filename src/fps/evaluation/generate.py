"""Load a trained checkpoint and generate glyph images from part sets.

Shared by the qualitative figures and the quantitative evaluation, which differ only
in how they choose the parts: the figures fix one part set per alphabet, while the
evaluation follows the frozen test set and gives each target glyph its own.
"""

import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import polars as pl
import torch
from PIL import Image

from fps.config import DataConfig, DiffusionConfig, EncoderConfig, to_dict
from fps.data.build import parts_parquet_name
from fps.data.dataset import load_gray
from fps.models.diffusion.blocks import UNet
from fps.models.diffusion.diffusion import DiffusionModel, DiffusionModelConfig
from fps.models.diffusion.sampler import Sampler, to_image_range
from fps.models.encoder import Encoder


@dataclass(frozen=True)
class Generator:
    """A trained model pair, ready to turn part sets into glyph images.

    Attributes:
        model: The diffusion model.
        encoder: The style encoder.
        sampler: The reverse-process sampler.
        device: Device everything lives on.
    """

    model: DiffusionModel
    encoder: Encoder
    sampler: Sampler
    device: torch.device

    @torch.no_grad()
    def generate(
        self, parts: torch.Tensor, char_indices: torch.Tensor, num_steps: int
    ) -> torch.Tensor:
        """Generate one image per character from a single part set.

        Args:
            parts: Part set of shape (N, 1, P, P), in [0, 1].
            char_indices: Character label indices of shape (C,).
            num_steps: Reverse-process steps.

        Returns:
            Images of shape (C, 1, S, S) in [0, 1].
        """
        style = self.encoder(parts.unsqueeze(0).to(self.device))  # (1, D)
        char_indices = char_indices.to(self.device)
        cond = [char_indices, style.expand(len(char_indices), -1)]
        samples = self.sampler.sample(cond, len(char_indices), self.device, num_steps)
        return to_image_range(samples)

    @torch.no_grad()
    def generate_batch(
        self, parts: torch.Tensor, char_indices: torch.Tensor, num_steps: int
    ) -> torch.Tensor:
        """Generate one image per item, each from its own part set.

        This is the evaluation counterpart of ``generate``: there every character
        shares one part set, whereas the frozen test set gives each target glyph its
        own.

        Args:
            parts: Part sets of shape (B, N, 1, P, P), in [0, 1].
            char_indices: Character label indices of shape (B,).
            num_steps: Reverse-process steps.

        Returns:
            Images of shape (B, 1, S, S) in [0, 1].
        """
        style = self.encoder(parts.to(self.device))  # (B, D)
        char_indices = char_indices.to(self.device)
        samples = self.sampler.sample(
            [char_indices, style], len(char_indices), self.device, num_steps
        )
        return to_image_range(samples)


def build_generator(
    checkpoint: str | Path,
    data_cfg: DataConfig,
    enc_cfg: EncoderConfig,
    diff_cfg: DiffusionConfig,
    device: torch.device,
    eta: float = 1.0,
    seed: int | None = 42,
) -> Generator:
    """Rebuild the models from config and load trained weights into them.

    The checkpoint stores only weights, so the configs passed here must be the ones
    training used; a mismatch surfaces as a state_dict error rather than silently
    producing a differently shaped model.

    Args:
        checkpoint: Stage 2 checkpoint written by the diffusion trainer.
        data_cfg: Dataset settings, supplying the character count.
        enc_cfg: Encoder architecture.
        diff_cfg: Diffusion model settings.
        device: Device to place the models on.
        eta: Stochastic-term scale for sampling.
        seed: Noise seed; fixed by default so figures are reproducible.

    Returns:
        A ready generator in eval mode.
    """
    encoder = Encoder(**asdict(enc_cfg.model))
    unet = UNet(
        in_dim=1,
        embed_dim=diff_cfg.unet.embed_dim,
        dim_scales=diff_cfg.unet.dim_scales,
        num_characters=data_cfg.glyph.num_characters,
        characters_embed_dim=diff_cfg.unet.characters_embed_dim,
        part_dim=diff_cfg.unet.part_dim,
        dropout_prob=diff_cfg.unet.dropout,
    )
    model = DiffusionModel(
        input_shape=(1, diff_cfg.image_size, diff_cfg.image_size),
        nn_module=unet,
        config=DiffusionModelConfig(**to_dict(diff_cfg.diffusion)),
    )

    item = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(item["model"])
    encoder.load_state_dict(item["encoder"])

    model.to(device).eval()
    encoder.to(device).eval()
    return Generator(
        model=model,
        encoder=encoder,
        sampler=Sampler(model, eta=eta, seed=seed),
        device=device,
    )


@dataclass(frozen=True)
class FontParts:
    """The parts available for one font, with its identity.

    Attributes:
        font_id: Identifier of the font.
        name: Human-readable "family_variant_category".
        part_idx: Part identifiers, ordered.
        paths: Part image paths, aligned with part_idx.
    """

    font_id: int
    name: str
    part_idx: list[int]
    paths: list[str]

    def subset(self, k: int, seed: int) -> list[int]:
        """Choose k parts deterministically.

        Args:
            k: Number of parts to take.
            seed: Seed of a local generator, so the choice does not depend on how
                much randomness the rest of the program has consumed.

        Returns:
            Positions into ``part_idx``, sorted.
        """
        positions = list(range(len(self.part_idx)))
        rng = random.Random(seed)
        if k >= len(positions):
            return positions
        return sorted(rng.sample(positions, k))


def load_font_parts(
    root: str | Path, part_size: int, split: str | None = None
) -> list[FontParts]:
    """Collect every font's parts from the Parquet indexes.

    Args:
        root: Dataset root.
        part_size: Part size to load.
        split: Restrict to this split, or None for all fonts.

    Returns:
        One entry per font, ordered by font_id.
    """
    root = Path(root)
    fonts = pl.read_parquet(root / "fonts.parquet")
    if split is not None:
        fonts = fonts.filter(pl.col("split") == split)
    names = {
        font_id: f"{family}_{variant}_{category}"
        for font_id, family, variant, category in fonts.select(
            "font_id", "family", "variant", "category"
        ).iter_rows()
    }

    parts = pl.read_parquet(root / parts_parquet_name(part_size)).filter(
        pl.col("font_id").is_in(fonts["font_id"].implode())
    )
    grouped: dict[int, list[tuple[int, str]]] = {}
    for font_id, part_idx, path in parts.select(
        "font_id", "part_idx", "path"
    ).iter_rows():
        grouped.setdefault(font_id, []).append((part_idx, path))

    result = []
    for font_id in sorted(grouped):
        rows = sorted(grouped[font_id])
        result.append(
            FontParts(
                font_id=font_id,
                name=names[font_id],
                part_idx=[i for i, _ in rows],
                paths=[p for _, p in rows],
            )
        )
    return result


def load_target_alphabet(
    root: str | Path, font_id: int, characters: str, image_size: int
) -> torch.Tensor:
    """Load a font's glyphs in label order.

    Args:
        root: Dataset root.
        font_id: Font to load.
        characters: Character classes in label order.
        image_size: Side length the glyphs are resized to.

    Returns:
        Tensor of shape (len(characters), 1, image_size, image_size) in [0, 1].

    Raises:
        ValueError: If the font is missing one of the characters.
    """
    root = Path(root)
    glyphs = pl.read_parquet(root / "glyphs.parquet").filter(
        pl.col("font_id") == font_id
    )
    by_char = dict(glyphs.select("char", "path").iter_rows())
    missing = [c for c in characters if c not in by_char]
    if missing:
        raise ValueError(f"font {font_id} is missing glyphs for {''.join(missing)}")
    return torch.stack([load_gray(root / by_char[c], image_size) for c in characters])


def save_grid(
    rows: Sequence[Sequence[torch.Tensor]], path: str | Path, pad: int = 2
) -> None:
    """Write a contact sheet of image rows.

    Rows may differ in length and in image size, which is what lets a row of small
    parts sit above a row of full glyphs.

    Args:
        rows: Rows of single-channel images in [0, 1], each (1, H, W).
        path: Destination PNG.
        pad: Pixels of white padding between cells.
    """
    if not rows:
        return
    heights = [max((im.shape[-2] for im in row), default=0) for row in rows]
    widths = [sum(im.shape[-1] + pad for im in row) - pad if row else 0 for row in rows]
    canvas = Image.new(
        "L", (max(widths) + 2 * pad, sum(heights) + pad * (len(rows) + 1)), color=255
    )

    y = pad
    for row, height in zip(rows, heights):
        x = pad
        for image in row:
            array = (image[0].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
            canvas.paste(
                Image.fromarray(array), (x, y + (height - array.shape[0]) // 2)
            )
            x += array.shape[1] + pad
        y += height + pad
    canvas.save(path)


def save_images(images: torch.Tensor, names: Sequence[str], directory: Path) -> None:
    """Write one PNG per image.

    Args:
        images: Images of shape (N, 1, H, W) in [0, 1].
        names: File stems, aligned with images.
        directory: Destination directory, created if absent.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for image, name in zip(images, names):
        array = (image[0].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        Image.fromarray(array).save(directory / f"{name}.png")
