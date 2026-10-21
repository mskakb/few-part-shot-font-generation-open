"""Build the glyph images of the paper's dataset from a google/fonts checkout.

The paper (Section 4.1) uses the 26 uppercase letters of Google Fonts, 1,804 families
and 6,796 fonts, each character rendered as a 128x128 bitmap. Its font count is that
of the static fonts Google Fonts serves: one font per family, weight and style. The
repository now ships most families as variable fonts, so a variable file is expanded
into one font per standard weight (100, 200, ..., 900) inside its ``wght`` range;
every other axis stays at its default.

Families are kept only if

* their ``METADATA.pb`` licence is one that permits this use (OFL or Apache 2.0 by
  default; UFL and CC-BY-SA are left out), and
* they declare the ``latin`` subset, without which A-Z may be missing.

A font is then dropped if any character is absent from its cmap, renders blank, or
renders identical to another character (placeholder fonts such as Redacted draw every
letter as the same block).

Glyphs are rendered the way font2dataset renders them (font size 96, padding 8,
centred on the ink bounding box, scaled down to fit when too large) and written as
``{family}_{variant}_{category}_{char}.png``, the naming ``fps.data.build`` reads.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

ALLOWED_LICENSES = ("OFL", "APACHE2")
LICENSE_DIRS = {"OFL": "ofl", "APACHE2": "apache", "UFL": "ufl", "CC-BY-SA": "cc-by-sa"}
STANDARD_WEIGHTS = tuple(range(100, 1000, 100))

_FONT_BLOCK = re.compile(r"^fonts \{(.*?)^\}", re.M | re.S)
_AXIS_BLOCK = re.compile(
    r'axes \{\s*tag: "(\w+)"\s*min_value: ([\d.]+)\s*max_value: ([\d.]+)'
)


@dataclass(frozen=True)
class RenderSettings:
    """How glyphs are drawn, matching font2dataset's settings for this dataset.

    Attributes:
        image_size: Side length of the square output image.
        font_size: Point size the font is loaded at.
        padding: Minimum blank margin around the glyph.
    """

    image_size: int = 128
    font_size: int = 96
    padding: int = 8


@dataclass(frozen=True)
class FontSource:
    """One font to render: a static file, or a variable file at one weight.

    Attributes:
        family: Family name from METADATA.pb, e.g. "Zen Old Mincho".
        category: Google Fonts category, lowercased with hyphens, e.g. "sans-serif".
        license: Licence identifier from METADATA.pb, e.g. "OFL".
        style: "normal" or "italic".
        weight: CSS weight, 100 to 900.
        path: Font file.
        axes: Axis tag to value for a variable font; empty for a static one.
    """

    family: str
    category: str
    license: str
    style: str
    weight: int
    path: Path
    axes: dict[str, float] = field(default_factory=dict)

    @property
    def variant(self) -> str:
        """Weight token used in file names: "400", or "400italic" for italics."""
        return f"{self.weight}italic" if self.style == "italic" else str(self.weight)

    @property
    def key(self) -> tuple[str, str, str]:
        """Identity of the font, the same triple ``fps.data.build`` groups by."""
        return (self.family, self.variant, self.category)


def _field(block: str, name: str) -> str | None:
    """Read one quoted or bare scalar field from a protobuf text block.

    Args:
        block: Protobuf text.
        name: Field name.

    Returns:
        The value without quotes, or None if absent.
    """
    match = re.search(rf'^\s*{name}: "?([^"\n]*)"?$', block, re.M)
    return match.group(1) if match else None


def parse_metadata(path: Path) -> list[FontSource]:
    """Turn one family's METADATA.pb into the fonts it provides.

    Args:
        path: Path to METADATA.pb.

    Returns:
        One FontSource per static font, and one per standard weight of each variable
        font. Empty if the file lists no fonts.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    header = _FONT_BLOCK.sub("", text)
    family = _field(header, "name") or path.parent.name
    category = (_field(header, "category") or "unknown").lower().replace("_", "-")
    license_id = _field(header, "license") or "unknown"
    ranges = {tag: (float(lo), float(hi)) for tag, lo, hi in _AXIS_BLOCK.findall(text)}

    sources = []
    for block in _FONT_BLOCK.findall(text):
        filename = _field(block, "filename")
        if filename is None:
            continue
        style = _field(block, "style") or "normal"
        file = path.parent / filename
        if "[" in filename and "wght" in ranges:
            lo, hi = ranges["wght"]
            for weight in STANDARD_WEIGHTS:
                if lo <= weight <= hi:
                    sources.append(
                        FontSource(
                            family,
                            category,
                            license_id,
                            style,
                            weight,
                            file,
                            {"wght": float(weight)},
                        )
                    )
        else:
            weight = int(_field(block, "weight") or 400)
            sources.append(
                FontSource(family, category, license_id, style, weight, file)
            )
    return sources


def has_subset(path: Path, subset: str) -> bool:
    """Report whether a family declares a character subset.

    Args:
        path: Path to METADATA.pb.
        subset: Subset name, e.g. "latin".

    Returns:
        True if the subset is listed.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    return re.search(rf'^subsets: "{re.escape(subset)}"$', text, re.M) is not None


def scan_repository(
    repo: Path,
    licenses: Sequence[str] = ALLOWED_LICENSES,
    subset: str = "latin",
) -> list[FontSource]:
    """Collect every font of the eligible families in a google/fonts checkout.

    Args:
        repo: Root of the checkout, holding ``ofl/``, ``apache/`` and so on. A path
            to its ``fonts/`` subdirectory layout is also accepted.
        licenses: Licence identifiers to keep.
        subset: Subset a family must declare.

    Returns:
        Font sources sorted by family, variant and category, without duplicate keys.

    Raises:
        FileNotFoundError: If no licence directory exists under ``repo``.
    """
    base = repo / "fonts" if (repo / "fonts" / "ofl").is_dir() else repo
    dirs = [base / LICENSE_DIRS.get(lic, lic.lower()) for lic in licenses]
    if not any(d.is_dir() for d in dirs):
        raise FileNotFoundError(f"no licence directories {dirs} under {repo}")

    seen: dict[tuple[str, str, str], FontSource] = {}
    for directory in dirs:
        for metadata in sorted(directory.glob("*/METADATA.pb")):
            if not has_subset(metadata, subset):
                continue
            for source in parse_metadata(metadata):
                if source.license not in licenses or not source.path.is_file():
                    continue
                seen.setdefault(source.key, source)
    return [seen[k] for k in sorted(seen)]


def load_font(source: FontSource, size: int) -> ImageFont.FreeTypeFont:
    """Open a font at a size, set to its weight if it is variable.

    Args:
        source: Font to open.
        size: Point size.

    Returns:
        A Pillow font ready to draw with.
    """
    font = ImageFont.truetype(str(source.path), size)
    if source.axes:
        with TTFont(str(source.path), lazy=True) as tt:
            order = [(a.axisTag, a.defaultValue) for a in tt["fvar"].axes]
        # FreeType takes the coordinates in fvar order, defaults for unnamed axes.
        values = [source.axes.get(tag, default) for tag, default in order]
        font.set_variation_by_axes(values)
    return font


def missing_characters(source: FontSource, characters: str) -> str:
    """List the characters the font has no glyph for.

    Args:
        source: Font to check.
        characters: Characters required.

    Returns:
        The missing characters, empty if all are present.
    """
    with TTFont(str(source.path), lazy=True) as tt:
        cmap = tt.getBestCmap() or {}
    return "".join(c for c in characters if ord(c) not in cmap)


def _ink_bbox(
    char: str, font: ImageFont.FreeTypeFont
) -> tuple[int, int, int, int] | None:
    """Bounding box of the drawn pixels, relative to the text anchor.

    Args:
        char: Character to measure.
        font: Font to draw with.

    Returns:
        (left, top, right, bottom), or None if nothing is drawn.
    """
    left, top, right, bottom = (
        int(v)
        for v in ImageDraw.Draw(Image.new("L", (1, 1))).textbbox(
            (0, 0), char, font=font
        )
    )
    margin = 16
    canvas = Image.new(
        "L", (max(right - left, 1) + 2 * margin, max(bottom - top, 1) + 2 * margin), 255
    )
    ImageDraw.Draw(canvas).text((margin - left, margin - top), char, font=font, fill=0)
    ink = np.asarray(canvas) < 255
    if not ink.any():
        return None
    rows = np.flatnonzero(ink.any(axis=1))
    cols = np.flatnonzero(ink.any(axis=0))
    return (
        int(cols[0]) - margin + left,
        int(rows[0]) - margin + top,
        int(cols[-1]) + 1 - margin + left,
        int(rows[-1]) + 1 - margin + top,
    )


def render_glyph(
    char: str, font: ImageFont.FreeTypeFont, settings: RenderSettings
) -> Image.Image | None:
    """Draw one character centred on its ink, black on white.

    A glyph larger than the padded area is drawn at its natural size and scaled
    down, keeping its aspect ratio, as font2dataset's ``overflow: scale`` does.

    Args:
        char: Character to draw.
        font: Font to draw with.
        settings: Canvas size, font size and padding.

    Returns:
        A grayscale image, or None if the glyph has no ink.
    """
    bbox = _ink_bbox(char, font)
    if bbox is None:
        return None
    left, top, right, bottom = bbox
    width, height = right - left, bottom - top
    size, pad = settings.image_size, settings.padding
    inner = size - 2 * pad

    if width <= inner and height <= inner:
        image = Image.new("L", (size, size), 255)
        x = pad + (inner - width) // 2 - left
        y = pad + (inner - height) // 2 - top
        ImageDraw.Draw(image).text((x, y), char, font=font, fill=0)
        return image

    tmp = Image.new("L", (width + 2 * pad, height + 2 * pad), 255)
    ImageDraw.Draw(tmp).text((pad - left, pad - top), char, font=font, fill=0)
    scale = min(size / tmp.width, size / tmp.height)
    resized = tmp.resize(
        (int(tmp.width * scale), int(tmp.height * scale)), Image.Resampling.LANCZOS
    )
    image = Image.new("L", (size, size), 255)
    image.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return image


def glyph_filename(source: FontSource, char: str) -> str:
    """File name ``fps.data.build`` parses back into family, variant and category.

    Args:
        source: Font the glyph belongs to.
        char: Character drawn.

    Returns:
        "{family}_{variant}_{category}_{char}.png"
    """
    return f"{source.family}_{source.variant}_{source.category}_{char}.png"


def render_font(
    source: FontSource, characters: str, settings: RenderSettings
) -> tuple[dict[str, Image.Image], str | None]:
    """Render every character of one font, or explain why the font is unusable.

    Args:
        source: Font to render.
        characters: Characters to draw.
        settings: Rendering settings.

    Returns:
        The images by character, and None; or an empty dict and the reason the font
        was rejected.
    """
    try:
        missing = missing_characters(source, characters)
        if missing:
            return {}, f"missing glyphs: {missing}"
        font = load_font(source, settings.font_size)
    except Exception as exc:  # a damaged font file must not stop the whole run
        return {}, f"cannot load: {exc}"

    images: dict[str, Image.Image] = {}
    seen: dict[bytes, str] = {}
    for char in characters:
        try:
            image = render_glyph(char, font, settings)
        except OSError as exc:  # FreeType rejects some hinting programs
            return {}, f"cannot render: {char}: {exc}"
        if image is None:
            return {}, f"blank glyph: {char}"
        digest = image.tobytes()
        if digest in seen:
            return {}, f"identical glyphs: {seen[digest]} and {char}"
        seen[digest] = char
        images[char] = image
    return images, None
