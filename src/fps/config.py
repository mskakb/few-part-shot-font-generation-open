"""YAML-backed configuration for the few-part-shot font generation experiments.

Every hyper-parameter published in the paper lives in a frozen dataclass here, with
the paper's value as the field default. The files under ``config/`` restate those
values explicitly so the YAML doubles as documentation; a config file and the
dataclass defaults are therefore expected to agree exactly.

Scope rule -- keep it: only *experiment* parameters belong in YAML. Runtime knobs
(``device``, ``num_workers``, ``save_dir``, ``seed``, wandb settings) are ordinary
argparse flags on each script. Without this rule the config files accrete
machine-specific state and stop being reproducible descriptions of an experiment.

This module deliberately does not import torch, so ``--help`` stays fast and the
configs can be inspected without a GPU stack.

Two YAML gotchas the loader guards against:

* ``1e-4`` parses as the *string* ``'1e-4'``, not a float -- YAML 1.1 requires a
  decimal point in the mantissa. Always write ``1.0e-4``. A string where a float is
  expected produces an error that says so.
* ``on``/``off``/``yes``/``no`` parse as booleans. The pooling token in
  ``layers_list`` must stay ``M`` (which is safe) for this reason.
"""

import argparse
import copy
import dataclasses
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar, Union, cast, get_args, get_origin, get_type_hints

import yaml

T = TypeVar("T")

_TARGET_TYPES = ("pred_x_0", "pred_eps", "pred_v")
_NOISE_SCHEDULE_TYPES = ("linear", "cosine")
_LOSS_TYPES = ("l1", "l2")
_GAMMA_TYPES = ("ddim", "ddpm")


class ConfigError(ValueError):
    """Raised when a config file or override cannot be turned into a config object."""


def _describe(path: str) -> str:
    """Render a dotted key path for error messages.

    Args:
        path: Dotted key path, empty at the document root.

    Returns:
        The path in backticks, or a marker for the document root.
    """
    return f"`{path}`" if path else "the document root"


def _build_scalar(annotation: Any, value: Any, path: str) -> Any:
    """Validate a scalar value against a primitive annotation.

    Args:
        annotation: One of ``bool``, ``int``, ``float``, ``str`` or ``NoneType``.
        value: Raw value parsed from YAML.
        path: Dotted key path used in error messages.

    Returns:
        The validated value, with ints widened to float where the field is a float.

    Raises:
        ConfigError: If the value does not match the annotation.
    """
    if annotation is type(None):
        if value is None:
            return None
        raise ConfigError(f"{_describe(path)}: expected null, got {value!r}")

    # bool is a subclass of int, so it must be handled before the numeric branches
    # or `batch_size: true` would silently become 1.
    if annotation is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"{_describe(path)}: expected a boolean, got {value!r}")

    if annotation is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{_describe(path)}: expected an integer, got {value!r}")
        return value

    if annotation is float:
        if isinstance(value, str):
            raise ConfigError(
                f"{_describe(path)}: expected a number but got the string {value!r}. "
                "YAML only reads scientific notation as a number when the mantissa "
                "has a decimal point -- write 1.0e-4 rather than 1e-4."
            )
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{_describe(path)}: expected a number, got {value!r}")
        return float(value)

    if annotation is str:
        if isinstance(value, str):
            return value
        raise ConfigError(f"{_describe(path)}: expected a string, got {value!r}")

    raise ConfigError(f"{_describe(path)}: unsupported annotation {annotation!r}")


def _build(annotation: Any, value: Any, path: str) -> Any:
    """Recursively convert a raw YAML value into the shape a field declares.

    Args:
        annotation: Resolved type annotation of the target field.
        value: Raw value parsed from YAML.
        path: Dotted key path used in error messages.

    Returns:
        A value matching the annotation: a dataclass instance, a list, or a scalar.

    Raises:
        ConfigError: If the value cannot satisfy the annotation.
    """
    if dataclasses.is_dataclass(annotation):
        if not isinstance(value, Mapping):
            name = getattr(annotation, "__name__", str(annotation))
            raise ConfigError(
                f"{_describe(path)}: expected a mapping of {name} fields, got {value!r}"
            )
        return _build_dataclass(annotation, value, path)

    origin = get_origin(annotation)

    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{_describe(path)}: expected a list, got {value!r}")
        (item_annotation,) = get_args(annotation)
        return [
            _build(item_annotation, item, f"{path}[{i}]")
            for i, item in enumerate(value)
        ]

    # `X | None` produces types.UnionType; typing.Optional[X] produces typing.Union.
    if origin is types.UnionType or origin is Union:
        reasons = []
        for member in get_args(annotation):
            try:
                return _build(member, value, path)
            except ConfigError as exc:
                reasons.append(str(exc))
        joined = "; ".join(reasons)
        raise ConfigError(
            f"{_describe(path)}: {value!r} matches none of the allowed types ({joined})"
        )

    return _build_scalar(annotation, value, path)


def _build_dataclass(cls: Any, data: Mapping[str, Any], path: str) -> Any:
    """Instantiate a dataclass from a mapping, rejecting unknown keys.

    Args:
        cls: Dataclass type to instantiate.
        data: Mapping of field names to raw values.
        path: Dotted key path of this mapping, empty at the document root.

    Returns:
        An instance of ``cls``.

    Raises:
        ConfigError: On unknown keys, bad value types, or failed ``__post_init__``.
    """
    hints = get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cast(Any, cls))}

    unknown = sorted(set(data) - names)
    if unknown:
        raise ConfigError(
            f"unknown key(s) {', '.join(f'`{_join(path, k)}`' for k in unknown)} in "
            f"{_describe(path)}. Valid keys: {', '.join(sorted(names))}"
        )

    # Absent keys fall back to the dataclass default, which carries the paper value.
    kwargs = {
        name: _build(hints[name], data[name], _join(path, name))
        for name in names
        if name in data
    }
    try:
        return cls(**kwargs)
    except ConfigError:
        raise
    except ValueError as exc:
        raise ConfigError(f"{_describe(path)}: {exc}") from exc


def _join(path: str, key: str) -> str:
    """Append a key to a dotted path.

    Args:
        path: Existing dotted path, possibly empty.
        key: Key to append.

    Returns:
        The combined dotted path.
    """
    return f"{path}.{key}" if path else key


def from_dict(cls: type[T], data: Mapping[str, Any]) -> T:
    """Build a config object from a plain mapping.

    Args:
        cls: Frozen dataclass describing the config schema.
        data: Mapping of field names to raw values, typically parsed from YAML.

    Returns:
        An instance of ``cls``.

    Raises:
        ConfigError: If the mapping does not match the schema.
    """
    return cast(T, _build_dataclass(cls, data, ""))


def to_dict(config: Any) -> dict[str, Any]:
    """Convert a config object back into nested plain dicts.

    Args:
        config: A dataclass instance produced by this module.

    Returns:
        A nested dict mirroring the YAML document.
    """
    return dataclasses.asdict(cast(Any, config))


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file into a dict.

    Args:
        path: Path to a YAML document containing a top-level mapping.

    Returns:
        The parsed mapping; an empty dict for an empty file.

    Raises:
        ConfigError: If the file is missing, malformed, or not a mapping.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config file {path}: {exc}") from exc

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping, got {type(data).__name__}")
    return cast(dict[str, Any], data)


def parse_override(item: str) -> tuple[list[str], Any]:
    """Split a ``KEY=VALUE`` override into a key path and a parsed value.

    The value is parsed with ``yaml.safe_load`` so that overrides and config files
    interpret literals identically.

    Args:
        item: Override string such as ``train.batch_size=32``.

    Returns:
        Tuple of the dotted key split into parts, and the parsed value.

    Raises:
        ConfigError: If the override is not of the form ``KEY=VALUE``.
    """
    key, sep, raw = item.partition("=")
    if not sep or not key:
        raise ConfigError(f"override {item!r} must be of the form KEY=VALUE")

    parts = key.split(".")
    if any(not part for part in parts):
        raise ConfigError(f"override {item!r} has an empty key segment")

    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ConfigError(f"cannot parse override value in {item!r}: {exc}") from exc
    return parts, value


def apply_overrides(data: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply ``KEY=VALUE`` overrides to a parsed config mapping.

    Args:
        data: Mapping parsed from YAML. It is not modified.
        overrides: Override strings such as ``train.batch_size=32``.

    Returns:
        A deep copy of ``data`` with the overrides applied.

    Raises:
        ConfigError: If an override is malformed or traverses a non-mapping key.
    """
    result = copy.deepcopy(data)
    for item in overrides:
        parts, value = parse_override(item)
        cursor = result
        for depth, part in enumerate(parts[:-1]):
            child = cursor.setdefault(part, {})
            if not isinstance(child, dict):
                traversed = ".".join(parts[: depth + 1])
                raise ConfigError(
                    f"override {item!r} cannot descend into `{traversed}`, "
                    f"which is {child!r}"
                )
            cursor = child
        cursor[parts[-1]] = value
    return result


def split_overrides(
    overrides: Sequence[str], names: Sequence[str]
) -> dict[str, list[str]]:
    """Route ``NAME.KEY=VALUE`` overrides to the config file each one targets.

    A script usually loads several config files, so an override has to say which one
    it means: ``--set parts.k=8`` and ``--set data.root=/tmp/ds`` land in different
    files. An unrecognised prefix is an error rather than a silent no-op.

    Args:
        overrides: Override strings, each prefixed with a config name.
        names: Config names the script accepts, e.g. ``["data", "parts"]``.

    Returns:
        Mapping from config name to that config's overrides, prefix stripped.

    Raises:
        ConfigError: If an override has no prefix or an unknown one.
    """
    routed: dict[str, list[str]] = {name: [] for name in names}
    for item in overrides:
        key, sep, _ = item.partition("=")
        if not sep:
            raise ConfigError(f"override {item!r} must be of the form NAME.KEY=VALUE")
        prefix, dot, rest = key.partition(".")
        if not dot or prefix not in routed:
            raise ConfigError(
                f"override {item!r} must start with one of "
                f"{', '.join(f'{n}.' for n in names)}"
            )
        routed[prefix].append(f"{rest}={item.partition('=')[2]}")
    return routed


def load_config(
    cls: type[T], path: str | Path, overrides: Sequence[str] | None = None
) -> T:
    """Load a YAML config file into a typed config object.

    Args:
        cls: Frozen dataclass describing the config schema.
        path: Path to the YAML file.
        overrides: Optional ``KEY=VALUE`` strings applied on top of the file.

    Returns:
        An instance of ``cls``.

    Raises:
        ConfigError: If the file or the overrides do not match the schema.
    """
    data = load_yaml(path)
    if overrides:
        data = apply_overrides(data, overrides)
    try:
        return from_dict(cls, data)
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def add_config_arguments(parser: argparse.ArgumentParser, **defaults: str) -> None:
    """Register the shared ``--*-config`` and ``--set`` flags on a parser.

    Every entry point takes its experiment parameters this way, which is what
    replaces the per-script argparse blocks the original code copy-pasted.

    Args:
        parser: Parser to extend.
        **defaults: Mapping of config name to default path. ``data="config/data.yaml"``
            adds ``--data-config`` defaulting to that path.
    """
    for name, default in defaults.items():
        flag = f"--{name.replace('_', '-')}-config"
        parser.add_argument(
            flag,
            dest=f"{name}_config",
            default=default,
            metavar="PATH",
            help=f"path to the {name} config file (default: {default})",
        )
    names = ", ".join(sorted(defaults))
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="NAME.KEY=VALUE",
        help=(
            "override a config value, prefixed with the config it belongs to "
            f"(one of: {names}); e.g. --set encoder.train.batch_size=32. Repeatable."
        ),
    )


# ---------------------------------------------------------------------------
# Schemas. Defaults are the values published in the paper (arXiv:2509.10006).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GlyphConfig:
    """Glyph rendering parameters shared by every stage.

    Attributes:
        render_size: Side length of the rendered character bitmaps. Parts are
            extracted at this resolution; the diffusion model works at the smaller
            ``DiffusionConfig.image_size``.
        characters: Character classes covered by the dataset, in label order.
    """

    render_size: int = 128
    characters: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def __post_init__(self) -> None:
        if self.render_size <= 0:
            raise ValueError(f"render_size must be positive, got {self.render_size}")
        if not self.characters:
            raise ValueError("characters must not be empty")
        if len(set(self.characters)) != len(self.characters):
            raise ValueError("characters must not contain duplicates")

    @property
    def num_characters(self) -> int:
        """Number of character classes, i.e. the class-conditioning cardinality."""
        return len(self.characters)


@dataclass(frozen=True)
class SplitConfig:
    """Font-family-level train/valid/test split.

    Splitting by family rather than by font is what keeps near-identical weights of
    the same typeface out of two different splits.

    ``train`` and ``test`` take ``floor(n_families * ratio)`` families and ``valid``
    takes the remainder, so the three counts always sum to the family count. For the
    paper's 1,804 families the defaults reproduce its 1443 / 181 / 180 split.

    Attributes:
        seed: Seed for the family shuffle, fixed so the split is reproducible.
        train_ratio: Fraction of families assigned to train.
        test_ratio: Fraction of families assigned to test.
    """

    seed: int = 42
    train_ratio: float = 0.8
    test_ratio: float = 0.1

    def __post_init__(self) -> None:
        if not 0 < self.train_ratio < 1:
            raise ValueError(
                f"train_ratio must be between 0 and 1, got {self.train_ratio}"
            )
        if not 0 < self.test_ratio < 1:
            raise ValueError(
                f"test_ratio must be between 0 and 1, got {self.test_ratio}"
            )
        if self.train_ratio + self.test_ratio >= 1:
            raise ValueError(
                f"train_ratio + test_ratio must leave room for valid, got "
                f"{self.train_ratio} + {self.test_ratio}"
            )


@dataclass(frozen=True)
class DataConfig:
    """Dataset location, glyph rendering and split settings.

    Attributes:
        root: Directory holding the glyph images, part images and Parquet indexes.
        glyph: Glyph rendering parameters.
        split: Font-family-level train/valid/test split.
    """

    root: str = "data"
    glyph: GlyphConfig = field(default_factory=GlyphConfig)
    split: SplitConfig = field(default_factory=SplitConfig)


@dataclass(frozen=True)
class SIFTConfig:
    """OpenCV SIFT detector parameters.

    Field names match the keyword arguments of ``fps.data.patch.get_keypoints`` so
    the config can be splatted into it without an adapter.
    """

    n_octave_layers: int = 3
    contrast_threshold: float = 0.04
    edge_threshold: float = 10.0
    sigma: float = 1.6


@dataclass(frozen=True)
class KMedoidsConfig:
    """K-medoids clustering parameters.

    Field names match the keyword arguments of
    ``fps.data.dataset.filter_by_kmedoids``.

    Attributes:
        metric: Distance metric passed to ``scipy.spatial.distance.cdist``.
        max_iter: Maximum number of PAM iterations.
        seed: Seed for medoid initialisation. Kept separate from the global run seed
            so part extraction is reproducible independently of training.
    """

    metric: str = "euclidean"
    max_iter: int = 100
    seed: int = 42

    def __post_init__(self) -> None:
        if self.max_iter <= 0:
            raise ValueError(f"max_iter must be positive, got {self.max_iter}")


@dataclass(frozen=True)
class PartsConfig:
    """Part extraction settings for one part size.

    One file per part size (``config/parts_32.yaml``, ``config/parts_64.yaml``);
    the schema is shared and only the values differ.

    Attributes:
        k: Number of representative parts selected per font.
        part_size: Side length of each square part in pixels.
        sift: SIFT detector parameters.
        min_distance: Minimum pixel distance between kept keypoints, or None for no
            suppression.
        min_std: Parts whose normalised pixel standard deviation falls at or below
            this value are discarded as blank background.
        kmedoids: K-medoids clustering parameters.
        whole_glyph: Use every glyph image whole as a part instead of extracting
            parts. This is the paper's "Ours as 1-shot" setting (Table 1).
            ``part_size`` must then equal the render size; ``k``, ``sift``,
            ``min_distance``, ``min_std`` and ``kmedoids`` are unused. A target's
            own glyph is never offered as its part, in training or evaluation,
            since it would hand the model the answer.
    """

    k: int = 26
    part_size: int = 32
    sift: SIFTConfig = field(default_factory=SIFTConfig)
    min_distance: float | None = None
    min_std: float = 0.0
    kmedoids: KMedoidsConfig = field(default_factory=KMedoidsConfig)
    whole_glyph: bool = False

    def __post_init__(self) -> None:
        if self.k <= 0:
            raise ValueError(f"k must be positive, got {self.k}")
        if self.part_size <= 0:
            raise ValueError(f"part_size must be positive, got {self.part_size}")
        if self.min_std < 0:
            raise ValueError(f"min_std must not be negative, got {self.min_std}")
        if self.min_distance is not None and self.min_distance <= 0:
            raise ValueError(
                f"min_distance must be positive when set, got {self.min_distance}"
            )


@dataclass(frozen=True)
class NumPartsRange:
    """Inclusive range the number of conditioning parts is drawn from each step."""

    min: int = 1
    max: int = 8

    def __post_init__(self) -> None:
        if self.min < 1:
            raise ValueError(f"num_parts.min must be at least 1, got {self.min}")
        if self.max < self.min:
            raise ValueError(
                f"num_parts.max ({self.max}) must not be below min ({self.min})"
            )


@dataclass(frozen=True)
class EncoderModelConfig:
    """DeepSets style encoder architecture.

    Field names match ``fps.models.encoder.Encoder.__init__``, so Stage 1 can build
    the model with ``Encoder(**asdict(cfg.model))``.

    Attributes:
        in_channels: Channels per part image.
        layers_list: VGG-style conv stack. Integers are conv output channels and
            ``"M"`` is a max-pool. Keep the pooling token as ``M``: YAML 1.1 would
            turn tokens like ``on`` or ``no`` into booleans.
        out_dim: Dimension of the aggregated style vector.
        phi_hidden_dim: Hidden width of the per-part MLP head.
        phi_ada_pool_size: Adaptive average pooling size, which is what lets one
            encoder accept 32x32 and 64x64 parts unchanged.
        dropout: Dropout rate in the MLP head.
    """

    in_channels: int = 1
    layers_list: list[int | str] = field(
        default_factory=lambda: [32, 32, "M", 64, 64, "M", 128, 128, "M", 256, 256]
    )
    out_dim: int = 256
    phi_hidden_dim: int = 512
    phi_ada_pool_size: int = 7
    dropout: float = 0.0


@dataclass(frozen=True)
class EncoderTrainConfig:
    """Stage 1 contrastive pre-training settings.

    The paper's 63 negative samples are not configured here: the loss draws its
    negatives from the rest of the batch, so their number is ``batch_size - 1`` by
    construction. Exposing it as a field would let it disagree with ``batch_size``,
    and lowering ``batch_size`` to fit a GPU is the most common override there is.

    Attributes:
        num_parts: Range the part-set size is sampled from.
        batch_size: Mini-batch size. With the paper's 64 this gives its 63 negatives.
        temperature: InfoNCE temperature.
        lr: Adam learning rate.
        max_epochs: Upper bound on epochs. The paper reports only early stopping, so
            this is a safety bound rather than a tuned value.
        early_stop_epochs: Epochs without validation improvement before stopping.
    """

    num_parts: NumPartsRange = field(default_factory=NumPartsRange)
    batch_size: int = 64
    temperature: float = 1.0
    lr: float = 1e-4
    max_epochs: int = 10000
    early_stop_epochs: int = 500

    @property
    def num_negatives(self) -> int:
        """Negatives per anchor, fixed by the in-batch loss to ``batch_size - 1``."""
        return self.batch_size - 1

    def __post_init__(self) -> None:
        if self.batch_size <= 1:
            raise ValueError(
                f"batch_size must be at least 2 so the loss has a negative, got "
                f"{self.batch_size}"
            )
        if self.max_epochs <= 0:
            raise ValueError(f"max_epochs must be positive, got {self.max_epochs}")
        if self.temperature <= 0:
            raise ValueError(f"temperature must be positive, got {self.temperature}")
        if self.lr <= 0:
            raise ValueError(f"lr must be positive, got {self.lr}")
        if self.early_stop_epochs <= 0:
            raise ValueError(
                f"early_stop_epochs must be positive, got {self.early_stop_epochs}"
            )


@dataclass(frozen=True)
class EncoderConfig:
    """Stage 1: DeepSets style encoder, pre-trained with contrastive learning."""

    model: EncoderModelConfig = field(default_factory=EncoderModelConfig)
    train: EncoderTrainConfig = field(default_factory=EncoderTrainConfig)


@dataclass(frozen=True)
class UNetConfig:
    """Denoising U-Net architecture.

    Two arguments ``UNet.__init__`` requires are deliberately absent because they are
    derived rather than tuned: ``in_dim`` is the glyph channel count (1) and
    ``num_characters`` comes from ``DataConfig.glyph.num_characters``. Note also that
    ``dropout`` here maps to the U-Net's ``dropout_prob``, so the construction site
    cannot simply splat ``to_dict(cfg.unet)``.

    Attributes:
        embed_dim: Base channel width.
        dim_scales: Per-resolution channel multipliers.
        characters_embed_dim: Width the character class embedding is projected to.
        part_dim: Width of the style vector, matching ``EncoderModelConfig.out_dim``.
        dropout: Dropout probability inside the cross-attention blocks.
    """

    embed_dim: int = 32
    dim_scales: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    characters_embed_dim: int = 256
    part_dim: int = 256
    dropout: float = 0.0


@dataclass(frozen=True)
class DiffusionProcessConfig:
    """Diffusion process settings.

    This mirrors ``fps.models.diffusion.diffusion.DiffusionModelConfig`` field for
    field rather than reusing it, so that this module stays free of a torch import.
    Because the names line up, Stage 2 builds the model config with
    ``DiffusionModelConfig(**to_dict(cfg.diffusion))``. Do not "deduplicate" these.
    """

    num_timesteps: int = 1000
    target_type: str = "pred_eps"
    noise_schedule_type: str = "cosine"
    loss_type: str = "l2"
    gamma_type: str = "ddpm"

    def __post_init__(self) -> None:
        if self.num_timesteps <= 0:
            raise ValueError(
                f"num_timesteps must be positive, got {self.num_timesteps}"
            )
        for name, value, allowed in (
            ("target_type", self.target_type, _TARGET_TYPES),
            ("noise_schedule_type", self.noise_schedule_type, _NOISE_SCHEDULE_TYPES),
            ("loss_type", self.loss_type, _LOSS_TYPES),
            ("gamma_type", self.gamma_type, _GAMMA_TYPES),
        ):
            if value not in allowed:
                raise ValueError(
                    f"{name} must be one of {', '.join(allowed)}, got {value!r}"
                )


@dataclass(frozen=True)
class DiffusionTrainConfig:
    """Stage 2 diffusion training settings.

    Attributes:
        num_parts: Range the part-set size is sampled from.
        batch_size: Mini-batch size.
        lr: Adam learning rate.
        iterations: Number of training iterations.
        finetune_encoder: Whether the style encoder keeps training alongside the
            U-Net, as described in the paper.
    """

    num_parts: NumPartsRange = field(default_factory=NumPartsRange)
    batch_size: int = 64
    lr: float = 1e-4
    iterations: int = 200000
    finetune_encoder: bool = True

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.lr <= 0:
            raise ValueError(f"lr must be positive, got {self.lr}")
        if self.iterations <= 0:
            raise ValueError(f"iterations must be positive, got {self.iterations}")


@dataclass(frozen=True)
class SampleConfig:
    """Sampling settings.

    Attributes:
        num_steps: DDIM sampling steps used at evaluation time.
    """

    num_steps: int = 200

    def __post_init__(self) -> None:
        if self.num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {self.num_steps}")


@dataclass(frozen=True)
class DiffusionConfig:
    """Stage 2: class- and style-conditioned diffusion model.

    Attributes:
        image_size: Resolution the generator works at. Glyphs are rendered at
            ``DataConfig.glyph.render_size`` and resized to this size in the Dataset,
            which is the only place the two resolutions meet.
        unet: Denoising network architecture.
        diffusion: Diffusion process settings.
        train: Training settings.
        sample: Sampling settings.
    """

    image_size: int = 96
    unet: UNetConfig = field(default_factory=UNetConfig)
    diffusion: DiffusionProcessConfig = field(default_factory=DiffusionProcessConfig)
    train: DiffusionTrainConfig = field(default_factory=DiffusionTrainConfig)
    sample: SampleConfig = field(default_factory=SampleConfig)

    def __post_init__(self) -> None:
        if self.image_size <= 0:
            raise ValueError(f"image_size must be positive, got {self.image_size}")
