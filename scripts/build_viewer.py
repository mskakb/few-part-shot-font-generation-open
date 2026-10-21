"""Build a browser viewer for one run directory.

    python scripts/build_viewer.py runs/small_12h
    python -m http.server -d runs/small_12h 8000     # then open /viewer/

Writes ``RUN/viewer/index.html`` with every number it shows embedded, plus a
``viewer/data`` link to the dataset root for the glyph and part images. Opening
index.html directly from disk also works. Rebuild at any time, including while the
run is still training: every section shows whatever exists so far.
"""

import argparse
import json
import sys
from importlib import resources
from pathlib import Path

from fps.config import (
    ConfigError,
    DataConfig,
    add_config_arguments,
    load_config,
    split_overrides,
)
from fps.report.collect import collect_run

PLACEHOLDER = "/*__DATA__*/"


def link_data(viewer: Path, data_root: Path) -> None:
    """Point ``viewer/data`` at the dataset root, replacing a stale link.

    Args:
        viewer: Viewer directory.
        data_root: Dataset root.
    """
    link = viewer / "data"
    target = data_root.resolve()
    if link.is_symlink():
        if link.resolve() == target:
            return
        link.unlink()
    elif link.exists():
        raise FileExistsError(f"{link} exists and is not a link")
    link.symlink_to(target, target_is_directory=True)


def render(data: dict[str, object]) -> str:
    """Fill the viewer template with the run's data.

    Args:
        data: Output of ``collect_run``.

    Returns:
        The complete HTML page.
    """
    template = resources.files("fps.report").joinpath("viewer.html").read_text("utf-8")
    # "</" cannot appear inside a script element; escaping it keeps the JSON intact.
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return template.replace(PLACEHOLDER, payload.replace("</", "<\\/"))


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Command line arguments, defaulting to sys.argv.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser, data="config/data.yaml")
    parser.add_argument("run", type=Path, help="run directory")
    args = parser.parse_args(argv)

    try:
        overrides = split_overrides(args.overrides, ["data"])
        data_cfg = load_config(DataConfig, args.data_config, overrides["data"])
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if not args.run.is_dir():
        print(f"error: {args.run} is not a directory", file=sys.stderr)
        return 1

    viewer = args.run / "viewer"
    viewer.mkdir(exist_ok=True)
    data_root = Path(data_cfg.root)
    link_data(viewer, data_root)

    data = collect_run(args.run, data_root, viewer)
    page = viewer / "index.html"
    page.write_text(render(data), encoding="utf-8")
    size = page.stat().st_size / 1e6
    print(f"wrote {page} ({size:.1f} MB)")
    print(f"serve with: python -m http.server -d {args.run} 8000  ->  /viewer/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
