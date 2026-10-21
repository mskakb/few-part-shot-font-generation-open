# Few-Part-Shot Font Generation

Official implementation of **Few-Part-Shot Font Generation**
(Masaki Akiba, Shumpei Takezaki, Daichi Haraguchi, Seiichi Uchida),
[arXiv:2509.10006](https://arxiv.org/abs/2509.10006).

Few-shot font generation usually needs whole glyphs of a few characters as the style
reference. This model instead generates all 26 uppercase letters of a font from a
handful of **partial shapes** (small patches cut out of glyphs).

```
glyph PNGs (128x128, from font2dataset)
  ① build_parts.py       SIFT keypoints → K-medoids → K parts per font (32x32 or 64x64)
  ② train_encoder.py     Stage 1: DeepSets style encoder, InfoNCE pre-training
  ③ train_diffusion.py   Stage 2: class- and style-conditioned diffusion U-Net
  ④ generate.py          DDIM sampling (200 steps) → contact sheets
  ⑤ evaluate.py          L1 / local L1 / SSIM / MS-SSIM / StyleFID / ContentFID
```

## Installation

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this repository>
cd few-part-shot-font-generation-open
uv sync
```

PyTorch is installed from the CUDA 12.4 wheel index (set in `pyproject.toml`). For a
different CUDA version or CPU only, change `[[tool.uv.index]]` before running `uv sync`.

Logging to [Weights & Biases](https://wandb.ai/) is optional: install `wandb` and pass
`--wandb-project <name>` to the training scripts. Without it nothing is logged
remotely.

## Dataset

Glyph images are made with [font2dataset](https://github.com/mskakb/font2dataset),
which renders Google Fonts TTFs into 128x128 grayscale PNGs (black glyph on white).
Place them flat in `data/glyphs/`, one file per glyph, named

```
{family}_{variant}_{category}_{char}.png      e.g.  Zen Old Mincho_500_serif_A.png
```

The name is split from the right, so family names may contain underscores. Only the
characters listed in `config/data.yaml` (A–Z by default) are used.

The paper uses 1,804 families / 6,796 fonts. Fonts are split by **family**, so no
typeface appears in two splits; the default ratios give the paper's
1,443 / 181 / 180 families for train / valid / test.

## Reproducing the paper

All experiment parameters are in `config/` and default to the values in the paper.
Runtime settings (device, output directory, workers) are command line flags. Every
script prints its full option list with `--help`.

### ① Extract parts

```bash
uv run python scripts/build_parts.py --parts-config config/parts_32.yaml --workers 8
uv run python scripts/build_parts.py --parts-config config/parts_64.yaml --workers 8
```

This writes, under `data/`:

| path | content |
|---|---|
| `fonts.parquet` | one row per font, with its family and split |
| `glyphs.parquet` | one row per glyph image |
| `parts_{size}/` | the extracted part images (not made for `parts_128.yaml`, whose parts are the glyphs) |
| `parts_{size}.parquet` | one row per part: source character, keypoint, SIFT descriptor |

The keypoints and descriptors are stored because SIFT output depends on the OpenCV
version; with them recorded, part selection is reproducible across machines.

### ② Stage 1: style encoder

```bash
uv run python scripts/train_encoder.py \
    --parts-config config/parts_32.yaml --save-dir runs/encoder_32
```

### ③ Stage 2: diffusion model

```bash
uv run python scripts/train_diffusion.py \
    --parts-config config/parts_32.yaml \
    --encoder-checkpoint runs/encoder_32/best.pt --save-dir runs/diffusion_32
```

About 200k iterations at batch size 64, as in the paper. The encoder keeps training
together with the U-Net. Resume with `--resume runs/diffusion_32/last.pt`.

Repeat ② and ③ with `config/parts_64.yaml` for the 64x64 model. Each part size is a
separately trained model.

### ④ Generate (Fig. 6, Fig. 7)

```bash
uv run python scripts/generate.py \
    --parts-config config/parts_32.yaml --checkpoint runs/diffusion_32/best.pt \
    --num-parts 1 13 26 --samples-per-k 3 --num-fonts 2 --out-dir runs/generated_32
```

One part set conditions the whole alphabet, so each row of `sheet.png` can be
compared letter by letter. Run once per parts config to compare part sizes (Fig. 6).

### ⑤ Evaluate (Fig. 8, Fig. 9, Table 1)

StyleFID and ContentFID are measured in the feature space of two ResNet-50
classifiers trained on the training split, following
[font_translator_gan](https://github.com/ligoudaner377/font_translator_gan):

```bash
uv run python scripts/train_classifier.py --mode style   --save-dir runs/cls_style
uv run python scripts/train_classifier.py --mode content --save-dir runs/cls_content
```

Then evaluate each part size into the same output directory:

```bash
for size in 32 64; do
  uv run python scripts/evaluate.py \
      --parts-config config/parts_${size}.yaml \
      --checkpoint runs/diffusion_${size}/best.pt \
      --num-parts 1 13 26 \
      --style-classifier runs/cls_style/best.pt \
      --content-classifier runs/cls_content/best.pt \
      --out-dir runs/eval
done
```

| output | content |
|---|---|
| `results_ps{size}_k{K}.parquet` | per-image metrics |
| `summary.json` | mean of each metric per (part size, K), plus StyleFID / ContentFID |
| `fig8_metrics_vs_k.png` | Fig. 8: L1 / local L1 / SSIM against K, one line per part size |
| `fig9_classwise_ps{size}_k{K}.png` | Fig. 9: L1 per character class |

The parts conditioning each test glyph are drawn once with a fixed seed and cached as
`data/testset_*.parquet`, so every model is scored on the same inputs. The
"Ours (K = 13)" row of Table 1 is the `ps32_k13` entry of `summary.json`.

FID needs at least two images per group (font for StyleFID, character for
ContentFID); smaller groups are skipped. MS-SSIM needs images of at least 41x41 and
is reported as `null` otherwise.

Local L1 compares 24x24 regions around SIFT keypoints of the target glyph, for every
part size. The paper does not give the region size; 24 is a 32x32 part at the 128px
render size scaled to the 96px generation size.

#### "Ours as 1-shot" (Table 1)

The one-shot variant is the same model with whole glyphs as parts.
`config/parts_128.yaml` registers every glyph image of a font as one of its parts
instead of extracting any; a target's own glyph is never given as its reference,
in training or in evaluation.

```bash
P="--parts-config config/parts_128.yaml"
uv run python scripts/build_parts.py $P
uv run python scripts/train_encoder.py $P --save-dir runs/encoder_128
uv run python scripts/train_diffusion.py $P \
    --encoder-checkpoint runs/encoder_128/best.pt --save-dir runs/diffusion_128
uv run python scripts/evaluate.py $P --checkpoint runs/diffusion_128/best.pt \
    --num-parts 1 \
    --style-classifier runs/cls_style/best.pt \
    --content-classifier runs/cls_content/best.pt \
    --out-dir runs/eval_1shot
```

Use a separate `--out-dir`, or Fig. 8 gains a third line for this variant.

FID needs at least two images per group (font for StyleFID, character for
ContentFID); smaller groups are skipped. MS-SSIM needs images of at least 41x41 and
is reported as `null` otherwise.

### Not included

The baselines of Table 1 (FontDiffuser and FANnet+DM) are not part of this
repository; their numbers are those reported in the paper.

## Changing settings

Any config value can be overridden from the command line with
`--set {config}.{key}={value}`, where `{config}` is one of `data`, `parts`,
`encoder` or `diffusion`:

```bash
uv run python scripts/train_diffusion.py \
    --set diffusion.train.batch_size=32 --set diffusion.train.iterations=1000 ...
```

A quick end-to-end check on a small dataset (a dozen font families is enough):

```bash
uv run python scripts/build_parts.py --workers 4
uv run python scripts/train_encoder.py --save-dir runs/smoke_enc \
    --set encoder.train.batch_size=4 --set encoder.train.max_epochs=2
uv run python scripts/train_diffusion.py --save-dir runs/smoke_dm \
    --encoder-checkpoint runs/smoke_enc/best.pt \
    --set diffusion.train.batch_size=4 --set diffusion.train.iterations=20 \
    --valid-every 10 --valid-iters 2 --save-every 10
uv run python scripts/evaluate.py --checkpoint runs/smoke_dm/best.pt \
    --num-parts 1 4 --num-steps 5 --out-dir runs/smoke_eval
```

## Repository layout

```
config/             experiment parameters (YAML)
scripts/            command line entry points, steps ①–⑤
src/fps/
  config.py         typed config schemas and loading
  data/             part extraction, Parquet indexes, datasets, frozen test sets
  models/           style encoder and diffusion U-Net / DDIM sampler
  training/         Stage 1 and Stage 2 training loops
  evaluation/       metrics, generation, FID, figures
```

## Citation

```bibtex
@article{akiba2025fewpartshot,
  title   = {Few-Part-Shot Font Generation},
  author  = {Akiba, Masaki and Takezaki, Shumpei and Haraguchi, Daichi and Uchida, Seiichi},
  journal = {arXiv preprint arXiv:2509.10006},
  year    = {2025}
}
```
