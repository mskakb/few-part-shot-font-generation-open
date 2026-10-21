#!/usr/bin/env bash
# Small end-to-end experiment that fits in about 12 hours on one RTX A6000 (48GB).
#
#   nohup bash experiments/small_12h.sh > runs/small_12h.out 2>&1 &
#
# Same settings as the paper except where marked (budget):
#   Stage 1   paper settings (InfoNCE, batch 64, patience 500), capped at 600 epochs
#   Stage 2   150k iterations instead of ~200k                         (budget)
#   classifiers for StyleFID / ContentFID: 5 epochs, trained alongside Stage 2
#   evaluate  part size 32, K = 1 / 13 / 26, 200 DDIM steps, on a fixed random
#             200 of the 633 test fonts                                 (budget)
# Only part size 32 is trained. Measured speeds: Stage 2 6.3 it/s, sampling
# 6.7 images/s, so the run takes about 9 hours.
#
# Each stage writes a done marker and is skipped when the script is rerun, so an
# interrupted run resumes from the stage it stopped in (Stage 2 from last.pt).
# Progress is recorded in $RUN/stages.jsonl, which the result viewer reads.

set -euo pipefail
cd "$(dirname "$0")/.."

RUN=${RUN:-runs/small_12h}
GOOGLE_FONTS=${GOOGLE_FONTS:-$HOME/lab/datasets/external/google_fonts}
PARTS=config/parts_32.yaml
ITERATIONS=${ITERATIONS:-150000}
EVAL_FONTS=${EVAL_FONTS:-200}
ENCODER_EPOCHS=${ENCODER_EPOCHS:-600}
CLASSIFIER_EPOCHS=${CLASSIFIER_EPOCHS:-5}
SNAPSHOT_EVERY=${SNAPSHOT_EVERY:-3600}  # seconds
# Fixed test fonts for the snapshots and figures: Antic Slab (serif), Arsenal
# (sans-serif), Audiowide (display), Amatic SC (handwriting), all weight 400.
SHOWCASE_FONTS=(448 538 652 293)

PY=(uv run --no-sync python)
unset VIRTUAL_ENV
mkdir -p "$RUN/logs"

stamp() { date +%s; }

# run_stage NAME COMMAND...: run once, log to $RUN/logs/NAME.log, record timing.
run_stage() {
  local name=$1; shift
  if [[ -f "$RUN/.done_$name" ]]; then
    echo "[$(date '+%F %T')] skip $name (done)"
    return
  fi
  echo "[$(date '+%F %T')] start $name"
  echo "{\"stage\": \"$name\", \"event\": \"start\", \"time\": $(stamp)}" >> "$RUN/stages.jsonl"
  "$@" > "$RUN/logs/$name.log" 2>&1
  echo "{\"stage\": \"$name\", \"event\": \"end\", \"time\": $(stamp)}" >> "$RUN/stages.jsonl"
  touch "$RUN/.done_$name"
  echo "[$(date '+%F %T')] done  $name"
}

# Every hour while Stage 2 runs, render the showcase fonts from the latest
# checkpoint with a fast 50-step sampler, so progress can be seen in the viewer.
snapshot_loop() {
  local trainer_pid=$1
  while kill -0 "$trainer_pid" 2>/dev/null; do
    sleep "$SNAPSHOT_EVERY"
    [[ -f "$RUN/diffusion/last.pt" ]] || continue
    local iter
    iter=$(tail -n 1 "$RUN/diffusion/metrics.jsonl" | sed -E 's/.*"step": ([0-9]+).*/\1/')
    cp "$RUN/diffusion/last.pt" "$RUN/.snapshot.pt"
    "${PY[@]}" scripts/generate.py --parts-config "$PARTS" \
      --checkpoint "$RUN/.snapshot.pt" --out-dir "$RUN/snapshots/iter_$(printf %06d "$iter")" \
      --font-id "${SHOWCASE_FONTS[@]}" --num-parts 1 13 26 --num-steps 50 \
      >> "$RUN/logs/snapshots.log" 2>&1 || true
    rm -f "$RUN/.snapshot.pt"
  done
}

echo "[$(date '+%F %T')] experiment $RUN at commit $(git rev-parse --short HEAD)$(git diff --quiet || echo '+dirty')"
# The code the run used: the commit, plus any uncommitted changes and new files.
git rev-parse HEAD > "$RUN/code_commit.txt"
{ git diff HEAD; git ls-files --others --exclude-standard -z | xargs -0 -r git diff --no-index /dev/null 2>/dev/null || true; } > "$RUN/code.diff"

# ---- data -------------------------------------------------------------------
if [[ ! -f data/google_fonts.parquet ]]; then
  run_stage prepare_google_fonts "${PY[@]}" scripts/prepare_google_fonts.py \
    --repo "$GOOGLE_FONTS" --workers 24
fi
if [[ ! -f data/parts_32.parquet ]]; then
  run_stage build_parts_32 "${PY[@]}" scripts/build_parts.py --parts-config "$PARTS" --workers 24
fi

# ---- Stage 1 ----------------------------------------------------------------
run_stage encoder "${PY[@]}" scripts/train_encoder.py --parts-config "$PARTS" \
  --save-dir "$RUN/encoder" --num-workers 8 \
  --set encoder.train.max_epochs="$ENCODER_EPOCHS"

# ---- Stage 2, with the FID classifiers alongside -----------------------------
(
  run_stage classifier_style "${PY[@]}" scripts/train_classifier.py --mode style \
    --save-dir "$RUN/cls_style" --epochs "$CLASSIFIER_EPOCHS" --batch-size 128 --num-workers 6
  run_stage classifier_content "${PY[@]}" scripts/train_classifier.py --mode content \
    --save-dir "$RUN/cls_content" --epochs "$CLASSIFIER_EPOCHS" --batch-size 128 --num-workers 6
) &
classifiers_pid=$!

resume=()
[[ -f "$RUN/diffusion/last.pt" ]] && resume=(--resume "$RUN/diffusion/last.pt")
if [[ ! -f "$RUN/.done_diffusion" ]]; then
  run_stage diffusion "${PY[@]}" scripts/train_diffusion.py --parts-config "$PARTS" \
    --encoder-checkpoint "$RUN/encoder/best.pt" --save-dir "$RUN/diffusion" \
    --num-workers 8 --valid-every 1000 --valid-iters 20 --save-every 2500 \
    --set diffusion.train.iterations="$ITERATIONS" "${resume[@]}" &
  stage_pid=$!
  snapshot_loop "$stage_pid" &
  snapshot_pid=$!
  wait "$stage_pid"
  kill "$snapshot_pid" 2>/dev/null || true
fi
# A failed classifier costs only the FID columns, not the evaluation.
wait "$classifiers_pid" || echo "[$(date '+%F %T')] classifier training failed; evaluating without FID"

# ---- evaluation ---------------------------------------------------------------
# last.pt rather than best.pt: the diffusion validation loss is a small noisy
# sample, while the final weights have seen the full schedule.
CKPT="$RUN/diffusion/last.pt"

fid=()
[[ -f "$RUN/cls_style/best.pt" ]] && fid+=(--style-classifier "$RUN/cls_style/best.pt")
[[ -f "$RUN/cls_content/best.pt" ]] && fid+=(--content-classifier "$RUN/cls_content/best.pt")
run_stage evaluate "${PY[@]}" scripts/evaluate.py --parts-config "$PARTS" \
  --checkpoint "$CKPT" --num-parts 1 13 26 --max-fonts "$EVAL_FONTS" \
  --batch-size 256 --num-workers 6 --save-images "${fid[@]}" \
  --out-dir "$RUN/eval"

run_stage generate "${PY[@]}" scripts/generate.py --parts-config "$PARTS" \
  --checkpoint "$CKPT" --out-dir "$RUN/generated" \
  --font-id "${SHOWCASE_FONTS[@]}" --num-parts 1 13 26 --samples-per-k 3

# ---- analysis and viewer ----------------------------------------------------
# Both only read results, so they are rebuilt on every run of the script.
rm -f "$RUN/.done_analyze" "$RUN/.done_viewer"
run_stage analyze "${PY[@]}" scripts/analyze.py "$RUN"
run_stage viewer "${PY[@]}" scripts/build_viewer.py "$RUN"

echo "[$(date '+%F %T')] finished; view with: python -m http.server -d $RUN 8000  ->  http://localhost:8000/viewer/"
