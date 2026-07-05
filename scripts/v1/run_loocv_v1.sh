#!/usr/bin/env bash
# v1 LOOCV runner — D-extended phased plan (confirmed 2026-05-04, see
# project_tmm_extension.md memory note + V1_READINESS_CHECKLIST.md §4).
#
#   Phase 1 (breadth, single seed):  ARCHS_P1 × FOLDS × SEEDS_P1 = 5 × 3 × 1 = 15 runs (~5 GPU days)
#   Phase 2 (depth on abstract-bearing archs): ARCHS_P2 × FOLDS × SEEDS_P2 = 2 × 3 × 2 = 12 runs (~4 GPU days)
#   Total: 27 runs, ~9 GPU days. Phase 1 deliverable visible in 5 days.
#
# Run Phase 1 first; decide ARCHS_P2 based on Phase 1 ranking; then run Phase 2.
#
# Phase selection is via the PHASE env var (default: 1). To run Phase 2:
#   PHASE=2 ARCHS_P2="ccol_full ablation_no_ode" bash run_loocv_v1.sh
#
# Outputs to scripts/training_runs/loocv_v1_<arch>_<fold>_seed<s>_<DATE>/
# Wandb tag "loocv_v1,<arch>,<fold>,seed<s>,phase<n>,d<DATE>" for grouping.
#
# Prereq: python scripts/v1/prepare_loocv_v1_subject_split.py  (idempotent)

set -o pipefail

PROJECT_DIR="/path/to/CCoL_plus/carotid_3da"
RUNS_DIR="/path/to/CCoL_plus/scripts/training_runs"
LOOCV_DATA="/path/to/carotid_data/v1/loocv"
DATE="${V1_DATE:-$(date +%Y%m%d)}"

cd "$PROJECT_DIR"
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate dp3_tmm

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"

COMMON=(
  "task=carotid"
  "policy.use_wrench=false"
  "training.num_epochs=300"
  "training.device=cuda:0"
  "training.checkpoint_every=300"
  "training.rollout_every=10000"
  "training.val_every=1"
  "training.sample_every=25"
  "checkpoint.save_ckpt=true"
)

# Architectures (must match v0)
declare -A FLAGS=(
  ["ccol_full"]="policy.use_us_img=true policy.use_language=true policy.use_cross_attn=true policy.use_ode=true"
  ["dp3_baseline"]="policy.use_us_img=false policy.use_language=false policy.use_cross_attn=false policy.use_ode=false"
  ["dp3_us"]="policy.use_us_img=true policy.use_language=false policy.use_cross_attn=false policy.use_ode=false"
  ["ablation_concat"]="policy.use_us_img=true policy.use_language=true policy.use_cross_attn=false policy.use_ode=true"
  ["ablation_no_ode"]="policy.use_us_img=true policy.use_language=true policy.use_cross_attn=true policy.use_ode=false"
)

# Discover available folds (created by prepare_loocv_v1_subject_split.py)
mapfile -t FOLDS < <(ls -d "$LOOCV_DATA"/fold*_held_subj* 2>/dev/null | xargs -n1 basename | sort)
if [ ${#FOLDS[@]} -eq 0 ]; then
  echo "ERROR: no fold dirs found under $LOOCV_DATA" >&2
  echo "Run scripts/v1/prepare_loocv_v1_subject_split.py first." >&2
  exit 1
fi
echo "Found ${#FOLDS[@]} folds: ${FOLDS[*]}"

# D-extended phase selection (default: Phase 1)
PHASE="${PHASE:-1}"
if [ "$PHASE" = "1" ]; then
  ARCHS=("ccol_full" "dp3_baseline" "dp3_us" "ablation_concat" "ablation_no_ode")
  SEEDS=(42)
  echo "=== PHASE 1 (breadth): ${#ARCHS[@]} archs × ${#FOLDS[@]} folds × ${#SEEDS[@]} seed = $((${#ARCHS[@]} * ${#FOLDS[@]} * ${#SEEDS[@]})) runs"
elif [ "$PHASE" = "2" ]; then
  # Phase 2 archs come from env, default to (ccol_full + best ablation by Phase 1 ranking)
  IFS=' ' read -r -a ARCHS <<< "${ARCHS_P2:-ccol_full ablation_no_ode}"
  SEEDS=(43 44)
  echo "=== PHASE 2 (depth): ${ARCHS[*]} × ${#FOLDS[@]} folds × ${#SEEDS[@]} seeds = $((${#ARCHS[@]} * ${#FOLDS[@]} * ${#SEEDS[@]})) runs"
else
  echo "ERROR: PHASE must be 1 or 2, got '$PHASE'" >&2
  exit 1
fi

run_one() {
  local ARCH=$1
  local FOLD=$2
  local SEED=$3
  local TAG="loocv_v1_p${PHASE}_${ARCH}_${FOLD}_seed${SEED}_${DATE}"
  local OUT="$RUNS_DIR/${TAG}"
  local TRAIN_ZARR="$LOOCV_DATA/${FOLD}/carotid_demo.zarr"
  local VAL_ZARR="$LOOCV_DATA/${FOLD}/carotid_val.zarr"

  echo
  echo "================================================================"
  echo "=== ${TAG}"
  echo "===   train: ${TRAIN_ZARR}"
  echo "===   val:   ${VAL_ZARR}"
  echo "================================================================"

  if [ -d "$OUT" ]; then echo "[skip] $OUT exists"; return; fi
  mkdir -p "$OUT"

  python train.py --config-name=dp3.yaml \
    "${COMMON[@]}" \
    ${FLAGS[$ARCH]} \
    "training.seed=${SEED}" \
    "task.dataset.zarr_path=${TRAIN_ZARR}" \
    "task.val_zarr_path=${VAL_ZARR}" \
    "exp_name=${TAG}" \
    "logging.mode=online" \
    "logging.tags=[loocv_v1,${ARCH},${FOLD},seed${SEED},phase${PHASE},d${DATE}]" \
    "hydra.run.dir=${OUT}" \
    2>&1 | tee "${OUT}/stdout.log"
}

# 5 archs × N folds × 3 seeds, sequential
for ARCH in "${ARCHS[@]}"; do
  for FOLD in "${FOLDS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
      run_one "$ARCH" "$FOLD" "$SEED"
    done
  done
done

echo
echo "================================================================"
echo "=== PHASE ${PHASE} DONE: ${#ARCHS[@]} archs × ${#FOLDS[@]} folds × ${#SEEDS[@]} seeds = $((${#ARCHS[@]} * ${#FOLDS[@]} * ${#SEEDS[@]})) runs"
echo "================================================================"
if [ "$PHASE" = "1" ]; then
  echo "Next: review aggregator output, choose top-2 archs, then:"
  echo "    PHASE=2 ARCHS_P2=\"<arch1> <arch2>\" bash $(basename $0)"
fi
