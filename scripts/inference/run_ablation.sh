#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
if ! "${PYTHON_BIN}" -c "import openai, PIL" >/dev/null 2>&1; then
  echo "Missing inference dependencies. Activate any Python 3.10+ environment and run: pip install -r requirements.txt"
  exit 1
fi

# Experiment IDs
# A1, B1, C1 reuse the full MOSAIC results.
# A2 omits Step A.
# A3 uses four-page windows. A4 uses four evenly spaced windows.
# A5 matches the predicted window count. A6 uses reference boundaries only.
# A7 scores the entire book in one window.
# B2–B5 omit summaries, evidence, emotion candidates or rationales in Step B.
# C2–C4 omit evidence, continuity anchors or both in Step C.
# Use run_baselines.sh for the E2E reference (A8, B6, C5).
EXP_ID="${1:-${EXP_ID:-}}"
if [[ -z "$EXP_ID" ]]; then
  echo "Specify an experiment, e.g. bash scripts/inference/run_ablation.sh A4 --dry-run-stepC" >&2
  exit 2
fi


# ===================== Full MOSAIC output =====================
MODEL="${MODEL:-gpt-4o}"
FULL_MOSAIC_ROOT="${FULL_MOSAIC_ROOT:-./results/mosaic/$MODEL}"

# ===================== Model configuration =====================
# Use the same backbone throughout each experiment.
MODEL_STEPA="$MODEL"
MODEL_STEPB="$MODEL"
MODEL_STEPC="$MODEL"

# ===================== A3 fixed-window configuration =====================
WINDOW_SIZE_STEPC=4

# ===================== Book selection =====================
# BOOK_GLOB accepts filenames, glob patterns, ranges or lists.
BOOKS_DIR="./data/books"
BOOK_GLOB="${BOOK_GLOB:-book_1}"
BATCH_LIMIT=0

# ===================== Payload and execution controls =====================
# Save request payloads for newly executed stages.
DUMP_PAYLOAD=1

# Reuse existing artifacts when available.
REUSE_EXISTING=1

# Force stages to run again.
FORCE_RUN=0

# Optional generation settings. Empty values use provider defaults.
REASONING_EFFORT=""
TEXT_VERBOSITY=""

args=(
  --exp-id "${EXP_ID}"
  --full-mosaic-root "${FULL_MOSAIC_ROOT}"

  --books-dir "${BOOKS_DIR}"
  --book-glob "${BOOK_GLOB}"
  --batch-limit "${BATCH_LIMIT}"

  --model-stepA "${MODEL_STEPA}"
  --model-stepB "${MODEL_STEPB}"
  --model-stepC "${MODEL_STEPC}"

  --window-size-stepC "${WINDOW_SIZE_STEPC}"
)

if [[ "${DUMP_PAYLOAD}" == "1" ]]; then
  args+=( --dump-payload )
fi

if [[ "${REUSE_EXISTING}" == "1" ]]; then
  args+=( --reuse-existing )
fi

if [[ "${FORCE_RUN}" == "1" ]]; then
  args+=( --force )
fi

if [[ -n "${REASONING_EFFORT}" ]]; then
  args+=( --reasoning-effort "${REASONING_EFFORT}" )
fi

if [[ -n "${TEXT_VERBOSITY}" ]]; then
  args+=( --text-verbosity "${TEXT_VERBOSITY}" )
fi

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" -m scripts.inference.run_ablation "${args[@]}" "${@:2}"
