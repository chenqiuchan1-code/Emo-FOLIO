#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
if ! "${PYTHON_BIN}" -c "import openai, PIL" >/dev/null 2>&1; then
  echo "Missing inference dependencies in: $(${PYTHON_BIN} -c 'import sys; print(sys.executable)' 2>/dev/null || echo "${PYTHON_BIN}")"
  echo "Activate any Python 3.10+ environment and run: pip install -r requirements.txt"
  exit 1
fi

# ===================== Editable configuration =====================
# All three steps use the same model by default.
MODEL_STEPA="${MODEL_STEPA:-${MODEL:-gpt-4o}}"
MODEL_STEPB="${MODEL_STEPB:-$MODEL_STEPA}"
MODEL_STEPC="${MODEL_STEPC:-$MODEL_STEPA}"

# Data and execution configuration.
BOOK_GLOB="${BOOK_GLOB:-book_1.json}"
BATCH_LIMIT="${BATCH_LIMIT:-0}"
FROM_STEP="${FROM_STEP:-auto}"       # auto / stepA / stepB / stepC / merge
REUSE_EXISTING="${REUSE_EXISTING:-1}" # 1 skips completed artifacts; set FORCE_RUN=1 to overwrite
FORCE_RUN="${FORCE_RUN:-0}"

# Optional provider parameters for this entry point.
REASONING_EFFORT="${REASONING_EFFORT:-}"
TEXT_VERBOSITY="${TEXT_VERBOSITY:-}"

# Group outputs by the model or combination of models.
if [[ "${MODEL_STEPA}" == "${MODEL_STEPB}" && "${MODEL_STEPB}" == "${MODEL_STEPC}" ]]; then
  OUT_TAG="${MODEL_STEPA}"
else
  OUT_TAG="A_${MODEL_STEPA}__B_${MODEL_STEPB}__C_${MODEL_STEPC}"
fi
OUT_ROOT="results/mosaic/${OUT_TAG}"

# Offline previews do not use API credentials.
preview=0
for opt in "$@"; do
  case "$opt" in --dry-run-stepA|--dry-run-stepC) preview=1 ;; esac
done
if [[ "$preview" == 0 ]]; then
  for model in "$MODEL_STEPA" "$MODEL_STEPB" "$MODEL_STEPC"; do
    case "$model" in
      qwen*) : "${DASHSCOPE_API_KEY:?Set DASHSCOPE_API_KEY.}" ;;
      internvl35-8b|internvl35-38b)
        : "${HF_ENDPOINT_API_KEY:?Set HF_ENDPOINT_API_KEY.}"
        if [[ "$model" == "internvl35-8b" ]]; then
          : "${HF_INTERNVL35_8B_BASE_URL:?Set HF_INTERNVL35_8B_BASE_URL.}"
        else
          : "${HF_INTERNVL35_38B_BASE_URL:?Set HF_INTERNVL35_38B_BASE_URL.}"
        fi
        ;;
    esac
  done
fi

args=(
  # Data scope. Defaults to one book.
  --books-dir ./data/books
  --book-glob "${BOOK_GLOB}"
  --batch-limit "${BATCH_LIMIT}"
  --out-root "${OUT_ROOT}"

  # ========================= 执行控制 ==========================
  --from-step "${FROM_STEP}"

  # ===================== Step A =====================
  --model-stepA "${MODEL_STEPA}"
  --dump-stepA-payload
  --image-detail-stepA auto
  --max-image-side-stepA 512

  # ===================== Step B =====================
  --model-stepB "${MODEL_STEPB}"
  --dump-stepB-payload
  --max-retries-stepB 2
  --image-detail-stepB auto
  --max-image-side-stepB 512

  # Step B uses ordered page text and aligned Step A cues.
  # It receives no page images.
  --inject-page-text-stepB
  --inline-stepA-per-page-stepB

  # ==================== Step C ====================
  --model-stepC "${MODEL_STEPC}"
  --dump-stepC-payload
  --max-retries-stepC 2
  --image-detail-stepC auto
  --max-image-side-stepC 512
  --chunk-mode-stepC stepb_windows          # stepb_windows / whole_book / fixed_windows / fixed_count

  # Step C instructions
  --no-include-prompt-head-stepC

  # Continuity anchors apply to stepb_windows, fixed_windows and fixed_count. Whole-book scoring disables them.
  --include-anchor-hint-stepC            # Use up to two trailing pages from the preceding window.
  --no-anchor-images-stepC               # Exclude anchor images.
  --no-anchor-s1-cues-stepC              # Exclude Step A cues for anchor pages.

  # Use textual and visual evidence cues without summaries or emotion candidates.
  --no-inject-book-summary-stepC       # 关闭全书摘要注入
  --no-inject-s1-summary-stepC         # 关闭页级语义摘要注入
  --no-inject-s1-candidates-stepC        # 关闭候选情感注入
)

if [[ "${REUSE_EXISTING}" == "1" ]]; then args+=( --reuse-existing ); fi
if [[ "${FORCE_RUN}" == "1" ]]; then args+=( --force ); fi

# ===================== Optional provider parameters =====================
if [[ ${MODEL_STEPA} == gpt-5* || ${MODEL_STEPB} == gpt-5* || ${MODEL_STEPC} == gpt-5* || \
      ${MODEL_STEPA} == gemini-* || ${MODEL_STEPB} == gemini-* || ${MODEL_STEPC} == gemini-* ]]; then
  if [[ -n "${REASONING_EFFORT}" ]]; then
    args+=( --reasoning-effort "${REASONING_EFFORT}" )
  fi
fi

if [[ ${MODEL_STEPA} == gpt-5* || ${MODEL_STEPB} == gpt-5* || ${MODEL_STEPC} == gpt-5* ]]; then
  if [[ -n "${TEXT_VERBOSITY}" ]]; then
    args+=( --text-verbosity "${TEXT_VERBOSITY}" )
  fi
fi

mkdir -p "${OUT_ROOT}"
PYTHONUNBUFFERED=1 "${PYTHON_BIN}" -m scripts.inference.run_mosaic "${args[@]}" "$@"
