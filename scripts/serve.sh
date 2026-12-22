#!/usr/bin/env bash
# Portable OpenAI-compatible serving launcher for ferrite (ferrited + ferrite-http).
#
# Required environment variables:
#   FERRITE_MODEL_PATH          Path to the .rad v2 model container
#
# Optional environment variables (with defaults):
#   FERRITE_MODEL_NAME          Served model id (default: qwen4-35b-a3b)
#   FERRITE_MODEL_ALIASES       Optional comma-separated model aliases for ferrite-http
#   FERRITE_HOST                HTTP listen host (default: 127.0.0.1)
#   FERRITE_PORT                HTTP listen port (default: 8012)
#   FERRITE_SOCKET              ferrited Unix domain socket path (default: /tmp/ferrited.sock)
#   FERRITE_MAX_CONTEXT         Max context / QSA KV pool tokens (default: 655360)
#   FERRITE_MAX_SEQS            Max concurrent live sequences, 1..=4 (default: 4)
#   FERRITE_SERVE_MAX_TOKENS    Per-request decode budget (default: 32768)
#   FERRITE_PREFIX_KV_RAM_GIB   Host-RAM QSA KV prefix swap budget in GiB (default: 16)
#   FERRITE_BUILD               Set to 1 to force cargo release rebuild before launch
#   FERRITE_WAIT_SECS           Seconds to wait for ferrited UDS readiness (default: 180)
#
# Production runtime defaults (overridable via env):
#   FERRITE_REQUIRE_GPU=1       Fail-closed gfx1201 device guard
#   FERRITE_BG_PREFAULT=1       Background mmap prefaulting
#   FERRITE_SUFFIX_DRAFT=1      Suffix speculative drafting
#   FERRITE_ADAPTIVE_DRAFT=1    Adaptive DFlash2 draft depth
#   FERRITE_ADAPTIVE_HOLD=4     Adaptive draft depth hold window
#   FERRITE_DF_DRAFT_VOCAB=1    Reduced DFlash2 draft vocabulary
#   FERRITE_MID_CKPT_STEP=2048  Tiered mid-prefill checkpoint interval (tokens)
#   FERRITE_PREFILL_CHUNK=2048  Prefill chunk width (tokens)
#   FERRITE_WIDE_HIP_GRAPH=1    Enable HIP graph capture for wide prefill chunks
#   FERRITE_QSA_SPLITKV4=1      Split-KV QSA attention for long context

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  FERRITE_MODEL_PATH=/path/to/model.rad ./scripts/serve.sh

Required:
  FERRITE_MODEL_PATH          Path to a .rad v2 model container file

Optional:
  FERRITE_MODEL_NAME          Model id advertised on /v1/models (default: qwen4-35b-a3b)
  FERRITE_MODEL_ALIASES       Comma-separated extra model aliases
  FERRITE_HOST                HTTP bind host (default: 127.0.0.1)
  FERRITE_PORT                HTTP bind port (default: 8012)
  FERRITE_SOCKET              Unix domain socket path (default: /tmp/ferrited.sock)
  FERRITE_MAX_CONTEXT         Max context tokens (default: 655360)
  FERRITE_MAX_SEQS            Max concurrent live sequences, 1..=4 (default: 4)
  FERRITE_SERVE_MAX_TOKENS    Max generated tokens per request (default: 32768)
  FERRITE_PREFIX_KV_RAM_GIB   Host-RAM prefix KV swap GiB (default: 16)
  FERRITE_BUILD               Set to 1 to rebuild release binaries before starting
  FERRITE_WAIT_SECS           Timeout waiting for ferrited UDS socket (default: 180)
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

if [[ -z "${FERRITE_MODEL_PATH:-}" ]]; then
    echo "error: FERRITE_MODEL_PATH is required but unset." >&2
    usage >&2
    exit 2
fi

if [[ ! -f "${FERRITE_MODEL_PATH}" ]]; then
    echo "error: FERRITE_MODEL_PATH does not exist or is not a file: ${FERRITE_MODEL_PATH}" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Defaults
export FERRITE_MODEL_NAME="${FERRITE_MODEL_NAME:-qwen4-35b-a3b}"
export FERRITE_HOST="${FERRITE_HOST:-127.0.0.1}"
export FERRITE_PORT="${FERRITE_PORT:-8012}"
export FERRITE_SOCKET="${FERRITE_SOCKET:-/tmp/ferrited.sock}"
export FERRITE_MAX_CONTEXT="${FERRITE_MAX_CONTEXT:-655360}"
export FERRITE_MAX_SEQS="${FERRITE_MAX_SEQS:-4}"
export FERRITE_SERVE_MAX_TOKENS="${FERRITE_SERVE_MAX_TOKENS:-32768}"
export FERRITE_PREFIX_KV_RAM_GIB="${FERRITE_PREFIX_KV_RAM_GIB:-16}"

# Production inference defaults
export FERRITE_REQUIRE_GPU="${FERRITE_REQUIRE_GPU:-1}"
export FERRITE_BG_PREFAULT="${FERRITE_BG_PREFAULT:-1}"
export FERRITE_SUFFIX_DRAFT="${FERRITE_SUFFIX_DRAFT:-1}"
export FERRITE_ADAPTIVE_DRAFT="${FERRITE_ADAPTIVE_DRAFT:-1}"
export FERRITE_ADAPTIVE_MIN_K="${FERRITE_ADAPTIVE_MIN_K:-3}"
export FERRITE_ADAPTIVE_HOLD="${FERRITE_ADAPTIVE_HOLD:-4}"
export FERRITE_DF_DRAFT_VOCAB="${FERRITE_DF_DRAFT_VOCAB:-1}"
export FERRITE_DF_FORK_JOIN="${FERRITE_DF_FORK_JOIN:-0}"
export FERRITE_QSA_SPLITKV4="${FERRITE_QSA_SPLITKV4:-1}"
export FERRITE_WIDE_HIP_GRAPH="${FERRITE_WIDE_HIP_GRAPH:-1}"
export FERRITE_PREFILL_CHUNK="${FERRITE_PREFILL_CHUNK:-2048}"
export FERRITE_MID_CKPT_STEP="${FERRITE_MID_CKPT_STEP:-2048}"

# Auto-detect ROCm if ROCM_PATH is not explicitly set
if [[ -z "${ROCM_PATH:-}" ]]; then
    for candidate in /opt/rocm/core-10.1 /opt/rocm10/core-10.1 /opt/rocm; do
        if [[ -x "${candidate}/lib/llvm/bin/clang++" ]]; then
            export ROCM_PATH="${candidate}"
            break
        fi
    done
fi
if [[ -n "${ROCM_PATH:-}" && -d "${ROCM_PATH}/lib" ]]; then
    export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${LD_LIBRARY_PATH:-}"
fi

TARGET_DIR="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}"
FERRITED_BIN="${TARGET_DIR}/release/ferrited"
FERRITE_HTTP_BIN="${TARGET_DIR}/release/ferrite-http"

if [[ "${FERRITE_BUILD:-0}" == "1" || ! -x "${FERRITED_BIN}" || ! -x "${FERRITE_HTTP_BIN}" ]]; then
    echo "Building ferrited and ferrite-http (release)..."
    cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --release -p ferrite-api --bin ferrited
    cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --release -p ferrite-compat --features http-compat --bin ferrite-http
fi

FERRITED_PID=""
FERRITE_HTTP_PID=""

cleanup() {
    local code=$?
    trap - EXIT INT TERM
    if [[ -n "${FERRITE_HTTP_PID}" ]] && kill -0 "${FERRITE_HTTP_PID}" 2>/dev/null; then
        kill -TERM "${FERRITE_HTTP_PID}" 2>/dev/null || true
    fi
    if [[ -n "${FERRITED_PID}" ]] && kill -0 "${FERRITED_PID}" 2>/dev/null; then
        kill -TERM "${FERRITED_PID}" 2>/dev/null || true
    fi
    if [[ -n "${FERRITE_HTTP_PID}" ]]; then
        wait "${FERRITE_HTTP_PID}" 2>/dev/null || true
    fi
    if [[ -n "${FERRITED_PID}" ]]; then
        wait "${FERRITED_PID}" 2>/dev/null || true
    fi
    rm -f "${FERRITE_SOCKET}"
    exit "${code}"
}
trap cleanup EXIT INT TERM

rm -f "${FERRITE_SOCKET}"
echo "Starting ferrited (--live-gpu) on socket ${FERRITE_SOCKET}..."
"${FERRITED_BIN}" \
    --socket "${FERRITE_SOCKET}" \
    --model "${FERRITE_MODEL_PATH}" \
    --live-gpu &
FERRITED_PID=$!

WAIT_SECS="${FERRITE_WAIT_SECS:-180}"
deadline=$((SECONDS + WAIT_SECS))
while [[ ! -S "${FERRITE_SOCKET}" ]]; do
    if ! kill -0 "${FERRITED_PID}" 2>/dev/null; then
        wait "${FERRITED_PID}" || true
        echo "error: ferrited exited before creating UDS socket ${FERRITE_SOCKET}" >&2
        exit 1
    fi
    if (( SECONDS >= deadline )); then
        echo "error: timed out after ${WAIT_SECS}s waiting for ${FERRITE_SOCKET}" >&2
        exit 1
    fi
    sleep 0.25
done

HTTP_ARGS=(
    --socket "${FERRITE_SOCKET}"
    --listen "${FERRITE_HOST}:${FERRITE_PORT}"
    --model-name "${FERRITE_MODEL_NAME}"
    --model "${FERRITE_MODEL_PATH}"
)
if [[ -n "${FERRITE_MODEL_ALIASES:-}" ]]; then
    HTTP_ARGS+=(--model-aliases "${FERRITE_MODEL_ALIASES}")
fi

echo "Starting ferrite-http on http://${FERRITE_HOST}:${FERRITE_PORT} (model=${FERRITE_MODEL_NAME})..."
"${FERRITE_HTTP_BIN}" "${HTTP_ARGS[@]}" &
FERRITE_HTTP_PID=$!

wait -n "${FERRITED_PID}" "${FERRITE_HTTP_PID}"
