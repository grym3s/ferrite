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
#   FERRITE_MID_CKPT_STEP=4096  Tiered mid-prefill checkpoint interval (tokens)
#   FERRITE_PREFILL_CHUNK=2048  Prefill chunk width (tokens)
#   FERRITE_WIDE_HIP_GRAPH=1    Enable HIP graph capture for wide prefill chunks
#   FERRITE_QSA_SPLITKV4=1      Split-KV QSA attention for long context
#
# Opt-in AMD silicon acceleration modules (all default off, 0 B idle overhead):
#   FERRITE_LORA_PATH=<file>    Optional safetensors LoRA adapter (passed via --lora)
#   FERRITE_LORA_FP8=1          Module #1: Cooperative Wave32 FP8 LoRA + stochastic Micro-TTT
#   FERRITE_RT_QSA_BVH8=1       Module #2: Direct-HIP RDNA 4 hardware BVH8 RT-QSA indexer
#   FERRITE_HYBRID_MOE_ZEN5=1   Module #3: Activation-shipped R9700 <-> Zen 5 cold MoE bridge
#   FERRITE_SWMMAC_24=fp8|int4  Module #4A: Native RDNA 4 2:4 structured-sparse SWMMAC GEMM
#   FERRITE_GPU_AQL_SELF_ENQUEUE=1 Module #4B: Autonomous GPU hardware-doorbell HSA AQL
#   FERRITE_XDNA2_HIPPOCAMPUS=1 Module #5A: Zero-copy PRIME DMA-BUF XDNA 2 NPU fabric
#   FERRITE_VPE61_VISION=1      Module #5B: Hardware VPE 6.1 zero-copy vision front-end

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
export FERRITE_PREFIX_KV_RAM_GIB="${FERRITE_PREFIX_KV_RAM_GIB:-8}"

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
export FERRITE_MID_CKPT_STEP="${FERRITE_MID_CKPT_STEP:-4096}"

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
FERRITED_STARTED=0
STOPPING=0

is_proc_alive() {
    local pid="$1"
    kill -0 "${pid}" 2>/dev/null || return 1
    if [[ -r "/proc/${pid}/stat" ]]; then
        local stat_line state
        stat_line="$(<"/proc/${pid}/stat")" || return 1
        state="${stat_line##*) }"
        state="${state%% *}"
        [[ "${state}" != "Z" ]] || return 1
    fi
    return 0
}

on_stop_signal() {
    STOPPING=1
    exit 0
}

cleanup() {
    local code=$?
    trap - EXIT INT TERM

    local pids=()
    if [[ -n "${FERRITE_HTTP_PID}" ]] && is_proc_alive "${FERRITE_HTTP_PID}"; then
        kill -TERM "${FERRITE_HTTP_PID}" 2>/dev/null || true
        pids+=("${FERRITE_HTTP_PID}")
    fi
    if [[ -n "${FERRITED_PID}" ]] && is_proc_alive "${FERRITED_PID}"; then
        kill -TERM "${FERRITED_PID}" 2>/dev/null || true
        pids+=("${FERRITED_PID}")
    fi

    if (( ${#pids[@]} > 0 )); then
        local stop_deadline=$((SECONDS + 15))
        while :; do
            local alive=0
            local pid
            for pid in "${pids[@]}"; do
                if is_proc_alive "${pid}"; then
                    alive=1
                    break
                fi
            done
            if (( alive == 0 )) || (( SECONDS >= stop_deadline )); then
                break
            fi
            sleep 0.25
        done
        local pid
        for pid in "${pids[@]}"; do
            if is_proc_alive "${pid}"; then
                kill -KILL "${pid}" 2>/dev/null || true
            fi
        done
    fi

    if [[ -n "${FERRITE_HTTP_PID}" ]]; then
        wait "${FERRITE_HTTP_PID}" 2>/dev/null || true
    fi
    if [[ -n "${FERRITED_PID}" ]]; then
        wait "${FERRITED_PID}" 2>/dev/null || true
    fi

    if [[ "${FERRITED_STARTED}" == "1" ]]; then
        rm -f "${FERRITE_SOCKET}"
    fi

    if [[ "${STOPPING}" == "1" ]]; then
        exit 0
    fi
    exit "${code}"
}
trap on_stop_signal INT TERM
trap cleanup EXIT

# Wait up to 30s for ROCm KFD and DRM render nodes (prevents cold-boot hipGetDeviceCount code 100 race)
gpu_deadline=$((SECONDS + 30))
while ! { [ -r /dev/kfd ] && ls /dev/dri/renderD* >/dev/null 2>&1; }; do
    if (( SECONDS >= gpu_deadline )); then
        echo "error: timed out after 30s waiting for /dev/kfd and /dev/dri/renderD*" >&2
        exit 1
    fi
    sleep 0.1
done

PRE_SOCK_ID=""
if [[ -e "${FERRITE_SOCKET}" || -L "${FERRITE_SOCKET}" ]]; then
    PRE_SOCK_ID="$(stat -c '%i:%z' "${FERRITE_SOCKET}" 2>/dev/null || true)"
fi

is_socket_ready() {
    [[ -S "${FERRITE_SOCKET}" ]] || return 1
    if [[ -n "${PRE_SOCK_ID}" ]]; then
        local cur_id
        cur_id="$(stat -c '%i:%z' "${FERRITE_SOCKET}" 2>/dev/null || true)"
        [[ -n "${cur_id}" && "${cur_id}" != "${PRE_SOCK_ID}" ]]
    fi
}

FERRITED_ARGS=(
    --socket "${FERRITE_SOCKET}"
    --model "${FERRITE_MODEL_PATH}"
    --live-gpu
)
if [[ -n "${FERRITE_LORA_PATH:-}" ]]; then
    if [[ -f "${FERRITE_LORA_PATH}" ]]; then
        if [[ "${FERRITE_LORA_FP8:-0}" == "1" ]]; then
            echo "Loading LoRA adapter (FP8 side-branch): ${FERRITE_LORA_PATH}"
        else
            echo "Loading LoRA adapter (FP32 side-branch): ${FERRITE_LORA_PATH}"
        fi
        FERRITED_ARGS+=(--lora "${FERRITE_LORA_PATH}")
    elif [[ "${FERRITE_LORA_OPTIONAL:-0}" == "1" ]]; then
        echo "Optional LoRA adapter not present yet (starting base model): ${FERRITE_LORA_PATH}"
    else
        echo "error: FERRITE_LORA_PATH does not exist: ${FERRITE_LORA_PATH}" >&2
        exit 2
    fi
fi
echo "Starting ferrited (--live-gpu) on socket ${FERRITE_SOCKET}..."
"${FERRITED_BIN}" "${FERRITED_ARGS[@]}" &
FERRITED_PID=$!

WAIT_SECS="${FERRITE_WAIT_SECS:-180}"
deadline=$((SECONDS + WAIT_SECS))
while ! is_socket_ready; do
    if ! is_proc_alive "${FERRITED_PID}"; then
        wait "${FERRITED_PID}" || true
        echo "error: ferrited exited before creating UDS socket ${FERRITE_SOCKET}" >&2
        exit 1
    fi
    if (( SECONDS >= deadline )); then
        echo "error: timed out after ${WAIT_SECS}s waiting for ${FERRITE_SOCKET}" >&2
        exit 1
    fi
    sleep 0.05
done
FERRITED_STARTED=1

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
