#!/usr/bin/env bash
# Public repository verification script for ferrite (CPU-only checks + HSACO ELF gate).
# Does not launch GPU compute binaries.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MANIFEST="${REPO_ROOT}/Cargo.toml"

echo "=== [1/4] Local-path & legacy-brand leak check ==="
# Construct patterns dynamically so this script does not self-match.
HOME_PREFIX="/home"
LEAK_RE="(^|[^.A-Za-z0-9_-])(${HOME_PREFIX}/[A-Za-z0-9_-]+|/Users/[A-Za-z0-9_-]+|/mnt/[A-Za-z0-9_-]+|/data/[A-Za-z0-9_-]+)"
BRAND_RE="$(printf 'rad%s|r%sd|still%scode' 'iance' '4' 'dead')"
SCAN_TARGETS=()
for rel in Cargo.toml Cargo.lock README.md LICENSE-MIT LICENSE-APACHE .gitignore crates kernels scripts docs; do
    if [[ -e "${REPO_ROOT}/${rel}" ]]; then
        SCAN_TARGETS+=("${REPO_ROOT}/${rel}")
    fi
done

if grep -rnE \
    --exclude-dir=target \
    --exclude-dir=.git \
    --exclude="check.sh" \
    "${LEAK_RE}" "${SCAN_TARGETS[@]}"; then
    echo "FAIL: local path leak detected above." >&2
    exit 1
fi
if grep -rnIiE \
    --exclude-dir=target \
    --exclude-dir=.git \
    --exclude="check.sh" \
    "${BRAND_RE}" "${SCAN_TARGETS[@]}"; then
    echo "FAIL: legacy brand/identifier leak detected above." >&2
    exit 1
fi
echo "PASS: zero local-path or legacy-brand leaks."

echo "=== [2/4] Formatting & compiler warning check ==="
if cargo fmt --manifest-path "${MANIFEST}" --version >/dev/null 2>&1; then
    cargo fmt --manifest-path "${MANIFEST}" --check
    echo "PASS: cargo fmt --check."
else
    echo "WARN: cargo-fmt is not installed for the active Rust toolchain; skipping rustfmt check."
fi

# Auto-detect ROCm 10.1 if ROCM_PATH is not explicitly set.
if [[ -z "${ROCM_PATH:-}" ]]; then
    for candidate in /opt/rocm/core-10.1 /opt/rocm10/core-10.1 /opt/rocm; do
        if [[ -x "${candidate}/lib/llvm/bin/clang++" ]]; then
            export ROCM_PATH="${candidate}"
            break
        fi
    done
fi

RUSTFLAGS="${RUSTFLAGS:-} -D warnings" cargo check --manifest-path "${MANIFEST}" --workspace --all-targets
RUSTFLAGS="${RUSTFLAGS:-} -D warnings" cargo check --manifest-path "${MANIFEST}" -p ferrite-compat --features http-compat --all-targets
echo "PASS: warning-free workspace check."

echo "=== [3/4] gfx1201 zero-spill HSACO ELF gate ==="
if [[ -n "${ROCM_PATH:-}" && -x "${ROCM_PATH}/lib/llvm/bin/clang++" ]]; then
    cargo run --manifest-path "${MANIFEST}" --release -p ferrite-bench --bin ferrite-hsaco-gate
    echo "PASS: ferrite-hsaco-gate."
else
    echo "FAIL: ROCm 10.1 toolchain not found (set ROCM_PATH to run ferrite-hsaco-gate)." >&2
    exit 1
fi

echo "=== [4/4] CPU unit & integration tests ==="
cargo test --manifest-path "${MANIFEST}" --release --workspace
cargo test --manifest-path "${MANIFEST}" --release -p ferrite-compat --features http-compat
echo "PASS: all CPU workspace + http-compat tests passed."
