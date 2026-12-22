<p align="center">
  <img src="docs/assets/ferrite-banner.png" alt="Ferrite — Zero-Spill Rust + Direct HSA AQL Inference Engine for AMD RDNA 4" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-2024-orange?style=flat-square&logo=rust" alt="Rust 2024" />
  <img src="https://img.shields.io/badge/AMD_RDNA_4-gfx1201-red?style=flat-square&logo=amd" alt="AMD RDNA 4 gfx1201" />
  <img src="https://img.shields.io/badge/ROCm-10.1-darkred?style=flat-square" alt="ROCm 10.1" />
  <img src="https://img.shields.io/badge/Zero--Spill_Gate-264%2F264-brightgreen?style=flat-square" alt="264/264 Zero-Spill Gate" />
  <img src="https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue?style=flat-square" alt="MIT / Apache-2.0" />
</p>

**Ferrite** is a standalone, clean-room Rust + zero-spill HIP / direct HSA AQL inference engine built from the ground up for **AMD RDNA 4 (`gfx1201`)**. It targets **`Qwen4-35B-A3B`** (`IQ4R-V4` + `DFlash2`, 40 layers = 30 GDN + 10 QSA, up to `655,360` tokens of context) in **`.rad` v2 quantized model containers** on the **AMD Radeon AI PRO R9700** (`32 GiB` `gfx1201`, `644 GB/s` GDDR6, ROCm 10.1).

> [!IMPORTANT]
> **Hardware Requirement (`32 GiB` VRAM):** All 256 routed MoE experts, dense/attention projections, DFlash2 drafter weights, and the paged QSA KV pool reside 100% in discrete GDDR6 (`~22.2–30.9 GiB` VRAM arena depending on `FERRITE_MAX_CONTEXT`, with the `~19.07 GiB` PLE n-gram table served from host RAM). A discrete `gfx1201` GPU with `32 GiB` VRAM is required for full-model execution.

---

## Key Engineering Pillars

- **264/264 Zero-Spill `gfx1201` Kernels (`ferrite-hsaco-gate`):** Every Wave32 kernel across the 22 HIP modules in [`kernels/hip/gfx1201`](kernels/hip/gfx1201) compiles with `0 B` private segment, `0` VGPR spills, and `0` SGPR spills—enforced fail-closed by [`ferrite-hsaco-gate`](crates/ferrite-bench/src/bin/ferrite-hsaco-gate.rs) via `clang-offload-bundler` and `llvm-readelf` ELF note verification.
- **Direct HSA AQL `PassTape` (`T=1..=128`):** A pure-Rust AMDGPU `__CLANG_OFFLOAD_BUNDLE__` / `PT_NOTE` MsgPack metadata decoder ([`aql_code.rs`](crates/ferrite-hal/src/aql_code.rs)) and pre-compiled HSA AQL packet ring ([`hsa_aql.rs`](crates/ferrite-hal/src/hsa_aql.rs)) with buffer-disjoint single-queue concurrent scheduling. Clears ~100–120 serialization barriers per step across `MoE || SharedExp`, `GDN In || Ab`, `QSA Qg || K/V || Indexer`, and `PLE Key || Val`, delivering a **sub-10 ms 40-layer 35B trunk at 52K context (`9.89 ms/step`)**.
- **640K QSA Sparse Indexer & Multi-Session Host-RAM KV Swap:** `ferrite_w92_qsa_select_wide_sampled` keeps top-512 sparse block selection 100% bit-exact up to 640K context, paired with a 32-slot [`PrefixCheckpointCache`](crates/ferrite-api/src/bin/ferrited.rs) featuring lazy host-RAM QSA KV offload/restore (`FERRITE_PREFIX_KV_RAM_GIB=16`, `20 GiB` `MemAvailable` safety floor) and short-request shielding (`<= 4,096` tokens) so interleaved short requests never evict warm long-context sessions.
- **DFlash2 Speculative Decoding (`C=1` live serve + `C=4` batched kernels):** 5-layer drafter ([`dflash2_runner.rs`](crates/ferrite-runtime/src/dflash2_runner.rs)) backed by a circular 2,048-slot KV ring (zero compaction overhead), `write_cmax` listed draft head + `24K + 4K` sorted [`DraftVocab`](crates/ferrite-runtime/src/draft_vocab.rs), CPU [`SuffixDrafter`](crates/ferrite-runtime/src/suffix_drafter.rs) / online `DraftPolicy`, adaptive verification width (`T=4..=8`), and exact Leviathan-Chen residual rejection sampling for non-greedy temperatures.
- **Host Memory & Multi-GPU Resilience:** Startup `MADV_WILLNEED` prefaulting for `token_embd` (with opt-in `FERRITE_PIN_TOKEN_EMBD=1` `hipHostRegister` pinning), an adaptive PLE page-cache eviction guard (`MADV_WILLNEED` + 8-thread bounded gather under RAM pressure), configurable AQL wait timeout (`FERRITE_AQL_TIMEOUT_SECS=30`) with kernel-level stall diagnostics, and fail-stop supervisor recovery on unrecoverable GPU faults.
- **OpenAI-Compatible HTTP/SSE Server (`ferrite-http`):** Feature-gated HTTP/1.1 + SSE frontend ([`ferrite-compat`](crates/ferrite-compat/src/openai.rs)) decoupling JSON/tokenization from the zero-HTTP UDS daemon [`ferrited`](crates/ferrite-api/src/bin/ferrited.rs). Supports `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`, Qwen4 native XML `<tool_call>` parsing with restart-safe unique call IDs, `<think>` reasoning splitting + `thinking_token_budget`, and `temperature` / `top_p` / `top_k` / `min_p` / `presence_penalty`.

---

## Verified R9700 (`gfx1201`) Performance

All measurements recorded on AMD Radeon AI PRO R9700 (`32 GiB` GDDR6, `644 GB/s`, `gfx1201`), ROCm 10.1, running `Qwen4-35B-A3B` (`IQ4R-V4` + `DFlash2` `.rad` v2 container).

### Table 1 — Trunk & Prefill Latency (`ferrite-profile`, R9700, ROCm 10.1)

| Workload / Context | Mean Latency | Throughput / Notes |
| --- | --- | --- |
| `T=4 @ Short` | `8.03 ms` | `min 7.92 ms` |
| `T=8 @ Short` | `9.58 ms` | `min 9.51 ms` |
| `T=8 @ 52K` | **`9.89 ms`** | `505` GPU dispatches, `20/20` AQL `PassTape` replays |
| `T=8 @ 180K` (`45K` QSA pages) | `10.27 ms` | `FERRITE_MAX_CONTEXT=184320` |
| `T=32 / 64 @ 30K` warm delta prefill | `15.93 ms` / `24.05 ms` | Warm multi-turn delta suffix |
| `T=2048 @ 0 / 30K` cold prefill | `175.6 ms` / `190.3 ms` | **`11,661 tok/s`** (`0`) / **`10,760 tok/s`** (`30K`) |

### Table 2 — End-to-End OpenAI HTTP Serving (`ferrited` + `ferrite-http`, R9700)

| Scenario | TTFT | Decode Throughput / Notes |
| --- | --- | --- |
| Short greedy (`37 → 200` tok) | `24 ms` srv / `32 ms` client | **`225.6 tok/s`** (`9.67 ms/step` E2E) |
| Short structured JSON (`reasoning_effort=none`) | — | **`454.1 tok/s`** |
| Cold 30K greedy (`30,066` tok) | `2.785s` (`10,797 tok/s`) | **`224.9–231.7 tok/s`** |
| Warm 30K `temp=1.0` (`30,113` tok) | `26 ms` srv / `43 ms` client | **`237.6–243.4 tok/s`** |
| Warm 38K tool-call turn | `43 ms` | **`385.7 tok/s`** (`0.41s` wall time for `126` tokens) |
| Cold 50K greedy (`49,863` tok) | `4.679s` (`10,656 tok/s`) | **`242.4–251.6 tok/s`** |
| Live ~300K (`296,159` tok) multi-turn session | `55–270 ms` warm | **`203.7–224.5 tok/s`** |

---

## Quickstart

- **Hardware:** AMD Radeon AI PRO R9700 (`32 GiB` VRAM, `gfx1201`) + host RAM for the `~19.07 GiB` PLE n-gram mmap and optional host-RAM prefix KV swap.
- **Software:** Rust toolchain (edition 2024), ROCm 10.1 (`clang++`, `clang-offload-bundler`, `llvm-readelf`, `libamdhip64.so`, `libhsa-runtime64.so`), and a `Qwen4-35B-A3B` `IQ4R-V4` + `DFlash2` `.rad` v2 model container.

```bash
# 1. Build the workspace + OpenAI HTTP frontend and verify the 264/264 zero-spill HSACO gate
ROCM_PATH=/opt/rocm/core-10.1 cargo build --release --workspace && \
  ROCM_PATH=/opt/rocm/core-10.1 cargo build --release -p ferrite-compat --features http-compat --bin ferrite-http && \
  ROCM_PATH=/opt/rocm/core-10.1 cargo run --release -p ferrite-bench --bin ferrite-hsaco-gate

# 2. Start ferrited (UDS) + ferrite-http (OpenAI HTTP/SSE on 127.0.0.1:8012)
FERRITE_MODEL_PATH=/path/to/qwen4-35b-a3b-iq4r-v4-df2.rad ./scripts/serve.sh

# 3. Query the OpenAI-compatible chat completions endpoint
curl -s http://127.0.0.1:8012/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Summarize RDNA 4 Wave32 execution in 3 bullets."}],"max_tokens":256}'
```

---

## Testing & Verification Gates

1. **Full CPU Hygiene, Format, Lint & Unit Suite** *(zero GPU, zero `.rad` model required)*:
   ```bash
   ./scripts/check.sh
   ```
   Or run the CPU test suites directly:
   ```bash
   cargo test --workspace
   cargo test -p ferrite-compat --features http-compat
   ```
2. **HSACO Zero-Spill CI Gate** *(requires ROCm 10.1 toolchain; verifies `0 B` private segment, `0` VGPR/SGPR spills across all 264 kernels)*:
   ```bash
   ROCM_PATH=/opt/rocm/core-10.1 cargo run --release -p ferrite-bench --bin ferrite-hsaco-gate
   ```
3. **`.rad` v2 Container Inspection, Offline CLI & CPU Reference Tests**:
   ```bash
   cargo run --release -p ferrite-bench --bin ferrite-inspect -- /path/to/model.rad
   cargo run --release -p ferrite-bench --bin ferrite-cli -- --inspect --model /path/to/model.rad
   FERRITE_MODEL_PATH=/path/to/model.rad cargo test -p ferrite-weights
   ```
4. **Live `gfx1201` Parity, Speculative Verification & Profiling** *(fail-closed: requires `FERRITE_REQUIRE_GPU=1` and exclusive `flock /tmp/ferrite-gfx1201.lock`)*:
   ```bash
   FERRITE_REQUIRE_GPU=1 ROCM_PATH=/opt/rocm/core-10.1 cargo run --release -p ferrite-bench --bin ferrite-kernel-parity
   FERRITE_REQUIRE_GPU=1 ROCM_PATH=/opt/rocm/core-10.1 cargo run --release -p ferrite-bench --bin ferrite-dflash2-parity -- --live-gpu
   FERRITE_REQUIRE_GPU=1 ROCM_PATH=/opt/rocm/core-10.1 cargo run --release -p ferrite-bench --bin ferrite-spec-parity -- --live-gpu --model /path/to/model.rad
   FERRITE_REQUIRE_GPU=1 ROCM_PATH=/opt/rocm/core-10.1 cargo run --release -p ferrite-bench --bin ferrite-profile -- --model /path/to/model.rad --live-gpu
   FERRITE_REQUIRE_GPU=1 ROCM_PATH=/opt/rocm/core-10.1 cargo run --release -p ferrite-bench --bin ferrite-gpu-bench -- --live-gpu
   ```

---

## Environment Knobs

| Variable | Default | Purpose |
| --- | --- | --- |
| `FERRITE_MODEL_PATH` | required by `serve.sh` | Path to the `.rad` v2 quantized model container. |
| `FERRITE_REQUIRE_GPU` | unset (`1` in `serve.sh`) | Fail-closed safety gate required (`=1`) before touching `/dev/kfd` or `gfx1201`. |
| `FERRITE_HOST` | `127.0.0.1` (`serve.sh`) | HTTP bind host passed by `scripts/serve.sh` to `ferrite-http --listen`. |
| `FERRITE_PORT` | `8012` (`serve.sh`) | HTTP listen port passed by `scripts/serve.sh` to `ferrite-http --listen`. |
| `FERRITE_SOCKET` | `/tmp/ferrited.sock` | Unix Domain Socket path shared between `ferrited` and `ferrite-http`. |
| `FERRITE_MAX_CONTEXT` | `1024` (`655360` in `serve.sh`) | QSA KV pool capacity in tokens (`256` pages unset; up to `163,840` pages = `655,360` tokens). |
| `FERRITE_AQL_TAPE` | `1` (enabled) | Direct HSA AQL `OwnedAqlPassTape` dispatch (`0` falls back to HIP graphs). |
| `FERRITE_AQL_CONCURRENT` | `1` (enabled) | Buffer-disjoint barrier clearing inside AQL `PassTape` (`0` serializes barriers). |
| `FERRITE_AQL_TIMEOUT_SECS` | `30` (`5..=300`) | Direct AQL `PassTape` completion timeout in seconds (logs kernel stall after 5s). |
| `FERRITE_W92_QSA_IDX` | `1` (enabled) | Sampled wide QSA top-512 sparse block indexer (`ferrite_w92_qsa_select_wide_sampled`). |
| `FERRITE_PREFIX_KV_RAM_GIB` | `16` | Host-RAM budget (GiB) for offloaded QSA KV prefix backups (`0` disables swap). |
| `FERRITE_PIN_TOKEN_EMBD` | `0` (opt-in) | Opt-in `hipHostRegister` userptr pinning of `token_embd` when `MemAvailable >= 16 GiB` (default off to avoid KFD userptr eviction pauses under shared-GPU memory pressure). |
| `FERRITE_ADAPTIVE_DRAFT` | `0` (`1` in `serve.sh`) | Adaptive DFlash2 verify width (`T=4..=8`) with hysteresis hold. |
| `FERRITE_SUFFIX_DRAFT` | `0` (`1` in `serve.sh`) | Enable CPU suffix/series side drafter (`SuffixDrafter`) alongside DFlash2. |
| `FERRITE_DRAFT_POLICY` | `0` | Online `DraftPolicy` arbitration between suffix lookup, GPU DFlash2, and `T=1`. |
| `FERRITE_DF_DRAFT_VOCAB` | `0` (`1` in `serve.sh`) | Reduced `24K base + 4K dynamic ctx` sorted `DraftVocab` (`write_cmax` listed head). |
| `FERRITE_BG_PREFAULT` | `0` (`1` in `serve.sh`) | Warm `token_embd` / host mmap pages at startup to avoid decode-time page faults. |
| `FERRITE_MID_CKPT_STEP` | `4096` (tiered) | Base mid-prefill checkpoint interval (`4K <= 32K`, `8K <= 64K`, `32K > 64K`; `0` disables). |
| `FERRITE_PREFILL_CHUNK` | `1024` (`1..=2048`) | Live-serve prefill chunk width in `ferrited`. |
| `FERRITE_SERVE_MAX_TOKENS` | `2048` (`32768` in `serve.sh`) | Per-request decode token ceiling and fallback when `max_tokens` is omitted (`ferrited` clamps client `max_tokens` to this cap). |
| `FERRITE_PREWARM_SPEC` | `1` (enabled) | Prewarm speculative verify `PassTape`s / graphs at startup for `Short`/`30K`/`50K`/`180K`. |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the 8-crate dependency structure, AQL `PassTape` execution model, `PrefixCheckpointCache` host-RAM swap, and DFlash2 speculative decoding internals.

---

## Roadmap (v0.2)

- GPU-side `ferrite_dflash2_couple_verify` + async `issue_ahead` speculative loop (eliminating host logit/rollback round-trips).
- `i4r` 4-bit rotated QSA KV cache (`+88%` KV pool density at identical VRAM footprint).
- Multi-sequence (`C > 1`) continuous batching in `ferrited` live serve (reusing the `C=4` DFlash2 and trunk batch kernels).

---

## License

Dual-licensed under **MIT OR Apache-2.0** ([`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE)).

Copyright (c) 2026 Ferrite contributors.
