<p align="center">
  <img src="docs/assets/ferrite-banner.png" alt="Ferrite — Zero-Spill Rust + Direct HSA AQL Inference Engine for AMD RDNA 4" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-2024-orange?style=flat-square&logo=rust" alt="Rust 2024" />
  <img src="https://img.shields.io/badge/AMD_RDNA_4-gfx1201-red?style=flat-square&logo=amd" alt="AMD RDNA 4 gfx1201" />
  <img src="https://img.shields.io/badge/ROCm-10.1-darkred?style=flat-square" alt="ROCm 10.1" />
  <img src="https://img.shields.io/badge/Zero--Spill_Gate-283%2F283-brightgreen?style=flat-square" alt="283/283 Zero-Spill Gate" />
  <img src="https://img.shields.io/badge/Continuous_Batching-C%3D1..4_(640K_Pool)-purple?style=flat-square" alt="C=1..4 Continuous Batching (640K Shared Pool)" />
  <img src="https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue?style=flat-square" alt="MIT / Apache-2.0" />
</p>

**Ferrite** (`v0.3.0`) is a standalone, clean-room Rust + zero-spill HIP / direct HSA AQL inference engine built from the ground up for **AMD RDNA 4 (`gfx1201`)**. It targets **`Qwen4-35B-A3B`** (40 layers = 30 GDN + 10 QSA, up to `655,360` tokens of context) across both **`TrellisU5`** and **`AffineI8Bf16`** trunk + **`TrellisU4`** MoE + **`DFlash2`** **`.rad` v2 quantized model containers** on the **AMD Radeon AI PRO R9700** (`32 GiB` `gfx1201`, `644 GB/s` GDDR6, ROCm 10.1).

> [!IMPORTANT]
> **Hardware Requirement (`32 GiB` VRAM):** All 256 routed MoE experts, dense/attention projections, DFlash2 drafter weights, and the paged QSA KV pool reside 100% in discrete GDDR6 (`~22.0–30.7 GiB` VRAM arena depending on `FERRITE_MAX_CONTEXT`, after reclaiming **`+182.7 MiB`** idle VRAM in `v0.3.0`, with the `~19.07 GiB` PLE n-gram table and `VisionMmap` vision weights served from host mmap). A discrete `gfx1201` GPU with `32 GiB` VRAM is required for full-model execution.

---

## Key Engineering Pillars

- **283/283 Zero-Spill `gfx1201` Kernels & CWSR `blockIdx.y` Hardening (`ferrite-hsaco-gate`):** Every Wave32 kernel across the 22 HIP modules in [`kernels/hip/gfx1201`](kernels/hip/gfx1201) compiles with `0 B` private segment, `0` VGPR spills, and `0` SGPR spills—enforced fail-closed by [`ferrite-hsaco-gate`](crates/ferrite-bench/src/bin/ferrite-hsaco-gate.rs) via `clang-offload-bundler` and `llvm-readelf` ELF note verification. All 272 2D kernel launch sites mask `blockIdx.y` (`ttmp7[15:0]`) safely via LLVM-native SCC-tracked [`ferrite_block_y()`](kernels/hip/gfx1201/ferrite_common.h#L9-L13) against RDNA 4 CWSR preemption upper-bit garbage while preserving `283/283` zero spills.
- **Encoding-Driven `AffineI8Bf16` Trunk Dispatch, `VisionMmap` Tiering & `+182.7 MiB` VRAM Reclamation (`v0.3.0`):** Seamlessly serves both `TrellisU5` and `AffineI8Bf16` trunk `.rad` containers alongside `TrellisU4` MoE experts while keeping vision weights host-mmap'd via `MappingTier::VisionMmap` (`-67 MiB` VRAM). Combined with opt-in `FERRITE_ENABLE_LORA=1` scratch allocation and `i8`-sized QSA scales when `i4r` is inactive, `v0.3.0` reclaims **`+182.7 MiB` idle VRAM** (with a fail-closed `FERRITE_QSA_KV_DTYPE=i4r` guard in paged continuous-batching mode; `i4r` is supported in unpaged mode only).
- **Continuous Batching (`C=1..=4`) + Shared `640K` Dynamic Paged QSA KV Pool (`v0.3.0`):** `ferrited` runs up to `FERRITE_MAX_SEQS=4` concurrent sequences inside a single R9700 VRAM arena sharing `163,840` physical 4-token QSA KV pages (`655,360` tokens total) via [`PagedKvPool`](crates/ferrite-kv/src/pool.rs) with HoL-unblocked KV pool admission. Active slots share immutable prompt prefixes zero-copy via `adopt_prefix_pages`, detach non-4-aligned partial tail pages via device-to-device Copy-on-Write (`copy_qsa_kv_page`), interleave incoming prefills without clobbering sibling GDN snapshots, and dynamically compact non-contiguous active slots (`[0, 1, 2, 3] → [0, 2] → [2]`) using slot-mapped `StepControlSlot::flags` dispatch across paged QSA, GDN, PLE, and DFlash2 kernels.
- **Direct HSA AQL `PassTape` (`T=1..=128`, `C=1..=4`):** A pure-Rust AMDGPU `__CLANG_OFFLOAD_BUNDLE__` / `PT_NOTE` MsgPack metadata decoder ([`aql_code.rs`](crates/ferrite-hal/src/aql_code.rs)) and pre-compiled HSA AQL packet ring ([`hsa_aql.rs`](crates/ferrite-hal/src/hsa_aql.rs)) with buffer-disjoint single-queue concurrent scheduling. Prewarms `80` paged spec-verify `PassTape`s across `C=1..=4`, widths `4..=8`, and context buckets `0..180K` in `83 ms`, clearing ~100–120 serialization barriers per step for a **sub-10 ms 40-layer 35B trunk at 52K context (`9.89 ms/step`)**.
- **640K QSA Sparse Indexer & `64`-Slot Boundary-Protected Prefix Cache:** `ferrite_w92_qsa_select_wide_sampled` and paged `ferrite_w97_qsa_*` kernels keep top-512 sparse block selection bit-exact up to 640K context across `C=1..=4`, paired with a `64`-slot RAM-capped, boundary-protected [`PrefixCheckpointCache`](crates/ferrite-api/src/bin/ferrited.rs) (`FERRITE_CKPT_RAM_MIB=4096`, `FERRITE_PREFIX_KV_RAM_GIB=16`, `20 GiB` `MemAvailable` safety floor) featuring lazy host-RAM QSA KV offload/restore and short-request shielding (`<= 4,096` tokens) so interleaved short requests never evict warm long-context sessions.
- **Multi-Slot DFlash2 Speculative Decoding (`C=1..=4`) & Runtime LoRA Validator:** 5-layer drafter ([`dflash2_runner.rs`](crates/ferrite-runtime/src/dflash2_runner.rs)) backed by per-slot circular 2,048-slot KV rings (zero compaction overhead), variable verify block lengths (`T=4..=8`), `write_cmax` listed draft head + `24K + 4K` sorted [`DraftVocab`](crates/ferrite-runtime/src/draft_vocab.rs), CPU [`SuffixDrafter`](crates/ferrite-runtime/src/suffix_drafter.rs) / online `DraftPolicy`, and exact Leviathan-Chen residual rejection sampling for non-greedy temperatures. Includes a runtime LoRA parser/validator ([`lora.rs`](crates/ferrite-runtime/src/lora.rs)) supporting `adapter_config.json` `lora_alpha` and unrotated `B` projection (opt-in via `FERRITE_ENABLE_LORA=1`).
- **Fast Startup & Lifecycle Resilience:** `hipMemsetAsync` VRAM zeroing, `16 MiB` [`PinnedHost`](crates/ferrite-hal/src/hip_ffi.rs#L906) weight-upload staging ring, bulk `PackTrellisU4Words` copy, and non-blocking background `ple_ngram` warming yield **`3.7 s` warm weight upload** and **`~9–11 s` full daemon ready**. Paired with startup `MADV_WILLNEED` prefaulting, adaptive PLE page-cache eviction guard, configurable AQL wait timeout (`FERRITE_AQL_TIMEOUT_SECS=30`), fail-stop supervisor recovery, and clean `SIGTERM` shutdown (`< 1.3s`) + `/dev/kfd` readiness wait in [`scripts/serve.sh`](scripts/serve.sh).
- **Hardened OpenAI-Compatible HTTP/SSE Server (`ferrite-http`):** Feature-gated HTTP/1.1 + SSE frontend ([`ferrite-compat`](crates/ferrite-compat/src/openai.rs)) decoupling JSON/tokenization from the zero-HTTP UDS daemon [`ferrited`](crates/ferrite-api/src/bin/ferrited.rs). Supports `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`, deferred SSE headers + long-prefill keepalive (zero 0-byte empty streams), non-blocking client-disconnect cancel propagation (`MSG_PEEK` + UDS close → instant GPU prefill cancel), structured `FinishInfo` error/length/cancel codes, `Transfer-Encoding: chunked` + `64 MiB` body cap + `503` connection limit (`FERRITE_HTTP_MAX_CONNS`, default `64`), finite `json_schema` `response_format` support (plus `text`/`json_object`/`null`), Qwen4 native XML `<tool_call>` parsing, `<think>` reasoning splitting + `thinking_token_budget`, and `temperature` / `top_p` / `top_k` / `min_p` / `presence_penalty`.

---

## Verified R9700 (`gfx1201`) Performance

All measurements recorded on AMD Radeon AI PRO R9700 (`32 GiB` GDDR6, `644 GB/s`, `gfx1201`), ROCm 10.1.

### Table 1 — Trunk & Prefill Microbenchmarks (`ferrite-profile`, `TrellisU5` Baseline)

| Workload / Context | Mean Latency | Throughput / Notes |
| --- | --- | --- |
| `T=4 @ Short` | `8.03 ms` | `min 7.92 ms` |
| `T=8 @ Short` | `9.58 ms` | `min 9.51 ms` |
| `T=8 @ 52K` | **`9.89 ms`** | `505` GPU dispatches, `20/20` AQL `PassTape` replays |
| `T=8 @ 180K` (`45K` QSA pages) | `10.27 ms` | `FERRITE_MAX_CONTEXT=184320` |
| `T=32 / 64 @ 30K` warm delta prefill | `15.93 ms` / `24.05 ms` | Warm multi-turn delta suffix |
| `T=2048 @ 0 / 30K` cold prefill | `175.6 ms` / `190.3 ms` | **`11,661 tok/s`** (`0`) / **`10,760 tok/s`** (`30K`) |

### Table 2 — End-to-End `v0.3.0` OpenAI Serving & Continuous Batching (`35B-A3B` `AffineI8Bf16`-Trunk + `TrellisU4`-MoE + `DFlash2`)

| Scenario (`FERRITE_MAX_SEQS=4`, R9700) | TTFT / Latency | Throughput / Notes |
| --- | --- | --- |
| `C=1` short decode (greedy) | **`12.9 ms`** warm short TTFT | **`644–675 tok/s`** |
| `C=1` short decode (`temp=1.0`) | **`12.9 ms`** warm short TTFT | **`728 tok/s`** |
| `C=1` 9K context (cold / warm) | **`867–918 ms`** cold / **`14.8 ms`** warm | Zero-copy VRAM prefix hit |
| `C=4` shared-prefix + 4 new suffixes (`9.3K` context) | — | **`288–303 agg tok/s`** |
| `C=4` warm greedy (`9.3K` context) | **`16–75 ms`** TTFT | **`248–351 agg tok/s`** |
| `C=4` warm `temp=1.0` (`9.3K` context) | — | **`311–338 agg tok/s`** |
| `C=4` heterogeneous mix (`9.3K` context) | **`171–226 ms`** short latency | **`215–220 agg tok/s`** |

### Table 3 — `v0.3.0` Multi-Turn Session, Startup & Live Parity (`R9700`)

| Check / Workload | Measured Result | Notes |
| --- | --- | --- |
| Live `32K` multi-turn session (interleaved background requests) | **`2.70 s`** cold turn 0 / **`0.14–0.15 s`** warm turns 1..5 | Boundary-protected `64`-slot prefix cache |
| Startup (`ferrited` + `ferrite-http`) | **`3.7 s`** warm weight upload / **`~9–11 s`** full daemon ready | `hipMemsetAsync`, `16 MiB` `PinnedHost` ring, async `ple_ngram` warm |
| `ferrite-paged-parity` (live GPU parity) | `0/48` + `0/48` Phase 1 diffs, `48/48` exact CoW Seq B, `0` leaked pages | `0` cross-slot bleed, `C=1..=4` CoW verified |

---

## Quickstart

- **Hardware:** AMD Radeon AI PRO R9700 (`32 GiB` VRAM, `gfx1201`) + host RAM for the `~19.07 GiB` PLE n-gram mmap and optional host-RAM prefix KV swap.
- **Software:** Rust toolchain (edition 2024), ROCm 10.1 (`clang++`, `clang-offload-bundler`, `llvm-readelf`, `libamdhip64.so`, `libhsa-runtime64.so`), and a `Qwen4-35B-A3B` (`TrellisU5` or `AffineI8Bf16` trunk + `TrellisU4` MoE + `DFlash2`) `.rad` v2 model container.

```bash
# 1. Build the workspace + OpenAI HTTP frontend and verify the 283/283 zero-spill HSACO gate
ROCM_PATH=/opt/rocm/core-10.1 cargo build --release --workspace && \
  ROCM_PATH=/opt/rocm/core-10.1 cargo build --release -p ferrite-compat --features http-compat --bin ferrite-http && \
  ROCM_PATH=/opt/rocm/core-10.1 cargo run --release -p ferrite-bench --bin ferrite-hsaco-gate

# 2. Start ferrited (UDS) + ferrite-http (OpenAI HTTP/SSE on 127.0.0.1:8012)
FERRITE_MODEL_PATH=/path/to/qwen4-35b-a3b-df2.rad ./scripts/serve.sh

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
2. **HSACO Zero-Spill CI Gate** *(requires ROCm 10.1 toolchain; verifies `0 B` private segment, `0` VGPR/SGPR spills across all 283 kernels)*:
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
   FERRITE_REQUIRE_GPU=1 ROCM_PATH=/opt/rocm/core-10.1 cargo run --release -p ferrite-bench --bin ferrite-paged-parity -- --model /path/to/model.rad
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
| `FERRITE_HTTP_MAX_CONNS` | `64` | Maximum concurrent `ferrite-http` connections; excess requests receive HTTP `503`. |
| `FERRITE_SOCKET` | `/tmp/ferrited.sock` | Unix Domain Socket path shared between `ferrited` and `ferrite-http`. |
| `FERRITE_MAX_CONTEXT` | `1024` (`655360` in `serve.sh`) | Shared paged QSA KV pool capacity in tokens (`256` pages unset; up to `163,840` pages = `655,360` tokens). |
| `FERRITE_MAX_SEQS` | `4` (`1..=4`) | Maximum concurrent live continuous-batching sequence slots sharing the paged QSA KV pool. |
| `FERRITE_QSA_KV_DTYPE` | `i8` (`i4r` opt-in) | QSA KV cache dtype (`i4r` is supported in unpaged mode only; paged continuous-batching requires `i8` and fails closed on `i4r`). |
| `FERRITE_ENABLE_LORA` | `0` (opt-in) | Reserves the VRAM LoRA scratch plane only when `=1` (saves idle VRAM when inactive). |
| `FERRITE_AQL_TAPE` | `1` (enabled) | Direct HSA AQL `OwnedAqlPassTape` dispatch (`0` falls back to HIP graphs). |
| `FERRITE_AQL_CONCURRENT` | `1` (enabled) | Buffer-disjoint barrier clearing inside AQL `PassTape` (`0` serializes barriers). |
| `FERRITE_AQL_TIMEOUT_SECS` | `30` (`5..=300`) | Direct AQL `PassTape` completion timeout in seconds (logs kernel stall after 5s). |
| `FERRITE_W92_QSA_IDX` | `1` (enabled) | Sampled wide QSA top-512 sparse block indexer (`ferrite_w92_qsa_select_wide_sampled`). |
| `FERRITE_CKPT_RAM_MIB` | `4096` | Host-RAM budget (MiB) for the `64`-slot `PrefixCheckpointCache`. |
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

## Roadmap (v0.4)

- Async `issue_ahead` speculative loop on top of GPU-side `ferrite_dflash2_couple_verify` (eliminating host logit/rollback round-trips).
- `i4r` 4-bit rotated QSA KV cache support in paged continuous-batching mode (`+88%` KV pool density at identical VRAM footprint).
- Chunked interleaved prefill + decode scheduling (`C > 4` mixed prefill/decode batches).

---

## License

Dual-licensed under **MIT OR Apache-2.0** ([`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE)).

Copyright (c) 2026 Ferrite contributors.
