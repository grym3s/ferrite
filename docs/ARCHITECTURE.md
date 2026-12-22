# Ferrite Architecture

**Ferrite** is a standalone, clean-room Rust + RDNA 4 (`gfx1201`) HIP / direct HSA AQL inference engine built from the ground up for `Qwen4-35B-A3B` (`IQ4R-V4` + `DFlash2`) in `.rad` v2 quantized model containers, targeting the `32 GiB` AMD Radeon AI PRO R9700 under ROCm 10.1.

## 1. 8-Crate Workspace Layout

```text
+-------------------------------------------------------------------+
|  ferrite-compat  (--features http-compat: HTTP/1.1 + SSE)         |
|  Bin: ferrite-http                                                |
|  OpenAI /v1/{chat/completions,completions,models}, XML tool_call, |
|  <think> splitter, sampling parameter translation                 |
+---------------------------------+---------------------------------+
                                  | UDS binary frames (zero JSON hot path)
                                  v
+-------------------------------------------------------------------+
|  ferrite-api     (protocol v1, uds, engine_bridge)                |
|  Bin: ferrited                                                    |
|  C=1..=4 Continuous Batcher + Shared 640K PagedKvPool + CoW,      |
|  32-slot PrefixCheckpointCache + Host-RAM QSA KV swap,            |
|  MADV_WILLNEED prefault, adaptive PLE guard, fail-stop recovery   |
+---------------------------------+---------------------------------+
                                  |
          +-----------------------+-----------------------+
          v                                               v
+-------------------------------+       +---------------------------+
|  ferrite-runtime              |       |  ferrite-bench            |
|  Gfx1201LiveBackend,          |       |  ferrite-hsaco-gate,      |
|  Dflash2Runner, DraftVocab,   |       |  ferrite-cli,             |
|  DraftPolicy, SuffixDrafter,  |       |  ferrite-inspect,         |
|  ForwardPlan, PleExact        |       |  ferrite-gpu-bench,       |
+---+-----------+-----------+---+       |  ferrite-kernel-parity,   |
    |           |           |           |  ferrite-profile,         |
    v           v           v           |  ferrite-dflash2-parity,  |
+--------+ +--------+ +------------+    |  ferrite-spec-parity,     |
|ferrite-| |ferrite-| |ferrite-    |    |  ferrite-paged-parity     |
|kv      | |kernels | |weights     |    +-------------+-------------+
|Pool,   | |22 HIP  | |.rad v2 mmap|                  |
|Hybrid  | |HSACOs  | |TrellisMad /|                  |
|Prefix  | |        | |w4nl64a8h,  |                  |
+---+----+ +---+----+ |PLE N-gram  |                  |
    |          |      +-----+------+                  |
    |          |            |                         |
    v          v            v                         v
+-------------------------------------------------------------------+
|  ferrite-hal     (libloading HIP & ROCr/HSA FFI, gfx1201 guard)   |
|  VramArenaPlanner, StepControlSlot, KernelArgs, aql_code,         |
|  OwnedAqlPassTape, OwnedAqlTapeDispatcher, HDP flush              |
+-------------------------------------------------------------------+
```

Core architectural invariants:
- **Zero-HTTP Core:** `ferrite-hal`, `ferrite-weights`, `ferrite-kernels`, `ferrite-kv`, `ferrite-runtime`, and `ferrite-api` carry zero HTTP/JSON dependencies; HTTP/SSE lives solely behind `--features http-compat` in `ferrite-compat` (`ferrite-http`).
- **Fail-Closed GPU Access:** Live GPU runners require `FERRITE_REQUIRE_GPU=1`, select `gcnArchName == "gfx1201"` (PCI `0x7551`) explicitly rather than defaulting to `hipSetDevice(0)`, acquire `/tmp/ferrite-gfx1201.lock`, and freeze `VramArenaPlanner` after startup so steady-state decode performs zero dynamic VRAM allocations.
- **Discrete Memory Split (`.rad` v2):** `RadContainer` memory-maps the `.rad` v2 quantized model container read-only (`MAP_PRIVATE`). `MappingTier::CpuMmapOnly` keeps the `~19.07 GiB` E4M3 PLE n-gram table in host RAM, `MappingTier::SkippedMtpUnderDflash2` skips redundant MTP block 40, and `MappingTier::VramResident` streams all 40 trunk layers (30 GDN + 10 QSA), 256 routed MoE experts, and the 5-layer DFlash2 drafter into the 256-byte-aligned R9700 VRAM arena (`~22.2–30.9 GiB` total arena depending on `FERRITE_MAX_CONTEXT`).

### Crate & Binary Responsibilities
- **`ferrite-hal`:** Dynamic `libloading` HIP & ROCr/HSA FFI, strict `gfx1201` selection (`R9700_PROFILE`), `VramArenaPlanner` (`align_up` 256 B), 64-byte `StepControlSlot`, typed `KernelArgs`, pure-Rust ELF/MsgPack code-object decoder (`aql_code.rs`), and direct HSA AQL `OwnedAqlPassTape` / `OwnedAqlTapeDispatcher` (`hsa_aql.rs`).
- **`ferrite-kernels`:** ROCm 10.1 build pipeline (`build.rs`) compiling 22 HIP modules under [`kernels/hip/gfx1201/`](../kernels/hip/gfx1201) into `GFX1201_BUNDLES` with Wave32 (`__AMDGCN_WAVEFRONT_SIZE__ == 32`) zero-spill invariants.
- **`ferrite-weights`:** `.rad` v2 quantized model container reader (`rad.rs`), placement classifier (`uploader.rs`), `TrellisMad` / `w4nl64a8h` / `FWHT-128` CPU reference & GPU relayout decoders (`quant_ref.rs`, `relayout.rs`, `relayout_gpu.rs`), BPE tokenizer (`tokenizer.rs`), and `PleNgramTable`.
- **`ferrite-kv`:** Shared dynamic `PagedKvPool` (`163,840` physical 4-token QSA pages = `655,360` tokens shared across `C=1..=4` slots, refcounted zero-copy prefix adoption, CoW partial-page detachment, cached-page LRU reclamation), QSA KV geometry (`i8` `516 B/tok/head` and `i4r` `260 B/tok/head`), GDN/conv/QSA rollback bookkeeping (`pool.rs`), and content-hashed `HybridPrefixCache` (`prefix_cache.rs`).
- **`ferrite-runtime`:** `Qwen4ModelConfig` (40 layers: 30 GDN + 10 QSA where `layer % 4 == 3`, PLE at layer 1), `Gfx1201LiveBackend`, `ForwardPlan`, `Dflash2Runner`, `DraftVocab`, `DraftPolicy`, `SuffixDrafter`, `PleExact`, and `bounds_audit`.
- **`ferrite-api`:** Length-prefixed binary UDS IPC protocol v1 (`protocol.rs`, `uds.rs`), `engine_bridge`, and the `ferrited` daemon hosting `PrefixCheckpointCache` and host-RAM resilience logic.
- **`ferrite-compat`:** Feature-gated (`http-compat`) HTTP/1.1 + SSE OpenAI server (`ferrite-http`, `openai.rs`) with Qwen4 ChatML formatting, `<think>` splitter, and XML `<tool_call>` parsing.
- **`ferrite-bench`:** Verification, inspection, and profiling binaries: `ferrite-hsaco-gate`, `ferrite-cli`, `ferrite-inspect`, `ferrite-gpu-bench`, `ferrite-kernel-parity`, `ferrite-profile`, `ferrite-dflash2-parity`, `ferrite-spec-parity`, and `ferrite-paged-parity`.

---

## 2. Zero-Spill Kernel Enforcement (`ferrite-hsaco-gate`)

`ferrite-kernels/build.rs` compiles the 22 HIP translation units in [`kernels/hip/gfx1201/`](../kernels/hip/gfx1201) with ROCm 10.1 (`clang++ --offload-arch=gfx1201 --offload-device-only -O2`) into 22 HSACO bundles (`GFX1201_BUNDLES`).

[`ferrite-hsaco-gate`](../crates/ferrite-bench/src/bin/ferrite-hsaco-gate.rs) enforces the zero-spill invariant automatically:
1. Iterates through every bundle in `GFX1201_BUNDLES`.
2. Invokes `clang-offload-bundler --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx1201` to extract the raw device ELF.
3. Parses `llvm-readelf -n` `amdhsa.kernels:` `PT_NOTE` MsgPack entries for every kernel symbol.
4. Fails closed if any expected kernel is missing or reports `.private_segment_fixed_size != 0`, `.vgpr_spill_count != 0`, or `.sgpr_spill_count != 0`.

This guarantees **280/280** `gfx1201` kernels execute with `0 B` private segment and `0` VGPR/SGPR spills, eliminating scratch-memory traffic over GDDR6. All cross-wave LDS reductions also obey explicit RDNA 4 `s_wait_dscnt 0` + disjoint-slot WAR discipline verified via `llvm-objdump` disassembly checks.

---

## 3. Direct HSA AQL `PassTape` & Concurrent Scheduling

On ROCm 10.1 (`gfx1201`), multi-stream `hipGraphExec` launches incur graph-dispatch and cross-stream event overhead. `ferrite-runtime` (`Gfx1201LiveBackend`, `FERRITE_AQL_TAPE=1`) replaces steady-state HIP graph replay for `T = 1..=128` exact-trunk steps with a pre-compiled single-queue HSA AQL ring (`OwnedAqlPassTape` + `OwnedAqlTapeDispatcher`).

### Pure-Rust Code Object & Kernarg Builder (`aql_code.rs`)
- `extract_gfx1201_code_object()` unbundles `__CLANG_OFFLOAD_BUNDLE__` fat binaries directly in Rust (rejecting compressed `CCOB` bundles) to extract the `amdgcn-amd-amdhsa--gfx1201` ELF.
- `parse_code_object_kernels()` scans 64-bit ELF `PT_NOTE` (`NT_AMDGPU_METADATA = 32`) MsgPack records, extracting `kernarg_segment_size`, `group_segment_fixed_size`, `private_segment_fixed_size`, and the exact offset, size, and `HiddenArg` kind (`BlockCount{X,Y,Z}`, `GroupSize{X,Y,Z}`, `Remainder{X,Y,Z}`, `GlobalOffset{X,Y,Z}`, `GridDims`, `DynamicLds`) of every explicit and implicit argument.

### Compilation, HDP Flush, and `StepControlSlot` Invariance
- **Kernarg Pool & HDP Discipline:** `OwnedAqlPassTape::compile()` allocates one 64-byte-aligned slab in the HSA kernarg memory pool, packs every dispatch's explicit + hidden kernargs once, issues `_mm_sfence()`, and writes `1` + reads back `HSA_AMD_AGENT_INFO_HDP_FLUSH` (`HDP_MEM_FLUSH_CNTL`) before any doorbell rings so host write-combining buffers are visible to the GPU over PCIe.
- **Acquire/Release Scopes:** Packet `0` acquires at `SYSTEM` scope (`2`), intermediate packets acquire/release at `AGENT` scope (`1`), and packet `N - 1` releases at `SYSTEM` scope (`2`).
- **`StepControlSlot` Kernarg Invariance & Slot Map (`v0.2.0`):** Dynamic per-step scalars live in a fixed-address 64-byte VRAM `StepControlSlot` (updated via one 64 B async H2D copy before tape submission) alongside fixed QSA page/position/page-table/PLE staging addresses. In `paged_qsa_mode`, `StepControlSlot::flags` packs the active batch-to-physical slot mapping (`pack_slot_map(&active_slots[..c])`), allowing non-contiguous active slots (e.g., `[0, 2]`, `[3, 1, 0, 2]`) to reuse the same pre-compiled `PassTape` per `(T, C, bucket)` without recompiling kernargs:

```text
StepControlSlot (64 B, align(64), VRAM)
  step_index | batch_tokens | num_seqs_decode | draft_window
  accepted_tokens | gdn_ping_pong | qsa_exact_bound | flags (slot map)
  seq_pos[0..4] | reserved[0..4] (per-slot zero-copy GDN snapshot idx)
```

### Four Buffer-Disjoint Concurrent Dispatch Groups (`apply_aql_concurrency`)
When `FERRITE_AQL_CONCURRENT != "0"`, `apply_aql_concurrency()` reorders exact-trunk steps within each layer span and clears `HSA_PACKET_HEADER_BARRIER` (`barrier = false`, marked `[B=0]` below) on followers whose read/write buffers are proven pairwise disjoint, clearing ~100–120 serialization barriers per 40-layer step on a single HSA AQL queue:
1. **FFN (`MoE || SharedExp`):** `[B=1] Router -> [B=0] ShexpGateUp -> ([B=1] BuildGroups) -> [B=1] MoeGateUp -> [B=0] ShexpDown -> [B=1] MoeGateUpFwq -> [B=1] MoeDown`.
2. **GDN (30 layers, `GDN In || Ab`):** `[B=1] TapGather -> [B=0] GdnInProj -> [B=0] GdnAbProj -> [B=1] GdnRecurrent/Conv`.
3. **QSA (10 layers, `QSA Qg || K/V || Indexer`):** `[B=1] QsaQgProj -> [B=0] QsaKProj -> [B=0] QsaVProj -> [B=0] qsa_qk_proj -> [B=1] bkey_update -> [bucket>0: B=1 qnorm/score/select] -> [B=0] QkNormRopeKv -> [B=1] QsaAttn`. When `FERRITE_W92_QSA_IDX != "0"`, `ferrite_w92_qsa_select_wide_sampled` keeps top-512 sparse block selection 100% bit-exact up to 640K context (`10.27 ms` total trunk at 180K).
4. **PLE Seam (Layer 0 -> Layer 1, `PLE Key || Val`):** `[B=1] Layer0 HcWriteFfn -> [B=0] PleQuant -> [B=1] PleKeyProj -> [B=0] PleValueProj -> [B=1] PleGate -> [B=1] PleConvInject`.

---

## 4. Shared `640K` Paged QSA KV Pool, Continuous Batching (`C=1..=4`) & `PrefixCheckpointCache`

`ferrited` (`v0.2.0`) runs up to `FERRITE_MAX_SEQS=4` active sequences inside one `28.58 GiB` R9700 VRAM arena:

1. **Unified Dynamic Paged QSA Pool (`PagedKvPool`, `ns_qsa = 1`):**
   - Instead of statically dividing QSA KV VRAM per sequence, all `163,840` physical 4-token pages (`655,360` tokens total) live in one flat pool indexed by a per-slot device page table `qsa_page_table_dev [4, pool_pages]` (`2.5 MiB`).
   - All QSA attention (`ferrite_w97_attn_qsa_pair_splitkv_i8_paged`, `_pair_i8_lds_paged`, `_exact_gqa8_wmma_i8_paged`, `_splitkv4_i8_paged`, `_exact_i8_paged`) and QSA sparse indexer kernels (`ferrite_w97_qsa_index_bkey_update_paged_bf16`, `ferrite_w97_qsa_score_pages_paged_bf16_wmma*`) translate logical pages through `qsa_page_table_dev[slot, logical_pg]`.
   - Persistent per-slot GDN recurrent states, GDN conv histories, PLE conv histories (`ferrite_w97_ple_conv_inject_bf16_spec_batched` + `ferrite_w97_spec_restore_ple_slots`), and QSA indexer 16-slot raw-K rings remain isolated per physical slot (`0..=3`) using `StepControlSlot::flags`.
2. **Zero-Copy Prefix Sharing & CoW Partial-Page Detachment:**
   - `PrefixCheckpoint` entries store generation-tagged physical page handles (`(PageId, gen)`). When another slot shares a prefix, `adopt_prefix_pages()` increments physical page refcounts with zero VRAM copies and restores only the `~61.6 MiB` slot-local `RecurrentCheckpoint` via `restore_recurrent_checkpoint_slot()`.
   - When a sequence diverges inside a shared partially filled 4-token page (`pos % 4 != 0`), `ensure_writable_span()` allocates a fresh page and `copy_qsa_kv_page()` performs a device-to-device copy of K/V/scales and block keys across all 10 QSA layers before appending suffix tokens, protecting sibling slots.
3. **Interleaved Prefill, Dynamic Retirement & Host-RAM Swap:**
   - Incoming requests prefill on a free physical slot between batched decode ticks without clobbering active siblings' zero-copy `gdn_src_slots`. Finished slots retire immediately and return unshared pages to the pool or cached-page LRU (`reclaim_cached_pages()`).
   - `PrefixCheckpointCache` (32 LRU slots) retains lazy host-RAM QSA KV offload/restore (`FERRITE_PREFIX_KV_RAM_GIB=16`, `20 GiB` `MemAvailable` floor), short-request shielding (`<= 4,096` tokens), tiered mid-prefill checkpoints (`FERRITE_MID_CKPT_STEP=4096`), `MADV_WILLNEED` startup prefaulting, adaptive PLE page-cache eviction guarding (`> 200 µs` -> 8-thread bounded gather), and fail-stop exit status `70` on unrecoverable GPU faults.

---

## 5. DFlash2 Speculative Decoding & OpenAI UDS Boundary

Each decode step in `ferrited` (`C=1..=4` live continuous batching) coordinates four components:

1. **Per-Slot Drafter & Circular 2,048-Slot KV Rings (`Dflash2Runner`):**
   - 5 transformer layers (`dflash.blk.0..4`, hidden `2048`, 16Q / 4KV heads) maintain per-slot context + accepted taps in circular `win_k` / `win_v` rings (`DF_WINDOW = 2048`), executing batched multi-slot drafting (`draft_tokens_batch_with_anchors_slots_len`) and tap ingestion (`ingest_context_taps_batch_slots`) across arbitrary active slot subsets `active_slots[..c]`.
   - `kv_cursor` advances modulo `2048` with zero compaction copies; `ring_start()` tracks the oldest live slot.
2. **Listed `write_cmax` Head & `DraftVocab`:**
   - Under `FERRITE_DF_DRAFT_VOCAB=1`, `DraftCtx` combines the static sorted `24,000`-token base list (`data/qwen4-mtp.txt`) with a `4,096`-slot dynamic context ring (`3,072` prompt cap + decode misses/anchors), uploading only dirty spans (`<= 28,160` rows).
   - `ferrite_dflash_draft_head_u2_topk_r4_listed` with `write_cmax` scores ~28K rows instead of `248,077` while target verification remains 100% exact.
3. **Side Drafters & Adaptive Width:**
   - When `FERRITE_SUFFIX_DRAFT=1`, `SuffixDrafter` (or `DraftPolicy` under `FERRITE_DRAFT_POLICY=1`) proposes zero-GPU suffix/series continuations when history matches.
   - Otherwise `Dflash2Runner` drafts up to `7` tokens per active slot (`DF_BLOCK = 8` verify block) and adaptive sizing (`FERRITE_ADAPTIVE_DRAFT=1`) selects a unified per-tick verify width (`T = 4..=8`) with hysteresis hold.
4. **Verification, Exact Leviathan-Chen Sampling & Per-Slot Rollback:**
   - The exact trunk verifies `[anchor, d_1..d_{B-1}]` across all `C` active slots (`C × B <= 32` tokens) in one prewarmed AQL `PassTape` step.
   - Greedy mode commits each slot's longest matching prefix + bonus token; non-greedy mode (`temperature > 0`) extracts per-row top-64 target logits (`lm_head_topk_from_last_step_into`) and runs exact Leviathan-Chen residual rejection sampling independently per slot.
   - `restore_spec_state_slots()` rolls back uncommitted GDN/conv/PLE tail state only for active slots via `ferrite_w58_spec_restore_conv` and `ferrite_w97_spec_restore_ple_slots`, `PagedKvPool::set_committed_len()` trims uncommitted trailing pages, and `ingest_context_taps_batch_slots()` advances each active slot's DFlash2 ring cursor.

### IPC & OpenAI HTTP/SSE Boundary (`ferrite-api` <-> `ferrite-compat`)
- `ferrited` speaks length-prefixed 20-byte little-endian binary frames (`Ping`, `Pong`, `SubmitTokens`, `SubmitWithParams`, `TokenDelta`, `TokenBatch`, `Finish`, `Stats`, `Cancel`) over a Unix Domain Socket (`FERRITE_SOCKET`, default `/tmp/ferrited.sock`), keeping tokenization and JSON completely off the GPU daemon's critical path.
- `ferrite-http` (`ferrite-compat`, `--features http-compat`, bound via `FERRITE_HOST` / `FERRITE_PORT` in `scripts/serve.sh` or `--listen`) owns Qwen4 BPE tokenization, ChatML prompt formatting, OpenAI sampling parameter translation (`temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `thinking_token_budget`), incremental `<think>` reasoning splitting, and Qwen4 native XML `<tool_call>` parsing with boot-nonce-unique call IDs.
- HTTP routes served by `ferrite-http`:
  - `GET /health` — daemon UDS readiness and health status.
  - `GET /v1/models` — advertised `655,360` context length (`FERRITE_MAX_CONTEXT`) and configured model aliases.
  - `GET /metrics` — live daemon counters (`EngineStats`).
  - `POST /v1/completions` and `POST /v1/chat/completions` — buffered JSON and `stream: true` SSE deltas.
