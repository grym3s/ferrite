# Gates: Tier 3B grammar-constrained decoding

OWNS: crates/ferrite-compat/**, crates/ferrite-runtime/**, kernels/hip/gfx1201/**

Scope: Compile request JSON schemas into grammar masks and enforce constrained token selection without idle-path GPU work.

- [x] G1: Schema compiler, invalid-token mask, and idle no-kernel behavior pass CPU tests.
  CHECK: cargo test -p ferrite-compat --features http-compat --test constrained_decode
  EXPECT: test result: ok
  EVIDENCE: cargo test -p ferrite-compat --features http-compat --test constrained_decode: 4 passed

- [x] G2: HTTP response_format masks scripted output and preserves chat SSE shape.
  CHECK: cargo test -p ferrite-compat --features http-compat --test openai_http
  EXPECT: test result: ok
  EVIDENCE: cargo test -p ferrite-compat --features http-compat --test openai_http: 31 passed

- [x] G3: Workspace CPU checks pass on this worktree.
  CHECK: ROCM_PATH=/opt/rocm10/core-10.1 ./scripts/check.sh
  EXPECT: check.sh passed
  EVIDENCE: exit 0; workspace checks, HSACO gate, and release CPU tests passed; rustfmt unavailable

- [x] G4: Feature is committed on the assigned branch.
  EVIDENCE: a495d7e Add finite JSON schema constrained decoding
